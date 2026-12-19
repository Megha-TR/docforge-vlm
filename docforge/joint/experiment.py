"""Joint task pilot and a matched extraction-only training ablation."""
import json
import time
from pathlib import Path

from docforge.extraction.experiment import environment, fingerprint_directory, require_cuda, save_json, train_config
from docforge.extraction.metrics import align_predictions
from docforge.extraction.data import sha256
from docforge.joint.data import SPLITS, prepare_data, verify_data
from docforge.joint.metrics import score
from docforge.utils.io import read_jsonl, write_jsonl, set_seed


def validate(cfg):
    run = Path(cfg['run_dir'])
    if json.loads((run / 'config.json').read_text()) != cfg:
        raise ValueError('Config differs from the prepared experiment')
    verify_data(run / 'data')
    return run


def prepare(cfg):
    run = Path(cfg['run_dir'])
    run.mkdir(parents=True, exist_ok=False)
    save_json(run / 'config.json', cfg)
    save_json(run / 'environment.json', environment())
    result = prepare_data(cfg, run / 'data')
    report(cfg)
    return result


def train(cfg, system):
    from docforge.train import train_lora
    require_cuda()
    run = validate(cfg)
    overfit = system == 'overfit'
    if not overfit:
        gate_path = run / 'overfit_gate.json'
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
        if not gate.get('passed') or gate.get('dataset_manifest_sha256') != sha256(run / 'data/manifest.json'):
            raise RuntimeError('A passing joint overfit diagnostic is required first')
        if gate['adapter_sha256'] != fingerprint_directory(run / 'adapter_overfit'):
            raise ValueError('Diagnostic checkpoint changed')
    training = train_config(cfg, overfit)
    if system == 'extraction':
        training['classification_loss_weight'] = 0.0
    training['output_dir'] = str(run / f'adapter_{system}')
    if not overfit:
        suffix = '_extraction' if system == 'extraction' else ''
        training['data_path'] = str(run / 'data' / f'train{suffix}.jsonl')
        training['val_path'] = str(run / 'data' / f'val{suffix}.jsonl')
    if Path(training['output_dir']).exists():
        raise FileExistsError('Preserve the existing checkpoint and choose a fresh run')
    save_json(run / f'train_{system}_config.json', training)
    save_json(run / f'train_{system}_environment.json', environment())
    train_lora(training)
    if overfit:
        m = evaluate(cfg, 'overfit', ('overfit',))['overfit']
        gate = {'passed': m['field_exact_match'] >= .95 and m['tamper_accuracy'] == 1
                          and m['schema_valid_rate'] == 1,
                'metrics': m, 'diagnostic_only': True,
                'dataset_manifest_sha256': sha256(run / 'data/manifest.json'),
                'adapter_sha256': fingerprint_directory(run / 'adapter_overfit')}
        save_json(run / 'overfit_gate.json', gate)
        if not gate['passed']:
            raise RuntimeError('Joint learning check failed; inspect raw outputs before full training')


def preflight(cfg):
    """Check real processor/token alignment on training/validation without loading weights."""
    from docforge.models import load_processor
    from docforge.multimodal import collate_answers
    run = validate(cfg)
    processor = load_processor(cfg['model_name_or_path'])
    processor.image_processor.min_pixels = cfg['min_pixels']
    processor.image_processor.max_pixels = cfg['max_pixels']
    counts = {}
    for split in ('train', 'val'):
        examples = read_jsonl(run / 'data' / f'{split}.jsonl')
        for row in examples:
            collate_answers([row], processor, cfg['training']['max_seq_length'],
                            balance_tasks=cfg['training'].get('classification_loss_weight', 0) > 0)
        counts[split] = len(examples)
    save_json(run / 'token_preflight.json', {'counts': counts,
              'dataset_manifest_sha256': sha256(run / 'data/manifest.json')})
    print('Processor/token alignment verified:', counts, flush=True)


def evaluate(cfg, system, splits=SPLITS):
    import torch
    from docforge.models import load_base_model, load_lora_model, load_processor
    from docforge.eval.harness import generate_one
    require_cuda()
    run = validate(cfg)
    output = run / system
    if output.exists():
        raise FileExistsError(f'{output} exists; results will not be overwritten')
    extraction = system == 'extraction'
    checkpoint = None if system == 'zero_shot' else run / f'adapter_{system}'
    if checkpoint and system != 'overfit':
        checkpoint = checkpoint / 'best'
    if checkpoint and not (checkpoint / 'adapter_config.json').exists():
        raise FileNotFoundError(f'Missing validation-selected adapter: {checkpoint}')
    set_seed(cfg['seed'])
    processor = load_processor(str(checkpoint) if checkpoint else cfg['model_name_or_path'])
    processor.image_processor.min_pixels = cfg['min_pixels']
    processor.image_processor.max_pixels = cfg['max_pixels']
    model = (load_lora_model(cfg['model_name_or_path'], str(checkpoint)) if checkpoint else
             load_base_model(cfg['model_name_or_path'], gradient_checkpointing=False))
    model.eval()
    output.mkdir()
    torch.cuda.reset_peak_memory_stats()
    measured = {}
    for split in splits:
        suffix = '_extraction' if extraction else ''
        golds = read_jsonl(run / 'data' / f'{split}{suffix}.jsonl')
        predictions = []
        for i, gold in enumerate(golds):
            torch.cuda.synchronize()
            start = time.perf_counter()
            raw = generate_one(model, processor, gold['image'], cfg['max_new_tokens'], row=gold)
            torch.cuda.synchronize()
            predictions.append({'id':gold['id'], 'raw':raw, 'latency_seconds':time.perf_counter()-start})
            print(f'[{system}:{split}] {i+1}/{len(golds)}', flush=True)
        write_jsonl(output / f'preds_{split}.jsonl', predictions)
        measured[split] = score(golds, align_predictions(golds, predictions), extraction_only=extraction)
        measured[split]['mean_latency_seconds'] = sum(p['latency_seconds'] for p in predictions)/len(predictions)
        print(json.dumps(measured[split], indent=2), flush=True)
    save_json(output / 'metrics.json', measured)
    save_json(output / 'metadata.json', {
        'system':system, 'config':cfg, 'environment':environment(), 'gpu':torch.cuda.get_device_name(0),
        'dataset_manifest_sha256':sha256(run / 'data/manifest.json'),
        'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(),
        'checkpoint':str(checkpoint) if checkpoint else None,
        'checkpoint_sha256':fingerprint_directory(checkpoint) if checkpoint else None,
        'resolved_model_revision':getattr(model.config, '_commit_hash', None),
    })
    report(cfg)
    return measured


def report(cfg):
    run = Path(cfg['run_dir'])
    lines = ['# Joint document experiment', '',
             'Synthetic pilot: capture degradation is benign. Overfit results are excluded.', '',
             '| System | Split | N | JSON | Schema | Fields exact | Tamper F1 | Tamper accuracy | Edit type | Joint exact | FPR | Coverage |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    failures = []
    revisions = set()
    for system in ('zero_shot','joint','extraction'):
        path = run / system / 'metrics.json'
        results = json.loads(path.read_text()) if path.exists() else {}
        if results:
            meta = json.loads((run / system / 'metadata.json').read_text())
            if meta['config'] != cfg or meta['dataset_manifest_sha256'] != sha256(run / 'data/manifest.json'):
                raise ValueError('Cannot compare different datasets/configurations')
            revisions.add(meta.get('resolved_model_revision'))
        for split in SPLITS:
            m = results.get(split)
            if not m:
                lines.append('| ' + ' | '.join((system, split, *(['pending'] * 10))) + ' |')
                continue
            vals = [str(m['n'])] + [f"{m[k]:.3f}" if k in m else 'n/a' for k in (
                'json_parse_rate','schema_valid_rate','field_exact_match','tamper_f1',
                'tamper_accuracy','tamper_type_accuracy','joint_document_exact_match',
                'false_positive_rate','prediction_coverage')]
            lines.append('| ' + ' | '.join((system,split,*vals)) + ' |')
            golds = {r['id']:r for r in read_jsonl(run / 'data' / f'{split}.jsonl')}
            predictions = {r['id']:r for r in read_jsonl(run / system / f'preds_{split}.jsonl')}
            for row_id in m['failure_ids'][:5]:
                failures.append({'system':system,'split':split,'id':row_id,
                                 'gold':json.loads(golds[row_id]['target']),
                                 'image':golds[row_id]['image'], 'raw':predictions[row_id]['raw']})
    if len(revisions) > 1:
        raise ValueError('Base-model revisions differ between systems')
    lines += ['', 'Extraction is a matched training ablation using identical images, seeds, adapter targets,',
              'training budgets and validation selection, with classification removed from the prompt/target.',
              f"Joint training balances extraction/structure and classification token means with classification weight {cfg['training'].get('classification_loss_weight', 0)}; extraction uses standard answer-token loss.",
              'It has no tamper score. The test_unseen/test_adversarial views share sources and are not independent samples.',
              'FPR must be read alongside prediction coverage; abstention is an error in tamper accuracy.',
              'Small synthetic samples do not establish real fraud detection. No confidence calibration is claimed.', '']
    (run / 'REPORT.md').write_text('\n'.join(lines))
    save_json(run / 'failure_cases.json', failures)
