"""Prepare, diagnose, train, and compare an extraction experiment."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

from docforge.extraction.data import TEST_SPLITS, build_extraction_dataset, sha256, verify_dataset
from docforge.extraction.metrics import align_predictions, score_extraction
from docforge.utils.io import read_jsonl, write_jsonl


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def environment():
    result = {'python': platform.python_version(), 'packages': {}}
    for name in ('torch', 'torchvision', 'transformers', 'peft', 'accelerate', 'Pillow', 'numpy'):
        try:
            result['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][name] = None
    result['git_commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    result['git_dirty'] = bool(subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout)
    # Hash the actual source too, including uncommitted edits.
    result['source_sha256'] = {str(p): sha256(p) for p in sorted(Path('docforge').rglob('*.py'))}
    return result


def prepare(cfg):
    run = Path(cfg['run_dir'])
    run.mkdir(parents=True, exist_ok=False)
    save_json(run / 'config.json', cfg)
    save_json(run / 'environment.json', environment())
    manifest = build_extraction_dataset(cfg, run / 'data')
    write_report(cfg)
    return manifest


def validate_run(cfg):
    run = Path(cfg['run_dir'])
    if json.loads((run / 'config.json').read_text()) != cfg:
        raise ValueError('Config differs from the prepared run; choose a fresh run_dir')
    verify_dataset(run / 'data')
    return run


def fingerprint_directory(path):
    return {str(p.relative_to(path)): sha256(p) for p in sorted(Path(path).rglob('*')) if p.is_file()}


def train_config(cfg, overfit):
    run = Path(cfg['run_dir'])
    training = dict(cfg['training'])
    training.update(seed=cfg['seed'], model_name_or_path=cfg['model_name_or_path'],
                    min_pixels=cfg['min_pixels'], max_pixels=cfg['max_pixels'],
                    data_path=str(run / 'data' / ('overfit.jsonl' if overfit else 'train.jsonl')),
                    output_dir=str(run / ('overfit_adapter' if overfit else 'adapter')))
    if overfit:
        training.update(num_epochs=cfg['overfit_epochs'], lora_dropout=0.0)
        training.pop('val_path', None)
    else:
        training['val_path'] = str(run / 'data/val.jsonl')
    return training


def train(cfg, overfit=False):
    from docforge.train import train_lora
    run = validate_run(cfg)
    if not overfit:
        gate_path = run / 'overfit_gate.json'
        if not gate_path.exists() or not json.loads(gate_path.read_text())['passed']:
            raise RuntimeError('Pass the 16-example overfit check before full training')
        gate = json.loads(gate_path.read_text())
        if gate['dataset_manifest_sha256'] != sha256(run / 'data/manifest.json'):
            raise ValueError('Overfit gate belongs to another dataset')
        if gate['adapter_sha256'] != fingerprint_directory(run / 'overfit_adapter'):
            raise ValueError('Overfit adapter changed after the diagnostic')
    training = train_config(cfg, overfit)
    if Path(training['output_dir']).exists():
        raise FileExistsError('Training output exists; use a fresh run_dir to preserve results')
    save_json(run / ('overfit_training_config.json' if overfit else 'training_config.json'), training)
    save_json(run / ('overfit_training_environment.json' if overfit else 'training_environment.json'), environment())
    train_lora(training)
    if overfit:
        result = evaluate(cfg, 'overfit', ['overfit'])['overfit']
        gate = {'passed': result['field_exact_match'] >= cfg['overfit_min_field_exact_match']
                          and result['schema_valid_rate'] >= cfg['overfit_min_schema_valid_rate'],
                'metrics': result, 'diagnostic_only': True,
                'dataset_manifest_sha256': sha256(run / 'data/manifest.json'),
                'adapter_sha256': fingerprint_directory(run / 'overfit_adapter')}
        save_json(run / 'overfit_gate.json', gate)
        if not gate['passed']:
            raise RuntimeError('Overfit check failed. Inspect raw predictions, loss history, and gradients; do not scale up.')


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU. Prepare/check/report work on CPU; run Qwen stages on a GPU.')


def evaluate(cfg, system, splits=None):
    import torch
    from docforge.eval.harness import generate_one
    from docforge.models import load_base_model, load_lora_model, load_processor
    from docforge.utils.io import set_seed
    require_cuda()
    run = validate_run(cfg)
    splits = splits or TEST_SPLITS
    output = run / system
    if output.exists():
        raise FileExistsError(f'{output} exists; preserve it and use a fresh run for another experiment')
    checkpoint = None if system == 'zero_shot' else run / ('overfit_adapter' if system == 'overfit' else 'adapter/best')
    if checkpoint and not (checkpoint / 'adapter_config.json').exists():
        raise FileNotFoundError(f'Missing selected checkpoint: {checkpoint}')
    set_seed(int(cfg['seed']))
    processor = load_processor(str(checkpoint) if checkpoint else cfg['model_name_or_path'])
    # Identical resolution budgets for the baseline and tuned model.
    processor.image_processor.min_pixels = int(cfg['min_pixels'])
    processor.image_processor.max_pixels = int(cfg['max_pixels'])
    model = (load_lora_model(cfg['model_name_or_path'], str(checkpoint)) if checkpoint else
             load_base_model(cfg['model_name_or_path'], gradient_checkpointing=False))
    model.eval()
    output.mkdir()
    torch.cuda.reset_peak_memory_stats()
    metrics = {}
    for split in splits:
        golds = read_jsonl(run / 'data' / f'{split}.jsonl')
        predictions, times = [], []
        for gold in golds:
            torch.cuda.synchronize()
            start = time.perf_counter()
            raw = generate_one(model, processor, gold['image'], int(cfg['max_new_tokens']), row=gold)
            torch.cuda.synchronize()
            latency = time.perf_counter() - start
            predictions.append({'id': gold['id'], 'raw': raw, 'latency_seconds': latency})
            times.append(latency)
        write_jsonl(output / f'preds_{split}.jsonl', predictions)
        metrics[split] = score_extraction(golds, align_predictions(golds, predictions))
        metrics[split]['mean_latency_seconds'] = sum(times) / len(times)
    save_json(output / 'metrics.json', metrics)
    save_json(output / 'metadata.json', {
        'system': system, 'environment': environment(), 'gpu': torch.cuda.get_device_name(0),
        'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(),
        'dataset_manifest_sha256': sha256(run / 'data/manifest.json'),
        'config': cfg, 'checkpoint': str(checkpoint) if checkpoint else None,
        'checkpoint_sha256': fingerprint_directory(checkpoint) if checkpoint else None,
        'resolved_model_revision': getattr(model.config, '_commit_hash', None),
        'min_pixels': cfg['min_pixels'], 'max_pixels': cfg['max_pixels'],
        'latency_definition': 'Per-image preprocessing plus greedy generation plus decoding; no warmup exclusion.',
    })
    write_report(cfg)
    return metrics


def parse_ocr(text):
    """Label-based OCR baseline, deliberately independent of template coordinates."""
    import re
    labels = {'vendor': r'Vendor', 'invoice_id': r'Invoice\s*ID', 'date': r'Date', 'total_amount': r'Total'}
    fields = {}
    for key, label in labels.items():
        match = re.search(rf'^\s*{label}\s*:?\s*(?:\n\s*)?([^\n]+)', text, re.I | re.M)
        fields[key] = match.group(1).strip() if match else None
    return {'fields': fields}


def run_ocr(cfg):
    run = validate_run(cfg)
    executable = shutil.which('tesseract')
    if not executable:
        raise RuntimeError('Optional OCR baseline requires the tesseract executable; no OCR results were generated')
    output = run / 'ocr'
    output.mkdir(exist_ok=False)
    metrics = {}
    for split in TEST_SPLITS:
        golds = read_jsonl(run / 'data' / f'{split}.jsonl')
        predictions, times = [], []
        for gold in golds:
            start = time.perf_counter()
            result = subprocess.run([executable, gold['image'], 'stdout', '--psm', '6'],
                                    capture_output=True, text=True, check=True)
            times.append(time.perf_counter() - start)
            predictions.append({'id': gold['id'], 'raw': json.dumps(parse_ocr(result.stdout)),
                                'ocr_text': result.stdout, 'latency_seconds': times[-1]})
        write_jsonl(output / f'preds_{split}.jsonl', predictions)
        metrics[split] = score_extraction(golds, align_predictions(golds, predictions))
        metrics[split]['mean_latency_seconds'] = sum(times) / len(times)
    save_json(output / 'metrics.json', metrics)
    save_json(output / 'metadata.json', {
        'system': 'ocr', 'environment': environment(), 'config': cfg,
        'dataset_manifest_sha256': sha256(run / 'data/manifest.json'),
        'tesseract_version': subprocess.run([executable, '--version'], capture_output=True, text=True).stdout,
        'peak_allocated_gpu_bytes': None,
    })
    write_report(cfg)
    return metrics


def write_report(cfg):
    run = Path(cfg['run_dir'])
    lines = ['# Invoice extraction experiment', '',
             'Synthetic evaluation only. Pending entries are unmeasured, not zero scores.',
             'Overfit results are training-set diagnostics and are excluded from this table.', '',
             '| System | Split | Valid JSON | Schema | Field exact | Document exact | Mean seconds |',
             '|---|---|---:|---:|---:|---:|---:|']
    failures = []
    for system in ('ocr', 'zero_shot', 'lora'):
        path = run / system / 'metrics.json'
        measured = json.loads(path.read_text()) if path.exists() else {}
        if measured:
            metadata = json.loads((run / system / 'metadata.json').read_text())
            if metadata['dataset_manifest_sha256'] != sha256(run / 'data/manifest.json') or metadata['config'] != cfg:
                raise ValueError('Cannot compare results from different data/configurations')
            if system == 'lora' and (run / 'zero_shot/metadata.json').exists():
                baseline = json.loads((run / 'zero_shot/metadata.json').read_text())
                if baseline.get('resolved_model_revision') != metadata.get('resolved_model_revision'):
                    raise ValueError('Baseline and LoRA use different base-model revisions')
        for split in TEST_SPLITS:
            m = measured.get(split)
            if m is None:
                lines.append(f'| {system} | {split} | pending | pending | pending | pending | pending |')
                continue
            lines.append(f"| {system} | {split} | {m['json_parse_rate']:.3f} | {m['schema_valid_rate']:.3f} | "
                         f"{m['field_exact_match']:.3f} | {m['document_exact_match']:.3f} | {m['mean_latency_seconds']:.3f} |")
            golds = {r['id']: r for r in read_jsonl(run / 'data' / f'{split}.jsonl')}
            predictions = {r['id']: r for r in read_jsonl(run / system / f'preds_{split}.jsonl')}
            for row_id in m['failure_ids'][:5]:
                failures.append({'system': system, 'split': split, 'id': row_id,
                                 'image': golds[row_id]['image'], 'gold': golds[row_id]['fields'],
                                 'raw': predictions.get(row_id, {}).get('raw')})
    lines += ['', 'Exact match normalizes case and whitespace only; missing predictions count as failures.',
              'Held-out layouts are 2/3; train/validation use layouts 0/1. All capture degradation is benign.',
              'Per-field scores, raw predictions, package versions and GPU memory are in the run artifacts.', '']
    (run / 'REPORT.md').write_text('\n'.join(lines))
    save_json(run / 'failure_cases.json', failures)
