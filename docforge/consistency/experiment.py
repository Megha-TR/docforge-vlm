"""Small paired visual feasibility test, not a forgery benchmark."""
import json
import random
import time
from pathlib import Path
from PIL import ImageDraw
from docforge.consistency import SYSTEM_PROMPT, USER_PROMPT, parse_visual
from docforge.data.synthesize import _font
from docforge.joint.data import render, positions, sample_fields, fit_text
from docforge.extraction.data import sha256
from docforge.extraction.experiment import environment, save_json
from docforge.utils.io import read_jsonl, write_jsonl

TYPES = ('duplicate_field', 'font_mismatch', 'background_patch')


def prepare_validation(run):
    """Freeze a broader suite before viewing results; never pass labels to Qwen."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    (run/'images').mkdir()
    rows, old_state = [], random.getstate()
    random.seed(20261219)
    try:
        for kind in ('id_card', 'invoice', 'bank_statement'):
            key = {'id_card':'dob', 'invoice':'total_amount', 'bank_statement':'closing_balance'}[kind]
            for category in TYPES:
                for template in range(4):
                    fields = sample_fields(kind)
                    source = f'{kind}-{category}-layout-{template}'
                    clean = render(kind, fields, template)
                    draw = ImageDraw.Draw(clean)
                    style = ('standard', 'bold_values', 'colored_values', 'standard')[template]
                    if template in (1,2):
                        for field, (x,y) in positions(kind,template).items():
                            draw.rectangle((x-3,y-3,718,y+36),
                                           fill=(255,224,0) if template==2 else (250,250,247))
                            fit_text(draw,(x,y),fields[field],718,bold=template==1)
                    altered = clean.copy()
                    draw = ImageDraw.Draw(altered)
                    x,y = positions(kind,template)[key]
                    if category == 'duplicate_field':
                        fit_text(draw,(50,875),fields[key],718)
                    elif category == 'font_mismatch':
                        draw.rectangle((x-3,y-3,718,y+68),
                                       fill=(255,224,0) if template==2 else (250,250,247))
                        fit_text(draw,(x,y),fields[key],718,size=56,bold=True)
                    else:
                        draw.rectangle((x-3,y-3,718,y+36),fill=(70,230,255) if template==2 else (255,224,0))
                        fit_text(draw,(x,y),fields[key],718,bold=template==1)
                    for label,image in (('none',clean),(category,altered)):
                        row_id = f'{source}-{label}'
                        path = run/'images'/f'{row_id}.png'
                        image.save(path)
                        rows.append({'id':row_id,'source_id':source,'image':str(path),
                                     'issue_type':label,'doc_type':kind,'layout':template,
                                     'benign_style':style})
    finally:
        random.setstate(old_state)
    random.Random(7301).shuffle(rows)
    write_jsonl(run/'examples.jsonl',rows)
    save_json(run/'protocol.json',{'suite':'validation-v1','seed':20261219,
              'system_prompt':SYSTEM_PROMPT,'user_prompt':USER_PROMPT,
              'decision_rule':'Retain a visual category only if at least 10 of its 12 positives have the exact issue category and at least 10 of its 12 paired negatives are none. Abstentions are errors. No prompt tuning on this suite.',
              'limits':'36 paired synthetic sources, 72 images; not real-world or unseen-renderer evidence.'})
    save_json(run/'manifest.json',{str(p.relative_to(run)):sha256(p)
              for p in sorted(run.rglob('*')) if p.is_file()})
    save_json(run/'environment.json',environment())
    return rows


def prepare(run):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    (run / 'images').mkdir()
    rows = []
    for i in range(6):
        fields = {'vendor': f'Cedar Supplies {i+1}', 'invoice_id': f'INV-{4100+i}',
                  'date': '2026-12-01', 'total_amount': f'{120+i}.00',
                  'currency': 'USD', 'buyer': f'Customer {i+1}'}
        template, category = i % 2, TYPES[i // 2]
        clean = render('invoice', fields, template)
        altered = clean.copy()
        draw = ImageDraw.Draw(altered)
        x, y = positions('invoice', template)['total_amount']
        if category == 'duplicate_field':
            draw.text((50, 875), fields['invoice_id'], font=_font(24), fill=(20,20,20))
        elif category == 'font_mismatch':
            draw.rectangle((x, y, 718, y+65), fill=(250,250,247))
            draw.text((x,y), fields['total_amount'], font=_font(56, True), fill=(20,20,20))
        else:
            draw.rectangle((x-4,y-4,718,y+36), fill=(255,224,0))
            draw.text((x,y), fields['total_amount'], font=_font(24), fill=(20,20,20))
        for label, image in (('none', clean), (category, altered)):
            row_id = f'pair-{i:02d}-{label}'
            path = run / 'images' / f'{row_id}.png'
            image.save(path)
            rows.append({'id': row_id, 'source_id': f'pair-{i:02d}', 'image': str(path),
                         'issue_type': label})
    write_jsonl(run / 'examples.jsonl', rows)
    save_json(run / 'manifest.json', {str(p.relative_to(run)): sha256(p)
              for p in sorted(run.rglob('*')) if p.is_file()})
    save_json(run / 'environment.json', environment())
    return rows


def score(rows, predictions):
    gold = {r['id']:r['issue_type'] for r in rows}
    by_id = {p['id']:parse_visual(p['raw'])['issue_type'] for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) - set(gold):
        raise ValueError('Duplicate or unknown prediction IDs')
    tp = fp = fn = tn = covered = correct = 0
    failures = []
    for row_id, label in gold.items():
        prediction = by_id.get(row_id, 'uncertain')
        if prediction == 'uncertain':
            failures.append(row_id)
            continue
        covered += 1
        correct += prediction == label
        positive, predicted = label != 'none', prediction != 'none'
        tp += positive and predicted
        fp += not positive and predicted
        fn += positive and not predicted
        tn += not positive and not predicted
        if label != prediction:
            failures.append(row_id)
    n = len(gold)
    positives = sum(label != 'none' for label in gold.values())
    negatives = n - positives
    return {'n': n, 'unique_sources': len({r['source_id'] for r in rows}),
            'category_accuracy': correct/n if n else 0,
            'detection_accuracy': (tp+tn)/n if n else 0,
            'coverage': covered/n if n else 0,
            'detection_recall_including_abstentions': tp/positives if positives else None,
            'clean_acceptance_rate_including_abstentions': tn/negatives if negatives else None,
            'false_positive_rate_on_covered_clean': fp/(fp+tn) if fp+tn else None,
            'confusion_on_covered': {'tp':tp,'fp':fp,'fn':fn,'tn':tn},
            'failure_ids': failures, 'abstentions': n-covered}


def evaluate(run):
    import torch
    from docforge.models import load_processor, load_base_model
    from docforge.eval.harness import generate_one
    from docforge.extraction.experiment import require_cuda
    require_cuda()
    run = Path(run)
    if (run / 'predictions.jsonl').exists():
        raise FileExistsError('Preserve existing predictions; choose a fresh run')
    for name, digest in json.loads((run / 'manifest.json').read_text()).items():
        if sha256(run/name) != digest:
            raise ValueError(f'Data changed: {name}')
    protocol = json.loads((run/'protocol.json').read_text()) if (run/'protocol.json').exists() else {
        'system_prompt':SYSTEM_PROMPT,'user_prompt':USER_PROMPT}
    system_prompt, user_prompt = protocol['system_prompt'], protocol['user_prompt']
    name = 'Qwen/Qwen2-VL-2B-Instruct'
    processor = load_processor(name)
    processor.image_processor.min_pixels = 200704
    processor.image_processor.max_pixels = 401408
    model = load_base_model(name, gradient_checkpointing=False)
    model.eval()
    rows, predictions = read_jsonl(run / 'examples.jsonl'), []
    save_json(run / 'evaluation_metadata.json', {'environment':environment(), 'model':name,
              'resolved_model_revision':getattr(model.config, '_commit_hash', None),
              'gpu':torch.cuda.get_device_name(0), 'system_prompt':system_prompt,
              'user_prompt':user_prompt, 'max_new_tokens':160,
              'min_pixels':200704,'max_pixels':401408,
              'manifest_sha256':sha256(run/'manifest.json')})
    with (run/'predictions.jsonl').open('x') as output:
        for row in rows:
            torch.cuda.synchronize()
            start = time.perf_counter()
            raw = generate_one(model, processor, row['image'], 160,
                     row={'system_prompt':system_prompt,'user_prompt':user_prompt})
            torch.cuda.synchronize()
            prediction = {'id':row['id'], 'raw':raw, 'prediction':parse_visual(raw),
                          'latency_seconds':time.perf_counter()-start}
            predictions.append(prediction)
            output.write(json.dumps(prediction)+'\n')
            output.flush()
            print(f"{len(predictions)}/{len(rows)} {row['id']}: {prediction['prediction']}", flush=True)
    metrics = summarize(rows, predictions)
    save_json(run/'metrics.json', metrics)
    (run/'REPORT.md').write_text('# Obvious document issue feasibility test\n\n'
        f'Zero-shot Qwen, {len(rows)} images from {len({r["source_id"] for r in rows})} paired synthetic sources. '
        'One conspicuous issue per altered image. Pairs are correlated. '
        'This is a feasibility test, not a held-out trained-model or authenticity result. '
        'Arithmetic/date rules operate separately on supplied fields and are not measured here.\n\n'
        '```json\n'+json.dumps(metrics,indent=2)+'\n```\n')
    print(json.dumps(metrics,indent=2), flush=True)
    return metrics


def summarize(rows, predictions):
    metrics = score(rows, predictions)
    if rows and 'doc_type' in rows[0]:
        by_id = {p['id']:p for p in predictions}
        metrics['by_document_type'] = {kind:score([r for r in rows if r['doc_type']==kind],
             [by_id[r['id']] for r in rows if r['doc_type']==kind]) for kind in ('id_card','invoice','bank_statement')}
        metrics['by_benign_style'] = {style:score([r for r in rows if r['benign_style']==style],
             [by_id[r['id']] for r in rows if r['benign_style']==style]) for style in ('standard','bold_values','colored_values')}
        decisions = {}
        for category in TYPES:
            sources = {r['source_id'] for r in rows if r['issue_type']==category}
            subset = [r for r in rows if r['source_id'] in sources]
            result = score(subset,[by_id[r['id']] for r in subset])
            confusion = result['confusion_on_covered']
            exact_positives = sum(parse_visual(by_id[r['id']]['raw'])['issue_type']==category
                                  for r in subset if r['issue_type']==category)
            result['exact_positive_categories'] = exact_positives
            result['retain_for_further_validation'] = exact_positives>=10 and confusion['tn']>=10
            decisions[category] = result
        metrics['by_issue_family'] = decisions
    return metrics


def rescore(run):
    """Preserve original strict scores; transparently normalize whole JSON fences."""
    run = Path(run)
    if (run/'rescored_metrics.json').exists():
        raise FileExistsError('Rescored output already exists')
    rows, predictions = read_jsonl(run/'examples.jsonl'), read_jsonl(run/'predictions.jsonl')
    if len(predictions) != len(rows):
        raise ValueError('Wait for the complete fixed evaluation before rescoring')
    metrics = summarize(rows, predictions)
    def strict_json(raw):
        try:
            json.loads(raw)
            return True
        except (ValueError, TypeError):
            return False
    metrics['strict_json_parse_rate'] = sum(strict_json(p['raw']) for p in predictions)/len(rows)
    metrics['posthoc_change'] = 'Remove only a single whole-response Markdown JSON fence. Prompt, predictions and labels unchanged. Original metrics.json retained.'
    save_json(run/'rescored_metrics.json',metrics)
    save_json(run/'rescoring_environment.json',environment())
    (run/'RESCORED_REPORT.md').write_text('# Fixed visual issue evaluation: normalized output scoring\n\n'
        'Original strict scores and all raw outputs are retained. The only posthoc change is accepting '
        'a whole-response Markdown JSON fence. No prompt or category changes. '
        '36 paired synthetic sources, 72 images, shared renderer; this does not establish real-document reliability.\n\n'
        '```json\n'+json.dumps(metrics,indent=2)+'\n```\n')
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics
