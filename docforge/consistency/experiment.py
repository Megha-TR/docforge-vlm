"""Small paired visual feasibility test, not a forgery benchmark."""
import json
import time
from pathlib import Path
from PIL import ImageDraw
from docforge.consistency import SYSTEM_PROMPT, USER_PROMPT, parse_visual
from docforge.data.synthesize import _font
from docforge.joint.data import render, positions
from docforge.extraction.data import sha256
from docforge.extraction.experiment import environment, save_json
from docforge.utils.io import read_jsonl, write_jsonl

TYPES = ('duplicate_field', 'font_mismatch', 'background_patch')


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
    return {'n': n, 'unique_sources': len({r['source_id'] for r in rows}),
            'category_accuracy': correct/n if n else 0,
            'detection_accuracy': (tp+tn)/n if n else 0,
            'coverage': covered/n if n else 0,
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
    name = 'Qwen/Qwen2-VL-2B-Instruct'
    processor = load_processor(name)
    processor.image_processor.min_pixels = 200704
    processor.image_processor.max_pixels = 401408
    model = load_base_model(name, gradient_checkpointing=False)
    model.eval()
    rows, predictions = read_jsonl(run / 'examples.jsonl'), []
    save_json(run / 'evaluation_metadata.json', {'environment':environment(), 'model':name,
              'resolved_model_revision':getattr(model.config, '_commit_hash', None),
              'gpu':torch.cuda.get_device_name(0), 'system_prompt':SYSTEM_PROMPT,
              'user_prompt':USER_PROMPT, 'max_new_tokens':160,
              'min_pixels':200704,'max_pixels':401408,
              'manifest_sha256':sha256(run/'manifest.json')})
    with (run/'predictions.jsonl').open('x') as output:
        for row in rows:
            torch.cuda.synchronize()
            start = time.perf_counter()
            raw = generate_one(model, processor, row['image'], 160,
                     row={'system_prompt':SYSTEM_PROMPT,'user_prompt':USER_PROMPT})
            torch.cuda.synchronize()
            prediction = {'id':row['id'], 'raw':raw, 'prediction':parse_visual(raw),
                          'latency_seconds':time.perf_counter()-start}
            predictions.append(prediction)
            output.write(json.dumps(prediction)+'\n')
            output.flush()
            print(f"{len(predictions)}/{len(rows)} {row['id']}: {prediction['prediction']}", flush=True)
    metrics = score(rows, predictions)
    save_json(run/'metrics.json', metrics)
    (run/'REPORT.md').write_text('# Obvious document issue feasibility test\n\n'
        'Zero-shot Qwen, 12 images from 6 paired synthetic invoice sources. '
        'One conspicuous issue per altered image. Pairs are correlated. '
        'This is a feasibility test, not a held-out trained-model or authenticity result. '
        'Arithmetic/date rules operate separately on supplied fields and are not measured here.\n\n'
        '```json\n'+json.dumps(metrics,indent=2)+'\n```\n')
    print(json.dumps(metrics,indent=2), flush=True)
    return metrics
