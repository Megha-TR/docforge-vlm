"""Deterministic invoice sources with grouped splits and held-out layouts."""
from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from docforge.data.synthesize import _font
from docforge.extraction import FIELDS, SYSTEM_PROMPT, USER_PROMPT
from docforge.utils.io import read_jsonl, write_jsonl

GENERATOR_VERSION = 1
TEST_SPLITS = ('test_clean', 'test_degraded', 'test_unseen_clean', 'test_unseen_degraded')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_invoice(fields, template):
    """Four explicit layouts; 0/1 are seen and 2/3 are held out from fitting."""
    image = Image.new('RGB', (768, 1024), (252, 252, 248))
    draw = ImageDraw.Draw(image)
    title = ('INVOICE', 'BILLING INVOICE', 'SALES INVOICE', 'INVOICE SUMMARY')[template]
    draw.text((42, 40), title, fill=(20, 40, 65), font=_font(32, bold=True))
    draw.line((42, 98, 726, 98), fill=(80, 100, 120), width=2)
    labels = {'vendor': 'Vendor', 'invoice_id': 'Invoice ID', 'date': 'Date', 'total_amount': 'Total'}
    order = [FIELDS, ('invoice_id', 'date', 'vendor', 'total_amount'),
             ('vendor', 'date', 'total_amount', 'invoice_id'),
             ('date', 'invoice_id', 'total_amount', 'vendor')][template]
    for i, key in enumerate(order):
        y = 150 + i * (120 if template in (0, 2) else 100)
        if template in (0, 2):
            x = 42 if template == 0 else 180
            draw.text((x, y), labels[key], fill=(70, 70, 70), font=_font(20))
            xy = (x, y + 32)
        else:
            draw.rectangle((40, y - 12, 726, y + 52), outline=(170, 180, 185))
            draw.text((55, y), labels[key], fill=(70, 70, 70), font=_font(20))
            xy = (260, y)
        font = _font(26, bold=key == 'total_amount')
        if draw.textbbox(xy, fields[key], font=font)[2] > 726:
            raise ValueError('Generated field would be clipped')
        draw.text(xy, fields[key], fill=(15, 15, 15), font=font)
    draw.text((42, 900), 'Currency: USD', fill=(60, 60, 60), font=_font(20))
    draw.text((42, 952), 'SYNTHETIC EXAMPLE - NOT A VALID INVOICE', fill=(90, 90, 90), font=_font(18))
    return image


def degrade(image):
    """Moderate capture degradation, never a content-manipulation label."""
    image = ImageEnhance.Brightness(image).enhance(0.85)
    image = image.filter(ImageFilter.GaussianBlur(0.7))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=50)
    buffer.seek(0)
    with Image.open(buffer) as encoded:
        return encoded.convert('RGB')


def build_extraction_dataset(cfg, output_dir):
    output = Path(output_dir)
    counts = {key: int(cfg[key]) for key in ('num_train', 'num_val', 'num_test')}
    if counts['num_train'] < 16 or min(counts.values()) < 1:
        raise ValueError('Need at least 16 training sources and nonempty validation/test sets')
    # Never silently combine new gold with a prior run.
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    rng = random.Random(int(cfg['seed']))
    splits = {name: [] for name in ('train', 'val', *TEST_SPLITS)}
    groups = [('train', counts['num_train'], (0, 1)), ('val', counts['num_val'], (0, 1)),
              ('test', counts['num_test'], (0, 1)), ('test_unseen', counts['num_test'], (2, 3))]
    for group, count, templates in groups:
        for i in range(count):
            source_id = f'{group}-{i:05d}'
            fields = {'vendor': f'{rng.choice(("Cedar", "Orbit", "Nova", "Summit"))} Supplies {rng.randint(10, 99)}',
                      'invoice_id': f'INV-{rng.getrandbits(48):012X}',
                      'date': f'{rng.randint(2020, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}',
                      'total_amount': f'{rng.randint(100, 9999):,}.{rng.randint(0, 99):02d}'}
            template = templates[i % len(templates)]
            original = render_invoice(fields, template)
            variants = ('clean', 'degraded') if group.startswith('test') else ('clean',)
            for quality in variants:
                split = f'{group}_{quality}' if group.startswith('test') else group
                image = original if quality == 'clean' else degrade(original)
                path = output / 'images' / f'{source_id}-{quality}.png'
                image.save(path)
                splits[split].append({
                    'id': f'{source_id}-{quality}', 'source_id': source_id, 'template_id': template,
                    'image': str(path), 'fields': fields, 'task': 'invoice_extraction',
                    'content_manipulated': False, 'capture_quality': quality,
                    'readability': 'unreviewed', 'split': split,
                    'system_prompt': SYSTEM_PROMPT, 'user_prompt': USER_PROMPT,
                    'target': json.dumps({'fields': fields}, ensure_ascii=False),
                })
    for split, rows in splits.items():
        write_jsonl(output / f'{split}.jsonl', rows)
    write_jsonl(output / 'overfit.jsonl', splits['train'][:16])
    # Visual audit sheet: clean and degraded samples from every evaluation layout.
    preview = Image.new('RGB', (4 * 384, 2 * 512), 'white')
    for col, split in enumerate(TEST_SPLITS):
        for row, sample in enumerate(splits[split][:2]):
            with Image.open(sample['image']) as image:
                preview.paste(image.resize((384, 512)), (col * 384, row * 512))
    preview.save(output / 'preview.png')
    manifest = {'generator_version': GENERATOR_VERSION, 'config': cfg,
                'counts': {k: len(v) for k, v in splits.items()},
                'files': {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob('*')) if p.is_file()},
                'limitations': 'Synthetic layouts only. Degraded-field readability requires visual review. No fraud labels.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    verify_dataset(output)
    return manifest


def verify_dataset(output_dir):
    output = Path(output_dir)
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(output / name) != digest:
            raise ValueError(f'Dataset changed: {name}')
    rows = {name: read_jsonl(output / f'{name}.jsonl') for name in manifest['counts']}
    if any(len(rows[name]) != count for name, count in manifest['counts'].items()):
        raise ValueError('Dataset counts differ from the manifest')
    sources = {name: {r['source_id'] for r in values} for name, values in rows.items()}
    all_ids = [r['id'] for values in rows.values() for r in values]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('Duplicate example IDs')
    families = [sources['train'], sources['val'], sources['test_clean'], sources['test_unseen_clean']]
    for i, a in enumerate(families):
        if any(a & b for b in families[i + 1:]):
            raise ValueError('Source leakage across dataset partitions')
    for clean, noisy in [('test_clean', 'test_degraded'), ('test_unseen_clean', 'test_unseen_degraded')]:
        if sources[clean] != sources[noisy]:
            raise ValueError('Clean and degraded evaluation sources must match')
        a = {r['source_id']: (r['fields'], r['template_id']) for r in rows[clean]}
        b = {r['source_id']: (r['fields'], r['template_id']) for r in rows[noisy]}
        if a != b:
            raise ValueError('Paired evaluation targets differ')
    train_templates = {r['template_id'] for r in rows['train'] + rows['val']}
    if train_templates & {r['template_id'] for r in rows['test_unseen_clean']}:
        raise ValueError('Held-out template leakage')
    if read_jsonl(output / 'overfit.jsonl') != rows['train'][:16]:
        raise ValueError('Overfit subset must be the first 16 training sources')
    return manifest
