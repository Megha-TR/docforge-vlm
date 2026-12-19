"""Controlled content edits with regional masks and source-level split isolation."""
import io
import json
import random
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageEnhance, features

from docforge.data.synthesize import GENERATORS, _font
from docforge.extraction.data import sha256
from docforge.joint import SYSTEM_PROMPT, USER_PROMPT, EXTRACTION_PROMPT, EXTRACTION_SYSTEM_PROMPT
from docforge.utils.io import write_jsonl, read_jsonl
from docforge.utils.prompts import FIELD_SCHEMA

SPLITS = ('test_clean', 'test_noisy', 'test_unseen', 'test_adversarial')
OPERATORS = ('font_swap', 'field_paste', 'copy_move')


def sample_fields(kind):
    _, fields = GENERATORS[kind](1024, 768)
    if kind == 'bank_statement':
        dates = fields['statement_period'].split(' - ')
        fields['statement_period'] = ' - '.join(sorted(dates, key=lambda value: datetime.strptime(value, '%d/%m/%Y')))
    return fields


def fit_text(draw, xy, value, max_right, size=24, bold=False, fill=(20, 20, 20)):
    for scale in range(size, 11, -1):
        font = _font(scale, bold)
        if draw.textbbox(xy, value, font=font)[2] <= max_right:
            draw.text(xy, value, font=font, fill=fill)
            return
    raise ValueError('Field cannot fit without clipping')


def positions(kind, template):
    keys = list(FIELD_SCHEMA[kind])
    if template in (1, 3):
        keys = keys[1:] + keys[:1]
    if template == 3:
        keys.reverse()
    return {key: ((50 if template != 2 else 180) if template % 2 == 0 else 300,
                  160 + i * 110 + (32 if template % 2 == 0 else 0)) for i, key in enumerate(keys)}


def render(kind, fields, template):
    image = Image.new('RGB', (768, 1024), (250, 250, 247))
    draw = ImageDraw.Draw(image)
    fit_text(draw, (50, 40), kind.replace('_', ' ').upper(), 718, size=32, bold=True)
    draw.line((50, 105, 718, 105), fill=(80, 100, 120), width=2)
    for key, (x, y) in positions(kind, template).items():
        label_xy = (x, y - 32) if template % 2 == 0 else (50, y)
        fit_text(draw, label_xy, key.replace('_', ' ').title(), 718, size=18)
        fit_text(draw, (x, y), fields[key], 718)
    draw.text((50, 980), 'SYNTHETIC DOCUMENT - NOT VALID', font=_font(18), fill=(90, 90, 90))
    return image


def edit(image, fields, kind, template, operator, rng, exclude=()):
    result, fields = image.copy(), dict(fields)
    draw = ImageDraw.Draw(result)
    key = rng.choice([key for key in fields if key not in exclude])
    x, y = positions(kind, template)[key]
    if operator == 'copy_move':
        # Duplicate a readable field band into an otherwise empty footer. This
        # changes pixels without changing the values of the original fields.
        result.paste(image.crop((x, y, 718, y + 34)), (50, 875))
    else:
        alternatives = sample_fields(kind)
        value = alternatives[key]
        fields[key] = value
        paper = (250, 250, 247) if operator == 'font_swap' else (226, 233, 240)
        draw.rectangle((x, y, 718, y + 34), fill=paper)
        fit_text(draw, (x, y), value, 718, size=28 if operator == 'font_swap' else 24,
                 bold=operator == 'font_swap')
    if ImageChops.difference(image, result).getbbox() is None:
        raise ValueError('Content-edit operator produced no visible change')
    return result, fields


def capture(image):
    image = ImageEnhance.Brightness(image).enhance(0.82).filter(ImageFilter.GaussianBlur(0.7))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=45)
    buffer.seek(0)
    with Image.open(buffer) as encoded:
        return encoded.convert('RGB')


def prepare_data(cfg, output):
    output = Path(output)
    if any(int(cfg[key]) < 6 or int(cfg[key]) % 6 for key in ('num_train', 'num_val', 'num_test')):
        raise ValueError('Counts must be positive multiples of six for balanced document/label groups')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    (output / 'masks').mkdir()
    rng = random.Random(cfg['seed'])
    old_state = random.getstate()
    random.seed(cfg['seed'])
    rows = {split: [] for split in ('train', 'val', *SPLITS)}
    try:
        groups = [('train', cfg['num_train'], (0, 1)), ('val', cfg['num_val'], (0, 1)),
                  ('test', cfg['num_test'], (0, 1)), ('unseen', cfg['num_test'], (2, 3))]
        for group, n, templates in groups:
            for i in range(n):
                kind = tuple(FIELD_SCHEMA)[i % 3]
                manipulated = (i // 3) % 2 == 1
                # Both labels must appear in both templates, independently.
                template = templates[(i // 6) % len(templates)]
                source = f'{group}-{i:05d}'
                original_fields = sample_fields(kind)
                original = render(kind, original_fields, template)
                operator = OPERATORS[(i // 6 + i % 3) % len(OPERATORS)]
                base, fields = (edit(original, original_fields, kind, template, operator, rng)
                                if manipulated else (original, original_fields))
                variants = ('clean', 'noisy') if group == 'test' else ('unseen', 'adversarial') if group == 'unseen' else (group,)
                for variant in variants:
                    current, targets, operations = base.copy(), dict(fields), [operator] if manipulated else []
                    if variant == 'adversarial' and manipulated:
                        second = OPERATORS[(OPERATORS.index(operator) + 1) % 3]
                        current, targets = edit(current, targets, kind, template, second, rng,
                                                exclude=[k for k in targets if targets[k] != original_fields[k]])
                        operations.append(second)
                    mask = ImageChops.difference(original, current).convert('L').point(lambda p: 255 if p else 0)
                    degraded = variant in ('noisy', 'adversarial') or (group in ('train', 'val') and (i // 12) % 2 == 1)
                    if degraded:
                        current = capture(current)
                    split = f'test_{variant}' if group in ('test', 'unseen') else group
                    row_id = f'{source}-{variant}'
                    image_path, mask_path = output / 'images' / f'{row_id}.png', output / 'masks' / f'{row_id}.png'
                    current.save(image_path)
                    mask.save(mask_path)
                    target = {'doc_type': kind, 'fields': targets, 'is_tampered': manipulated,
                              'tamper_type': '+'.join(operations) if manipulated else 'none'}
                    rows[split].append(dict(id=row_id, source_id=source, template_id=template, image=str(image_path),
                                            manipulation_mask=str(mask_path), capture_quality='degraded' if degraded else 'clean',
                                            system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT,
                                            target=json.dumps(target), **target))
    finally:
        random.setstate(old_state)
    for split, examples in rows.items():
        write_jsonl(output / f'{split}.jsonl', examples)
        extraction = []
        for row in examples:
            row = dict(row, user_prompt=EXTRACTION_PROMPT, system_prompt=EXTRACTION_SYSTEM_PROMPT)
            row['target'] = json.dumps({'doc_type': row['doc_type'], 'fields': row['fields']})
            extraction.append(row)
        write_jsonl(output / f'{split}_extraction.jsonl', extraction)
    write_jsonl(output / 'overfit.jsonl', rows['train'][:12])
    rendering = {'freetype_version': features.version_module('freetype2'), 'fonts': {}}
    for bold in (False, True):
        font = _font(24, bold)
        path = Path(font.path) if hasattr(font, 'path') else None
        rendering['fonts']['bold' if bold else 'regular'] = {
            'path': str(path) if path else None, 'sha256': sha256(path) if path and path.is_file() else None}
    (output / 'rendering_environment.json').write_text(json.dumps(rendering, indent=2))
    manifest = {'generator_version': 5, 'config': cfg, 'counts': {s: len(v) for s, v in rows.items()},
                'files': {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob('*')) if p.is_file()},
                'mask_definition': 'Changed pixels before capture degradation; this is a synthetic edit mask, not a fraud mask.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    verify_data(output)
    return manifest


def verify_data(output):
    output = Path(output)
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(output / name) != digest:
            raise ValueError(f'Dataset changed: {name}')
    splits = {s: read_jsonl(output / f'{s}.jsonl') for s in manifest['counts']}
    families = [splits[s] for s in ('train', 'val', 'test_clean', 'test_unseen')]
    for i, rows in enumerate(families):
        ids = {r['source_id'] for r in rows}
        if any(ids & {r['source_id'] for r in later} for later in families[i + 1:]):
            raise ValueError('Source leakage')
    for clean, paired in (('test_clean', 'test_noisy'), ('test_unseen', 'test_adversarial')):
        if {r['source_id'] for r in splits[clean]} != {r['source_id'] for r in splits[paired]}:
            raise ValueError('Paired test sources differ')
    train_templates = {r['template_id'] for r in splits['train'] + splits['val']}
    if train_templates & {r['template_id'] for r in splits['test_unseen']}:
        raise ValueError('Template leakage')
    for split, rows in splits.items():
        if len(rows) != manifest['counts'][split] or sum(r['is_tampered'] for r in rows) * 2 != len(rows):
            raise ValueError('Counts or class balance incorrect')
        for row in rows:
            with Image.open(row['manipulation_mask']) as mask:
                if bool(mask.getbbox()) != row['is_tampered']:
                    raise ValueError('Mask and content label disagree')
    return manifest
