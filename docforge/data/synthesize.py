from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from docforge.utils.prompts import FIELD_SCHEMA


FIRST_NAMES = [
    # Indian
    "Aarav", "Diya", "Rohan", "Meera", "Kabir", "Ananya", "Vikram", "Isha", "Arjun", "Nisha",
    "Priya", "Ravi", "Sunita", "Deepak", "Kavya", "Amit", "Pooja", "Rahul", "Sneha", "Nikhil",
    # International
    "James", "Emma", "Luca", "Sofia", "Mateo", "Olivia", "Noah", "Amelia", "Ethan", "Isabella",
    "Chen", "Wei", "Aisha", "Omar", "Fatima", "Ali", "Yuki", "Hana", "Diego", "Camila",
]
LAST_NAMES = [
    # Indian
    "Sharma", "Patel", "Iyer", "Khan", "Nair", "Gupta", "Reddy", "Das", "Singh", "Joseph",
    "Verma", "Mehta", "Bose", "Pillai", "Mishra", "Joshi", "Sinha", "Rao", "Chatterjee", "Nambiar",
    # International
    "Smith", "Johnson", "Brown", "Garcia", "Martinez", "Li", "Wang", "Kumar", "Silva", "Müller",
    "Anderson", "Taylor", "Wilson", "Moore", "Jackson", "Lee", "Harris", "Clark", "Lewis", "Robinson",
]
CITIES = [
    # Indian
    "Bengaluru", "Mumbai", "Hyderabad", "Chennai", "Pune", "Delhi", "Kochi", "Jaipur",
    "Ahmedabad", "Kolkata", "Surat", "Visakhapatnam",
    # International
    "London", "New York", "Singapore", "Dubai", "Toronto", "Sydney", "Berlin", "Paris",
    "Tokyo", "São Paulo", "Cape Town", "Amsterdam",
]
VENDORS = [
    "Nova Supplies", "Orbit Retail", "Pixel Labs", "Cedar Foods", "Helix Pharma", "Summit Tools",
    "Apex Logistics", "Zenith Corp", "Blue River Trading", "Ironclad Solutions",
    "Pacific Ventures", "Sterling Imports", "Horizon Systems", "Delta Commerce",
]
CURRENCIES = ["INR", "USD", "EUR", "GBP", "SGD"]


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    # Prefer common system fonts; fall back to default bitmap font.
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rand_name() -> str:
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def _rand_id() -> str:
    return f"{random.randint(1000, 9999)} {random.randint(1000, 9999)} {random.randint(1000, 9999)}"


def _rand_date() -> str:
    return f"{random.randint(1, 28):02d}/{random.randint(1, 12):02d}/{random.randint(1985, 2005)}"


def _rand_money() -> str:
    return f"{random.randint(500, 95000):,}.00"


@dataclass
class DocSample:
    image: Image.Image
    doc_type: str
    fields: dict[str, Any]
    is_tampered: bool
    tamper_type: str
    rationale: str
    confidence: float
    split_tag: str  # clean | noisy | adversarial (for eval routing)


def _blank(h: int, w: int, color=(245, 245, 248)) -> Image.Image:
    return Image.new("RGB", (w, h), color)


def _field_layout(doc_type: str, key: str) -> tuple[int, int, str]:
    keys = FIELD_SCHEMA[doc_type]
    if doc_type == "id_card":
        labels = {"full_name": "Name", "dob": "DOB", "id_number": "ID No"}
        return 230, 120 + keys.index(key) * 40, labels.get(key, key.title())
    start, gap = (120, 42) if doc_type == "invoice" else (100, 40)
    return 40, start + keys.index(key) * gap, key.replace("_", " ").title()


def _draw_field(img: Image.Image, doc_type: str, key: str, value: str,
                *, size: int = 22, bold: bool = False, ink=(10, 10, 10)) -> None:
    """Render complete labels and values within the image margin."""
    x, y, label = _field_layout(doc_type, key)
    draw = ImageDraw.Draw(img)
    text = f"{label}: {value}"
    for font_size in range(size, 7, -1):
        font = _font(font_size, bold=bold)
        if draw.textbbox((x, y), text, font=font)[2] <= img.width - 20:
            draw.text((x, y), text, fill=ink, font=font)
            return
    raise ValueError(f"{doc_type}.{key} cannot fit in image width {img.width}")


def _obscure_fields(fields: dict, doc_type: str, rect: tuple[int, int, int, int], width: int) -> dict:
    """Mark covered values unreadable rather than supervising invisible text."""
    values = dict(fields)
    for key in values:
        x, y, _ = _field_layout(doc_type, key)
        if rect[0] < width - 20 and rect[2] > x and rect[1] < y + 30 and rect[3] > y:
            values[key] = None
    return values


def generate_id_card(h: int, w: int) -> tuple[Image.Image, dict]:
    img = _blank(h, w, (230, 240, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, w - 20, h - 20], outline=(20, 60, 140), width=3)
    draw.rectangle([20, 20, w - 20, 90], fill=(20, 60, 140))
    title_font = _font(28, bold=True)
    body = _font(22)
    small = _font(18)

    fields = {
        "full_name": _rand_name(),
        "dob": _rand_date(),
        "id_number": _rand_id(),
        "address": f"{random.randint(12, 99)} {random.choice(CITIES)} Road",
        "nationality": "Indian",
    }
    draw.text((36, 40), "NATIONAL IDENTITY CARD", fill="white", font=title_font)
    # fake photo box
    draw.rectangle([40, 120, 200, 320], outline=(40, 40, 40), width=2, fill=(200, 210, 220))
    draw.text((70, 200), "PHOTO", fill=(80, 80, 80), font=small)

    y = 120
    for label, key in [
        ("Name", "full_name"),
        ("DOB", "dob"),
        ("ID No", "id_number"),
        ("Address", "address"),
        ("Nationality", "nationality"),
    ]:
        _draw_field(img, "id_card", key, fields[key])
        y += 40
    return img, fields


def generate_invoice(h: int, w: int) -> tuple[Image.Image, dict]:
    img = _blank(h, w, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    title = _font(32, bold=True)
    body = _font(20)
    fields = {
        "vendor": random.choice(VENDORS),
        "invoice_id": f"INV-{random.randint(10000, 99999)}",
        "date": _rand_date(),  # fix #13: use existing helper (proper month + year range)
        "total_amount": _rand_money(),
        "currency": random.choice(CURRENCIES),
        "buyer": _rand_name(),
    }
    draw.text((40, 40), "TAX INVOICE", fill=(0, 0, 0), font=title)
    draw.line([40, 90, w - 40, 90], fill=(0, 0, 0), width=2)
    y = 120
    for k, v in fields.items():
        _draw_field(img, "invoice", k, v, size=20)
        y += 42
    draw.rectangle([40, h - 120, w - 40, h - 40], outline=(180, 180, 180), width=1)
    draw.text((50, h - 95), "Authorized signature", fill=(120, 120, 120), font=body)
    return img, fields


def generate_bank_statement(h: int, w: int) -> tuple[Image.Image, dict]:
    img = _blank(h, w, (250, 252, 255))
    draw = ImageDraw.Draw(img)
    title = _font(28, bold=True)
    body = _font(20)
    small = _font(16)
    opening = random.randint(10000, 80000)
    closing = opening + random.randint(-5000, 15000)
    # fix #17: use _rand_date() for statement_period so dates vary
    period_start = _rand_date()
    period_end = _rand_date()
    fields = {
        "account_holder": _rand_name(),
        "account_number": f"{random.randint(10**11, 10**12 - 1)}",
        "statement_period": f"{period_start} - {period_end}",
        "opening_balance": f"{opening:,}.00",
        "closing_balance": f"{closing:,}.00",
    }
    draw.text((40, 36), "BANK STATEMENT", fill=(0, 50, 100), font=title)
    y = 100
    for k, v in fields.items():
        _draw_field(img, "bank_statement", k, v, size=20)
        y += 40
    # fix #17: populate transaction table with realistic rows
    table_top = y + 10
    draw.rectangle([40, table_top, w - 40, h - 40], outline=(160, 160, 160), width=1)
    draw.text((50, table_top + 8), "Date          Description                  Credit      Debit",
              fill=(30, 30, 30), font=small)
    draw.line([40, table_top + 28, w - 40, table_top + 28], fill=(180, 180, 180), width=1)
    _descriptions = [
        "UPI Transfer", "ATM Withdrawal", "NEFT Credit", "POS Purchase",
        "Online Shopping", "Salary Credit", "Bill Payment", "Fund Transfer",
        "Insurance Premium", "EMI Debit",
    ]
    row_y = table_top + 34
    num_rows = min(random.randint(4, 8), (h - 40 - row_y) // 22)
    for _ in range(num_rows):
        if row_y + 22 > h - 45:
            break
        tx_date = _rand_date()
        desc = random.choice(_descriptions)
        is_credit = random.random() < 0.45
        amount = f"{random.randint(200, 25000):,}.00"
        credit_str = amount if is_credit else ""
        debit_str = "" if is_credit else amount
        draw.text((50, row_y), f"{tx_date:<14}{desc:<30}{credit_str:<12}{debit_str}",
                  fill=(20, 20, 20), font=small)
        row_y += 22
    return img, fields


GENERATORS = {
    "id_card": generate_id_card,
    "invoice": generate_invoice,
    "bank_statement": generate_bank_statement,
}


def apply_noise(img: Image.Image) -> Image.Image:
    ops = [
        lambda i: i.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.8, 2.2))),
        lambda i: ImageEnhance.Brightness(i).enhance(random.uniform(0.7, 1.3)),
        lambda i: ImageEnhance.Contrast(i).enhance(random.uniform(0.75, 1.35)),
        lambda i: i.rotate(random.uniform(-4, 4), expand=False, fillcolor=(245, 245, 245)),
    ]
    out = img.copy()
    for op in random.sample(ops, k=random.randint(1, 2)):
        out = op(out)
    return out


# fix #3: y-positions of the first rendered field line per doc_type
_FIELD_Y_OFFSETS: dict[str, dict[str, int]] = {
    "id_card":         {"full_name": 120, "dob": 160, "id_number": 200, "address": 240, "nationality": 280},
    "invoice":         {"vendor": 120, "invoice_id": 162, "date": 204, "total_amount": 246, "currency": 288, "buyer": 330},
    "bank_statement":  {"account_holder": 100, "account_number": 140, "statement_period": 180,
                        "opening_balance": 220, "closing_balance": 260},
}


def _sample_bg_color(img: Image.Image, y: int, x_start: int = 220) -> tuple[int, int, int]:
    """Sample the background colour near the text origin to use as erase fill."""
    try:
        pixel = img.getpixel((x_start, max(0, y - 2)))
        return pixel[:3] if len(pixel) >= 3 else (245, 245, 248)
    except Exception:
        return (245, 245, 248)


def tamper_font_swap(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    """Overwrite one field value in-place with a mismatched font — the visual inconsistency
    is subtle (wrong weight / size / slant) rather than a conspicuous banner."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    # Choose a field that has a y-position we know about for this doc type
    y_map = _FIELD_Y_OFFSETS.get(doc_type, {})
    candidates = [k for k in fields if k in y_map and fields[k] is not None]
    if not candidates:
        return out, dict(fields), "No readable field available for font replacement."
    key = random.choice(candidates) if candidates else random.choice(list(fields.keys()))
    old = fields[key]
    new_fields = dict(fields)
    # Mutate the value
    if isinstance(old, str) and any(c.isdigit() for c in old):
        new_val = str(random.randint(1000, 9999))
    elif "name" in key or key in {"vendor", "buyer", "account_holder"}:
        new_val = _rand_name()
    else:
        new_val = old[::-1] if len(old) > 3 else _rand_name()  # reverse or random
    new_fields[key] = new_val
    # Erase original text region using the local background colour
    y_pos = y_map.get(key, out.height - 80)
    x_pos, y_pos, _ = _field_layout(doc_type, key)
    bg = _sample_bg_color(out, y_pos, x_start=x_pos)
    draw.rectangle([x_pos, y_pos - 2, out.width - 20, y_pos + 32], fill=bg)
    # Redraw with a mismatched font (different size and weight)
    alt_size = random.choice([s for s in [16, 18, 24, 28] if s != 22])
    alt_bold = random.random() < 0.5
    alt_font = _font(alt_size, bold=alt_bold)
    ink = (random.randint(0, 60),) * 3
    _draw_field(out, doc_type, key, new_val, size=alt_size, bold=alt_bold, ink=ink)
    rationale = f"Field '{key}' shows inconsistent font weight/size suggesting font_swap tampering."
    return out, new_fields, rationale


def tamper_field_paste(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    out = img.copy()
    # paste a rectangular patch from elsewhere (copy-ish paste artifact)
    w, h = out.size
    box_w, box_h = random.randint(80, 160), random.randint(30, 50)
    sx = random.randint(40, max(41, w // 2))
    sy = random.randint(100, max(101, h // 2))
    patch = out.crop((sx, sy, sx + box_w, sy + box_h))
    dx = random.randint(w // 2, max(w // 2 + 1, w - box_w - 20))
    dy = random.randint(h // 2, max(h // 2 + 1, h - box_h - 20))
    out.paste(patch, (dx, dy))
    new_fields = _obscure_fields(fields, doc_type, (dx, dy, dx + box_w, dy + box_h), w)
    return out, new_fields, "Rectangular pasted region inconsistent with surrounding texture."


def tamper_jpeg_recompress(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    import io

    buf = io.BytesIO()
    # fix #10: mix extreme (clearly bad) and realistic (subtle) quality levels
    quality = random.choice([
        random.randint(8, 25),     # 40% chance: extreme — visible block artifacts
        random.randint(40, 65),    # 60% chance: realistic re-save quality range
    ])
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    return out, dict(fields), "Heavy JPEG recompression artifacts typical of re-saved forgeries."


def tamper_copy_move(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    out = img.copy()
    w, h = out.size
    cw, ch = min(120, w // 3), min(60, h // 5)
    # fix #9: randomise both source and destination to prevent trivial positional shortcut
    sx = random.randint(20, max(21, w // 2 - cw - 10))
    sy = random.randint(80, max(81, h // 2 - ch - 10))
    src = (sx, sy, sx + cw, sy + ch)
    patch = out.crop(src)
    dx = random.randint(w // 2, max(w // 2 + 1, w - cw - 20))
    dy = random.randint(h // 2, max(h // 2 + 1, h - ch - 20))
    dest = (dx, dy)
    out.paste(patch, dest)
    return out, _obscure_fields(fields, doc_type, (dx, dy, dx + cw, dy + ch), w), "Duplicated region indicates copy-move manipulation."


def tamper_glare_blur(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    out = apply_noise(img)
    draw = ImageDraw.Draw(out)
    # synthetic glare ellipse
    x0 = random.randint(0, out.width // 2)
    y0 = random.randint(0, out.height // 2)
    draw.ellipse([x0, y0, x0 + 180, y0 + 100], fill=(255, 255, 255, 90))
    # PIL RGB can't use alpha in ellipse fill reliably; overlay via blend
    overlay = Image.new("RGB", out.size, (255, 255, 255))
    mask = Image.new("L", out.size, 0)
    md = ImageDraw.Draw(mask)
    md.ellipse([x0, y0, x0 + 180, y0 + 100], fill=160)
    out = Image.composite(overlay, out, mask)
    return out, _obscure_fields(fields, doc_type, (x0, y0, x0 + 180, y0 + 100), out.width), "Localized glare/blur obscuring text may hide edits."


TAMPERS = {
    "font_swap": tamper_font_swap,
    "field_paste": tamper_field_paste,
    "jpeg_recompress": tamper_jpeg_recompress,
    "copy_move": tamper_copy_move,
    "glare_blur": tamper_glare_blur,
}


def make_sample(
    doc_types: list[str],
    image_size: tuple[int, int],
    tamper_rate: float,
    tamper_types: list[str],
    force_tamper: bool | None = None,
    force_noise: bool = False,
    adversarial: bool = False,
    noise_aug_rate: float = 0.2,  # fix #12: accept config-driven rate
    force_doc_type: str | None = None,  # fix #4 balanced generation hook
    force_tamper_type: str | None = None,  # fix #4 balanced generation hook
) -> DocSample:
    h, w = image_size
    doc_type = force_doc_type if force_doc_type is not None else random.choice(doc_types)
    img, fields = GENERATORS[doc_type](h, w)

    do_tamper = force_tamper if force_tamper is not None else (random.random() < tamper_rate)
    tamper_type = "none"
    rationale = "No visual inconsistency detected; layout and fonts appear consistent."
    confidence = 0.9

    if do_tamper:
        if force_tamper_type is not None and force_tamper_type in TAMPERS:
            tamper_type = force_tamper_type
        else:
            tamper_type = random.choice(tamper_types)
        img, fields, rationale = TAMPERS[tamper_type](img, fields, doc_type)
        confidence = random.uniform(0.7, 0.95)
        if adversarial:
            # stack a second operator for harder examples
            second = random.choice([t for t in tamper_types if t != tamper_type] or tamper_types)
            img, fields, extra = TAMPERS[second](img, fields, doc_type)
            rationale = rationale + " " + extra
            tamper_type = f"{tamper_type}+{second}"

    # fix #11 + #12: apply noise independently to both clean AND tampered samples
    # so the model cannot use noise as a tamper proxy
    apply_aug = force_noise or random.random() < noise_aug_rate
    if apply_aug:
        img = apply_noise(img)
        if not do_tamper:
            rationale = "Capture noise present but no clear tamper evidence."

    split_tag = "adversarial" if adversarial else ("noisy" if force_noise else "clean")
    # validate schema keys exist
    assert set(fields.keys()) == set(FIELD_SCHEMA[doc_type])

    return DocSample(
        image=img,
        doc_type=doc_type,
        fields=fields,
        is_tampered=do_tamper,
        tamper_type=tamper_type if do_tamper else "none",
        rationale=rationale,
        confidence=confidence,
        split_tag=split_tag,
    )
