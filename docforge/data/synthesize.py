from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from docforge.utils.prompts import FIELD_SCHEMA


FIRST_NAMES = ["Aarav", "Diya", "Rohan", "Meera", "Kabir", "Ananya", "Vikram", "Isha", "Arjun", "Nisha"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Khan", "Nair", "Gupta", "Reddy", "Das", "Singh", "Joseph"]
CITIES = ["Bengaluru", "Mumbai", "Hyderabad", "Chennai", "Pune", "Delhi", "Kochi", "Jaipur"]
VENDORS = ["Nova Supplies", "Orbit Retail", "Pixel Labs", "Cedar Foods", "Helix Pharma", "Summit Tools"]
CURRENCIES = ["INR", "USD"]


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
        draw.text((230, y), f"{label}: {fields[key]}", fill=(10, 10, 10), font=body)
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
        "date": f"{random.randint(1, 28):02d}/0{random.randint(1, 9)}/2025",
        "total_amount": _rand_money(),
        "currency": random.choice(CURRENCIES),
        "buyer": _rand_name(),
    }
    draw.text((40, 40), "TAX INVOICE", fill=(0, 0, 0), font=title)
    draw.line([40, 90, w - 40, 90], fill=(0, 0, 0), width=2)
    y = 120
    for k, v in fields.items():
        draw.text((40, y), f"{k.replace('_', ' ').title()}: {v}", fill=(20, 20, 20), font=body)
        y += 42
    draw.rectangle([40, h - 120, w - 40, h - 40], outline=(180, 180, 180), width=1)
    draw.text((50, h - 95), "Authorized signature", fill=(120, 120, 120), font=body)
    return img, fields


def generate_bank_statement(h: int, w: int) -> tuple[Image.Image, dict]:
    img = _blank(h, w, (250, 252, 255))
    draw = ImageDraw.Draw(img)
    title = _font(28, bold=True)
    body = _font(20)
    opening = random.randint(10000, 80000)
    closing = opening + random.randint(-5000, 15000)
    fields = {
        "account_holder": _rand_name(),
        "account_number": f"{random.randint(10**11, 10**12 - 1)}",
        "statement_period": "01/01/2025 - 31/01/2025",
        "opening_balance": f"{opening:,}.00",
        "closing_balance": f"{closing:,}.00",
    }
    draw.text((40, 36), "BANK STATEMENT", fill=(0, 50, 100), font=title)
    y = 100
    for k, v in fields.items():
        draw.text((40, y), f"{k.replace('_', ' ').title()}: {v}", fill=(0, 0, 0), font=body)
        y += 40
    # fake transactions table
    draw.rectangle([40, y + 10, w - 40, h - 40], outline=(160, 160, 160), width=1)
    draw.text((50, y + 20), "Date       Description            Amount", fill=(60, 60, 60), font=body)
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


def tamper_font_swap(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    """Overwrite one field value with a different font/color (visual inconsistency)."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    key = random.choice(list(fields.keys()))
    old = fields[key]
    new_fields = dict(fields)
    if isinstance(old, str) and any(c.isdigit() for c in old):
        new_fields[key] = str(random.randint(1000, 9999))
    else:
        new_fields[key] = _rand_name() if "name" in key or key in {"vendor", "buyer", "account_holder"} else f"ALTERED-{old}"
    # stamp altered text in mismatched style
    draw.rectangle([30, img.height - 70, img.width - 30, img.height - 25], fill=(255, 250, 200))
    draw.text(
        (40, img.height - 60),
        f"{key}: {new_fields[key]}",
        fill=(180, 0, 0),
        font=_font(26, bold=True),
    )
    rationale = f"Inconsistent overlay text for field '{key}' suggests font_swap tampering."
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
    new_fields = dict(fields)
    key = random.choice(list(fields.keys()))
    new_fields[key] = f"PASTED-{fields[key]}"
    return out, new_fields, "Rectangular pasted region inconsistent with surrounding texture."


def tamper_jpeg_recompress(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=random.randint(8, 18))
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    return out, dict(fields), "Heavy JPEG recompression artifacts typical of re-saved forgeries."


def tamper_copy_move(img: Image.Image, fields: dict, doc_type: str) -> tuple[Image.Image, dict, str]:
    out = img.copy()
    w, h = out.size
    cw, ch = min(120, w // 3), min(60, h // 5)
    src = (40, 120, 40 + cw, 120 + ch)
    patch = out.crop(src)
    dest = (w - cw - 50, h - ch - 80)
    out.paste(patch, dest)
    return out, dict(fields), "Duplicated region indicates copy-move manipulation."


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
    return out, dict(fields), "Localized glare/blur obscuring text may hide edits."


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
) -> DocSample:
    h, w = image_size
    doc_type = random.choice(doc_types)
    img, fields = GENERATORS[doc_type](h, w)

    do_tamper = force_tamper if force_tamper is not None else (random.random() < tamper_rate)
    tamper_type = "none"
    rationale = "No visual inconsistency detected; layout and fonts appear consistent."
    confidence = 0.9

    if do_tamper:
        tamper_type = random.choice(tamper_types)
        img, fields, rationale = TAMPERS[tamper_type](img, fields, doc_type)
        confidence = random.uniform(0.7, 0.95)
        if adversarial:
            # stack a second operator for harder examples
            second = random.choice([t for t in tamper_types if t != tamper_type] or tamper_types)
            img, fields, extra = TAMPERS[second](img, fields, doc_type)
            rationale = rationale + " " + extra
            tamper_type = f"{tamper_type}+{second}"

    if force_noise or (not do_tamper and random.random() < 0.2):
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
