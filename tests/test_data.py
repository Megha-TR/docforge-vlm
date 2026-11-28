import json
import random
from collections import Counter

from PIL import Image, ImageDraw

from docforge.data.dataset import build_dataset
from docforge.data.synthesize import (
    GENERATORS, TAMPERS, _field_layout, _draw_field, _obscure_fields,
)


def test_dataset_respects_configured_class_balance(tmp_path):
    cfg = {"seed": 42, "output_dir": str(tmp_path), "num_train": 60, "num_val": 4,
           "num_test": 4, "image_size": [768, 512], "doc_types": list(GENERATORS),
           "tamper_types": list(TAMPERS), "tamper_rate": 0.5, "noise_aug_rate": 0}
    build_dataset(cfg)
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert sum(r["is_tampered"] for r in rows) == 30
    assert set(r["doc_type"] for r in rows) == set(GENERATORS)
    assert all(r["fields"] == json.loads(r["target"])["fields"] for r in rows)
    assert Counter(r["tamper_type"] for r in rows)["none"] == 30


def test_covered_fields_are_not_supervised_as_visible():
    result = _obscure_fields({"full_name": "Example Person", "dob": "01/01/2000"}, "id_card", (230, 120, 450, 145), 512)
    assert result == {"full_name": None, "dob": "01/01/2000"}


def test_fields_and_tampers_render_for_every_document_type(tmp_path):
    random.seed(42)
    for doc_type, generator in GENERATORS.items():
        image, fields = generator(768, 512)
        for name, tamper in TAMPERS.items():
            output, targets, _ = tamper(image, fields, doc_type)
            assert output.size == image.size
            assert set(targets) == set(fields)
            output.save(tmp_path / f"{doc_type}_{name}.png")


def test_long_fields_stay_within_right_margin(monkeypatch):
    original = ImageDraw.ImageDraw.text
    bounds = []
    def record(draw, xy, text, **kwargs):
        bounds.append(draw.textbbox(xy, text, font=kwargs["font"]))
        return original(draw, xy, text, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    image = Image.new("RGB", (512, 768))
    _draw_field(image, "id_card", "address", "99 Visakhapatnam Road")
    _draw_field(image, "bank_statement", "statement_period", "01/01/1985 - 28/12/2005", size=20)
    assert all(box[2] <= 492 for box in bounds)
