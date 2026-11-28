from __future__ import annotations

import itertools
import random
from pathlib import Path

from docforge.data.synthesize import make_sample
from docforge.utils.io import ensure_dir, set_seed, write_jsonl
from docforge.utils.prompts import format_target


def build_dataset(cfg: dict) -> dict[str, int]:
    set_seed(int(cfg["seed"]))
    out_dir = ensure_dir(cfg["output_dir"])
    img_dir = ensure_dir(out_dir / "images")

    image_size = tuple(cfg["image_size"])
    doc_types = cfg["doc_types"]
    tamper_types = cfg["tamper_types"]
    tamper_rate = float(cfg["tamper_rate"])

    noise_aug_rate = float(cfg.get("noise_aug_rate", 0.2))  # fix #12

    counts: dict[str, int] = {}

    def generate_split(
        name: str,
        n: int,
        *,
        force_noise: bool = False,
        adversarial: bool = False,
        balanced: bool = False,
    ) -> list[dict]:
        rows = []
        if not 0 <= tamper_rate <= 1:
            raise ValueError("tamper_rate must be between 0 and 1")
        labels = [True] * round(n * tamper_rate) + [False] * (n - round(n * tamper_rate))
        random.shuffle(labels)
        # Balance labels independently of the number of manipulation operators.
        positive_combos = itertools.cycle(itertools.product(doc_types, tamper_types))
        negative_docs = itertools.cycle(doc_types)

        for i in range(n):
            force_tamper = labels[i]
            if balanced:
                if force_tamper:
                    fd, ft = next(positive_combos)
                else:
                    fd, ft = next(negative_docs), None
            else:
                ft = None
                fd = None
            sample = make_sample(
                doc_types=doc_types,
                image_size=image_size,
                tamper_rate=tamper_rate,
                tamper_types=tamper_types,
                force_tamper=force_tamper,
                force_noise=force_noise,
                adversarial=adversarial,
                noise_aug_rate=noise_aug_rate,
                force_doc_type=fd,
                force_tamper_type=ft,
            )
            rel = f"images/{name}_{i:05d}.jpg"
            path = out_dir / rel
            sample.image.save(path, quality=92)
            row = {
                "id": f"{name}_{i:05d}",
                "image": str(Path(cfg["output_dir"]) / rel),
                "doc_type": sample.doc_type,
                "fields": sample.fields,
                "is_tampered": sample.is_tampered,
                "tamper_type": sample.tamper_type,
                "confidence": sample.confidence,
                "rationale": sample.rationale,
                "split": name,
                "target": format_target(
                    {
                        "doc_type": sample.doc_type,
                        "fields": sample.fields,
                        "is_tampered": sample.is_tampered,
                        "tamper_type": sample.tamper_type,
                        "confidence": sample.confidence,
                        "rationale": sample.rationale,
                    }
                ),
            }
            rows.append(row)
        if balanced:
            random.shuffle(rows)
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        counts[name] = len(rows)
        return rows

    generate_split("train", int(cfg["num_train"]), balanced=True)  # fix #4: balanced train
    generate_split("val", int(cfg["num_val"]))
    generate_split("test_clean", int(cfg["num_test"]))
    generate_split("test_noisy", int(cfg["num_test"]), force_noise=True)
    generate_split("test_adversarial", int(cfg["num_test"]), adversarial=True)

    # mock predictions for CPU smoke eval (copies gold with small label flips)
    _write_mock_predictions(out_dir)
    return counts


def _write_mock_predictions(out_dir: Path) -> None:
    import json
    import random

    from docforge.utils.io import read_jsonl

    golds = read_jsonl(out_dir / "test_clean.jsonl")
    preds = []
    for g in golds:
        pred = json.loads(g["target"])
        # inject a few mistakes so metrics aren't trivially 1.0
        if random.random() < 0.15:
            pred["is_tampered"] = not pred["is_tampered"]
        if random.random() < 0.1 and pred["fields"]:
            k = random.choice(list(pred["fields"].keys()))
            pred["fields"][k] = "WRONG"
        preds.append({"id": g["id"], "prediction": pred})
    write_jsonl(out_dir / "mock_predictions.jsonl", preds)
