#!/usr/bin/env python3
"""Quick visual sanity check: write a few sample images + labels to outputs/preview."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docforge.data.synthesize import make_sample
from docforge.utils.io import ensure_dir, load_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--n", type=int, default=6)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    set_seed(int(cfg["seed"]))
    out = ensure_dir("outputs/preview")

    for i in range(args.n):
        sample = make_sample(
            doc_types=cfg["doc_types"],
            image_size=tuple(cfg["image_size"]),
            tamper_rate=cfg["tamper_rate"],
            tamper_types=cfg["tamper_types"],
            force_tamper=(i % 2 == 0),
            force_noise=(i >= 4),
            adversarial=(i == 5),
        )
        path = out / f"sample_{i}.jpg"
        sample.image.save(path, quality=92)
        meta = {
            "doc_type": sample.doc_type,
            "fields": sample.fields,
            "is_tampered": sample.is_tampered,
            "tamper_type": sample.tamper_type,
            "rationale": sample.rationale,
        }
        (out / f"sample_{i}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(path, meta["doc_type"], "tampered=" + str(meta["is_tampered"]))


if __name__ == "__main__":
    main()
