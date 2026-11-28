#!/usr/bin/env python3
"""Inspect saved model output without a GPU or regenerated gold dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docforge.utils.metrics import extract_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    values = [extract_json(r["raw"]) if "raw" in r else r.get("prediction") for r in rows]
    objects = [v for v in values if isinstance(v, dict)]
    print(json.dumps({
        "file": str(args.predictions), "n": len(rows),
        "parsed_objects": len(objects), "json_parse_rate": len(objects) / max(len(rows), 1),
        "predicted_tampered": sum(p.get("is_tampered") is True for p in objects),
        "predicted_clean": sum(p.get("is_tampered") is False for p in objects),
        "invalid_tamper_labels": sum(type(p.get("is_tampered")) is not bool for p in objects),
    }, indent=2))


if __name__ == "__main__":
    main()
