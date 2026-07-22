#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from docforge.eval import run_model_eval, run_offline_eval
from docforge.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocForge predictions / model")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--predictions", default=None, help="JSONL for offline CPU eval")
    parser.add_argument("--split", default="test_clean")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    cfg = load_yaml(args.config)

    if args.predictions:
        metrics = run_offline_eval(args.predictions, cfg["data_dir"], split=args.split)
        print(json.dumps(metrics, indent=2))
        return

    if args.checkpoint:
        cfg["checkpoint"] = args.checkpoint
    metrics = run_model_eval(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
