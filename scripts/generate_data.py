#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from docforge.data import build_dataset
from docforge.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DocForge synthetic dataset")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    counts = build_dataset(cfg)
    print("Wrote splits:")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"Output dir: {Path(cfg['output_dir']).resolve()}")


if __name__ == "__main__":
    main()
