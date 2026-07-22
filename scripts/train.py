#!/usr/bin/env python3
from __future__ import annotations

import argparse

from docforge.train import train_lora
from docforge.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT train DocForge VLM")
    parser.add_argument("--config", default="configs/train_lora.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    out = train_lora(cfg)
    print(f"Saved adapter to {out}")


if __name__ == "__main__":
    main()
