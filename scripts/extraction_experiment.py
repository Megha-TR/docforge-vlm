#!/usr/bin/env python3
"""Run the extraction-first experiment from the repository root."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docforge.extraction.experiment import prepare, train, evaluate, require_cuda, run_ocr, validate_run, write_report
from docforge.utils.io import load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'check', 'overfit', 'train', 'baseline', 'evaluate', 'ocr', 'report'])
    parser.add_argument('--config', default='configs/extraction.yaml')
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.stage in ('overfit', 'train', 'baseline', 'evaluate'):
        require_cuda()
    if args.stage == 'prepare':
        print(json.dumps(prepare(cfg)['counts'], indent=2))
    elif args.stage == 'check':
        print('Verified dataset and configuration:', validate_run(cfg))
    elif args.stage in ('overfit', 'train'):
        train(cfg, overfit=args.stage == 'overfit')
    elif args.stage in ('baseline', 'evaluate'):
        print(json.dumps(evaluate(cfg, 'zero_shot' if args.stage == 'baseline' else 'lora'), indent=2))
    elif args.stage == 'ocr':
        print(json.dumps(run_ocr(cfg), indent=2))
    else:
        validate_run(cfg)
        write_report(cfg)
        print(Path(cfg['run_dir']) / 'REPORT.md')


if __name__ == '__main__':
    main()
