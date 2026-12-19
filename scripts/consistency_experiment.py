#!/usr/bin/env python3
"""Prepare or evaluate the small zero-shot obvious-issue feasibility dataset."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docforge.consistency.experiment import prepare, evaluate

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','evaluate'))
    parser.add_argument('--run-dir', default='outputs/consistency-v1')
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else evaluate)(args.run_dir)
