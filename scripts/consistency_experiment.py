#!/usr/bin/env python3
"""Prepare or evaluate the small zero-shot obvious-issue feasibility dataset."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docforge.consistency.experiment import prepare, prepare_validation, evaluate, rescore

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','prepare-validation','evaluate','rescore'))
    parser.add_argument('--run-dir', default='outputs/consistency-v1')
    args = parser.parse_args()
    {'prepare':prepare,'prepare-validation':prepare_validation,'evaluate':evaluate,'rescore':rescore}[args.stage](args.run_dir)
