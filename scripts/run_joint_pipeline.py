#!/usr/bin/env python3
"""Run one fresh joint pilot, back up each stage, and stop if its learning gate fails."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docforge.joint.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/joint_pilot.yaml')
    parser.add_argument('--backup-dir', help='Existing mounted Drive path or another backup directory')
    parser.add_argument('--prepared', action='store_true', help='Use a freshly prepared, visually inspected dataset')
    args = parser.parse_args()
    run = run_pipeline(args.config, args.backup_dir, prepared=args.prepared)
    print(f'Complete: {run / "REPORT.md"}; actual demo: {run / "demo_prediction.json"}')


if __name__ == '__main__':
    main()
