#!/usr/bin/env python3
"""Run the corrected original joint task and matched extraction ablation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docforge.joint.experiment import prepare, train, evaluate, validate, report, preflight
from docforge.utils.io import load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','check','preflight','overfit','baseline','train-joint','train-extraction',
                                          'eval-joint','eval-extraction','report'])
    parser.add_argument('--config',default='configs/joint_pilot.yaml')
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.stage == 'prepare':
        print(json.dumps(prepare(cfg)['counts'],indent=2))
    elif args.stage == 'check':
        print('Verified:',validate(cfg))
    elif args.stage == 'preflight':
        preflight(cfg)
    elif args.stage == 'overfit':
        train(cfg,'overfit')
    elif args.stage.startswith('train-'):
        train(cfg,args.stage.split('-')[1])
    elif args.stage.startswith('eval-') or args.stage == 'baseline':
        evaluate(cfg,'zero_shot' if args.stage == 'baseline' else args.stage.split('-')[1])
    else:
        validate(cfg)
        report(cfg)


if __name__ == '__main__':
    main()
