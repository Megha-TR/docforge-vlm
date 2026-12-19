#!/usr/bin/env python3
"""Run a document image through a trained extraction or joint adapter."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docforge.eval.harness import generate_one
from docforge.extraction.experiment import require_cuda
from docforge.models import load_processor, load_lora_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--task',choices=['extraction','joint','joint-extraction'],required=True)
    parser.add_argument('--output', help='Save actual prediction and raw response as JSON')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--base-model',default='Qwen/Qwen2-VL-2B-Instruct')
    args = parser.parse_args()
    if not Path(args.image).is_file():
        parser.error('Image does not exist')
    if args.output and Path(args.output).exists():
        parser.error('Prediction output already exists; choose a fresh path')
    require_cuda()
    if args.task == 'joint':
        from docforge.joint import SYSTEM_PROMPT, USER_PROMPT
    elif args.task == 'joint-extraction':
        from docforge.joint import EXTRACTION_SYSTEM_PROMPT as SYSTEM_PROMPT, EXTRACTION_PROMPT as USER_PROMPT
    else:
        from docforge.extraction import SYSTEM_PROMPT, USER_PROMPT
    processor = load_processor(args.checkpoint)
    model = load_lora_model(args.base_model,args.checkpoint)
    raw = generate_one(model,processor,args.image,args.max_new_tokens,
                       row={'system_prompt':SYSTEM_PROMPT,'user_prompt':USER_PROMPT})
    try:
        result = json.loads(raw)
    except ValueError:
        print(raw,file=sys.stderr)
        raise SystemExit('Model did not generate valid JSON; raw output shown above')
    print(json.dumps(result,indent=2))
    if args.output:
        from docforge.extraction.experiment import save_json
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, {'image':args.image, 'checkpoint':args.checkpoint,
                               'task':args.task, 'raw':raw, 'prediction':result})


if __name__ == '__main__':
    main()
