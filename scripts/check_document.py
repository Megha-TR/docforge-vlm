#!/usr/bin/env python3
"""Check supplied extracted fields and/or inspect obvious visual issues with Qwen."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docforge.consistency import check_fields, parse_visual, SYSTEM_PROMPT, USER_PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fields', help='JSON containing doc_type and extracted fields; no GPU needed')
    parser.add_argument('--image', help='Optional document image for experimental visual checking')
    parser.add_argument('--output')
    args = parser.parse_args()
    if not args.fields and not args.image:
        parser.error('Provide --fields and/or --image')
    if args.output and Path(args.output).exists():
        parser.error('Output exists; choose a fresh path')
    result = {'task': 'document_issue_checking', 'authenticity_assessed': False}
    if args.fields:
        result['field_checks'] = check_fields(json.loads(Path(args.fields).read_text()))
        result['field_source'] = args.fields
    if args.image:
        from docforge.extraction.experiment import require_cuda
        from docforge.models import load_processor, load_base_model
        from docforge.eval.harness import generate_one
        require_cuda()
        processor = load_processor('Qwen/Qwen2-VL-2B-Instruct')
        processor.image_processor.min_pixels = 200704
        processor.image_processor.max_pixels = 401408
        model = load_base_model('Qwen/Qwen2-VL-2B-Instruct', gradient_checkpointing=False)
        model.eval()
        raw = generate_one(model, processor, args.image, 160,
                           row={'system_prompt': SYSTEM_PROMPT, 'user_prompt': USER_PROMPT})
        result.update(image=args.image, visual=parse_visual(raw), raw=raw)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.output).open('x') as output:
            output.write(text + '\n')


if __name__ == '__main__':
    main()
