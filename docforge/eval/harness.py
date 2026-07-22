from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docforge.utils.io import ensure_dir, read_jsonl, write_jsonl
from docforge.utils.metrics import evaluate_predictions, extract_json
from docforge.utils.prompts import SYSTEM_PROMPT, USER_PROMPT


def generate_one(model, processor, image_path: str, max_new_tokens: int = 512) -> str:
    import torch
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def run_model_eval(cfg: dict) -> dict[str, Any]:
    """Zero-shot or LoRA checkpoint evaluation across configured splits."""
    import torch
    from tqdm import tqdm

    from docforge.models import load_base_model, load_lora_model, load_processor

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Model eval needs CUDA. For CPU smoke tests, run:\n"
            "  python scripts/eval.py --predictions data/processed/mock_predictions.jsonl"
        )

    processor = load_processor(cfg["model_name_or_path"])
    ckpt = cfg.get("checkpoint")
    if ckpt:
        model = load_lora_model(cfg["model_name_or_path"], ckpt, bf16=True)
    else:
        model = load_base_model(cfg["model_name_or_path"], bf16=True, gradient_checkpointing=False)
        model.eval()

    out_dir = ensure_dir(cfg["output_dir"])
    all_metrics: dict[str, Any] = {}

    for split in cfg["splits"]:
        golds = read_jsonl(Path(cfg["data_dir"]) / f"{split}.jsonl")
        preds_raw = []
        parsed_preds = []
        for g in tqdm(golds, desc=f"eval:{split}"):
            text = generate_one(model, processor, g["image"], int(cfg.get("max_new_tokens", 512)))
            preds_raw.append({"id": g["id"], "raw": text, "prediction": extract_json(text)})
            parsed_preds.append(extract_json(text) or {})
        metrics = evaluate_predictions(golds, parsed_preds)
        all_metrics[split] = metrics
        write_jsonl(out_dir / f"preds_{split}.jsonl", preds_raw)

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    return all_metrics


def run_offline_eval(predictions_path: str, data_dir: str, split: str = "test_clean") -> dict[str, Any]:
    """Score saved predictions without loading a model (CPU-friendly)."""
    golds = read_jsonl(Path(data_dir) / f"{split}.jsonl")
    pred_rows = read_jsonl(predictions_path)
    by_id = {p["id"]: p.get("prediction", p) for p in pred_rows}
    preds = [by_id.get(g["id"], {}) for g in golds]
    return evaluate_predictions(golds, preds)
