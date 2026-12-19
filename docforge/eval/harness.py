from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docforge.utils.io import ensure_dir, read_jsonl, write_jsonl
from docforge.utils.metrics import evaluate_predictions, extract_json
from docforge.multimodal import user_messages


def generate_one(model, processor, image_path: str, max_new_tokens: int = 512, row: dict | None = None) -> str:
    import torch
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    messages = user_messages(row)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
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

    ckpt = cfg.get("checkpoint")
    processor_source = ckpt if ckpt and (Path(ckpt) / "preprocessor_config.json").exists() else cfg["model_name_or_path"]
    processor = load_processor(processor_source)
    if ckpt:
        model = load_lora_model(cfg["model_name_or_path"], ckpt, bf16=True)
    else:
        model = load_base_model(cfg["model_name_or_path"], bf16=True, gradient_checkpointing=False)
        model.eval()

    out_dir = ensure_dir(cfg["output_dir"])
    all_metrics: dict[str, Any] = {}

    for split in cfg["splits"]:
        golds = read_jsonl(Path(cfg["data_dir"]) / f"{split}.jsonl")
        if cfg.get("max_eval_samples") is not None:
            golds = golds[:int(cfg["max_eval_samples"])]
        preds_raw = []
        parsed_preds = []
        for g in tqdm(golds, desc=f"eval:{split}"):
            text = generate_one(model, processor, g["image"], int(cfg.get("max_new_tokens", 512)))
            parsed = extract_json(text)
            preds_raw.append({"id": g["id"], "raw": text, "prediction": parsed})
            parsed_preds.append(parsed)
        metrics = evaluate_predictions(golds, parsed_preds)
        all_metrics[split] = metrics
        write_jsonl(out_dir / f"preds_{split}.jsonl", preds_raw)

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    return all_metrics


def run_offline_eval(predictions_path: str, data_dir: str, split: str = "test_clean") -> dict[str, Any]:
    """Score saved predictions without loading a model (CPU-friendly)."""
    golds = read_jsonl(Path(data_dir) / f"{split}.jsonl")
    pred_rows = read_jsonl(predictions_path)
    ids = [p["id"] for p in pred_rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate prediction IDs would overwrite results")
    gold_ids = {g["id"] for g in golds}
    unknown = set(ids) - gold_ids
    if unknown:
        raise ValueError(f"Predictions contain unknown IDs: {sorted(unknown)[:5]}")
    # Rescore original text when available rather than trusting an old parser.
    by_id = {p["id"]: p["raw"] if "raw" in p else p.get("prediction") for p in pred_rows}
    preds = [by_id.get(g["id"]) for g in golds]
    return evaluate_predictions(golds, preds)
