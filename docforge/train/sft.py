from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docforge.utils.io import read_jsonl
from docforge.utils.prompts import SYSTEM_PROMPT, USER_PROMPT


class DocForgeSFTDataset:
    """Map-style dataset; subclasses torch Dataset only when torch is installed."""

    def __init__(self, jsonl_path: str, processor, max_samples: int | None = None):
        self.rows = read_jsonl(jsonl_path)
        if max_samples is not None:
            self.rows = self.rows[: max_samples]
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image

        row = self.rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
            {"role": "assistant", "content": row["target"]},
        ]
        return {"messages": messages, "image": image, "row": row}


def collate_sft(batch, processor, max_length: int = 2048):
    """Collate Qwen2-VL chat messages into model tensors."""
    texts, images = [], []
    for item in batch:
        # Build chat text with image placeholder via processor helper when available.
        text = processor.apply_chat_template(
            item["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)
        images.append(item["image"])

    inputs = processor(
        text=texts,
        images=images,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = inputs["input_ids"].clone()
    # Mask padding tokens
    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs["labels"] = labels
    return inputs


@dataclass
class TrainState:
    step: int = 0
    best_val_loss: float = float("inf")


def train_lora(cfg: dict) -> Path:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from docforge.models import attach_lora, load_base_model, load_processor
    from docforge.utils.io import ensure_dir, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Use notebooks/DocForge_Colab_Train.ipynb "
            "or run scripts/train.py on a GPU machine / Colab T4."
        )

    set_seed(int(cfg["seed"]))
    out_dir = ensure_dir(cfg["output_dir"])
    processor = load_processor(cfg["model_name_or_path"])
    model = load_base_model(
        cfg["model_name_or_path"],
        bf16=bool(cfg.get("bf16", True)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
    )
    model = attach_lora(model, cfg)
    model.train()

    train_ds = DocForgeSFTDataset(
        cfg["data_path"],
        processor,
        max_samples=cfg.get("max_train_samples"),
    )
    loader = DataLoader(
        train_ds,
        batch_size=int(cfg["per_device_train_batch_size"]),
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, processor, int(cfg["max_seq_length"])),
    )

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    grad_accum = int(cfg["gradient_accumulation_steps"])
    epochs = int(cfg["num_epochs"])
    global_step = 0
    optim.zero_grad(set_to_none=True)

    # device_map="auto" models have no single .device — use first parameter device
    input_device = next(model.parameters()).device

    for epoch in range(epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch+1}/{epochs}")
        for step, batch in enumerate(pbar):
            batch = {
                k: v.to(input_device) if hasattr(v, "to") else v for k, v in batch.items()
            }
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0:
                optim.step()
                optim.zero_grad(set_to_none=True)
                global_step += 1
            pbar.set_postfix(loss=float(out.loss.detach().cpu()))

            if global_step and global_step % int(cfg["save_steps"]) == 0:
                ckpt = out_dir / f"checkpoint-{global_step}"
                model.save_pretrained(ckpt)
                processor.save_pretrained(ckpt)

    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    if not (out_dir / "adapter_config.json").exists():
        raise RuntimeError(f"Training finished but adapter_config.json missing in {out_dir}")
    meta = {
        "model_name_or_path": cfg["model_name_or_path"],
        "lora_r": cfg["lora_r"],
        "epochs": epochs,
        "steps": global_step,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
