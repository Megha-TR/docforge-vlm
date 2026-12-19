from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docforge.utils.io import read_jsonl
from docforge.utils.prompts import SYSTEM_PROMPT, USER_PROMPT


class DocForgeSFTDataset:
    def __init__(self, jsonl_path: str, max_samples: int | None = None):
        self.rows = read_jsonl(jsonl_path)
        if max_samples is not None:
            self.rows = self.rows[: int(max_samples)]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_sft(batch: list[dict], processor, max_length: int = 2048, *, balance_tasks=False):
    from docforge.multimodal import collate_answers

    return collate_answers(batch, processor, max_length, balance_tasks=balance_tasks)


@dataclass
class TrainState:
    step: int = 0
    best_val_loss: float = float("inf")


def train_lora(cfg: dict) -> Path:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from docforge.models import attach_lora, load_base_model, load_processor
    from docforge.models.qwen_vl import compute_dtype
    from docforge.utils.io import ensure_dir, set_seed
    from docforge.train.objectives import forward_loss

    classification_weight = float(cfg.get('classification_loss_weight', 0.0))
    if not math.isfinite(classification_weight) or classification_weight < 0:
        raise ValueError('classification_loss_weight must be finite and nonnegative')

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Use notebooks/DocForge_Colab_Train.ipynb "
            "or run scripts/train.py on a GPU machine / Colab T4."
        )

    set_seed(int(cfg["seed"]))
    out_dir = ensure_dir(cfg["output_dir"])
    print(f"[train] output_dir={out_dir.resolve()}")
    print(f"[train] loading processor/model: {cfg['model_name_or_path']}")

    processor = load_processor(cfg["model_name_or_path"])
    # Resolution budgets preserve document aspect ratio and are saved with the adapter.
    processor.image_processor.min_pixels = int(cfg.get("min_pixels", 256 * 28 * 28))
    processor.image_processor.max_pixels = int(cfg.get("max_pixels", 512 * 28 * 28))
    model = load_base_model(
        cfg["model_name_or_path"],
        bf16=bool(cfg.get("bf16", True)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
    )
    print("[train] attaching LoRA ...")
    model = attach_lora(model, cfg)
    model.train()

    train_ds = DocForgeSFTDataset(
        cfg["data_path"],
        max_samples=cfg.get("max_train_samples"),
    )
    print(f"[train] samples={len(train_ds)}  epochs={cfg['num_epochs']}")
    if len(train_ds) == 0:
        raise RuntimeError(f"No training samples in {cfg['data_path']} — run generate_data.py first")

    max_len = int(cfg.get("max_seq_length", 1024))
    loader = DataLoader(
        train_ds,
        batch_size=int(cfg["per_device_train_batch_size"]),
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, processor, max_len, balance_tasks=classification_weight > 0),
    )

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    grad_accum = int(cfg["gradient_accumulation_steps"])
    epochs = int(cfg["num_epochs"])

    if grad_accum < 1 or epochs < 1:
        raise ValueError("gradient_accumulation_steps and num_epochs must be positive")
    total_steps = math.ceil(len(loader) / grad_accum) * epochs
    warmup_steps = min(total_steps, math.ceil(total_steps * float(cfg.get("warmup_ratio", 0.05))))
    def lr_factor(index):
        if index < warmup_steps:
            return (index + 1) / max(warmup_steps, 1)
        progress = (index - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_factor)
    dtype = compute_dtype(torch, bool(cfg.get("bf16", True)))
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    else:  # Compatibility with the declared PyTorch 2.2 minimum.
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)

    global_step = 0
    history = []
    def record(entry):
        history.append(entry)
        with (out_dir / 'training_history.jsonl').open('a') as handle:
            handle.write(json.dumps(entry, allow_nan=False) + '\n')
    best_val_loss = float("inf")  # fix #7
    optim.zero_grad(set_to_none=True)

    input_device = next(model.parameters()).device
    print(f"[train] input_device={input_device}")

    for epoch in range(epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch+1}/{epochs}")
        for step, batch in enumerate(pbar):
            batch = {
                k: v.to(input_device) if hasattr(v, "to") else v for k, v in batch.items()
            }
            # A final partial window must be stepped and normalized by its real size.
            window_size = min(grad_accum, len(loader) - (step // grad_accum) * grad_accum)
            with torch.autocast(device_type="cuda", dtype=dtype):
                batch_loss, components = forward_loss(model, batch, classification_weight)
                loss = batch_loss / window_size
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch + 1}, batch {step}")
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or step + 1 == len(loader):
                # fix #15: gradient clipping to prevent loss spikes
                scaler.unscale_(optim)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )
                previous_scale = scaler.get_scale()
                step_lr = optim.param_groups[0]['lr']
                scaler.step(optim)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    global_step += 1
                    scheduler.step()
                    record({'step': global_step, 'epoch': epoch + 1,
                                    'last_batch_loss': float(batch_loss.detach().cpu()),
                                    'gradient_norm_before_clip': float(grad_norm),
                            'learning_rate': step_lr,
                            **{name: float(value.detach().cpu()) for name, value in components.items()}})
                optim.zero_grad(set_to_none=True)
                if scaler.get_scale() >= previous_scale and global_step and global_step % int(cfg["save_steps"]) == 0:
                    ckpt = out_dir / f"checkpoint-{global_step}"
                    model.save_pretrained(ckpt)
                    processor.save_pretrained(ckpt)
                    print(f"[train] saved {ckpt}")
            pbar.set_postfix(loss=float(batch_loss.detach().cpu()), step=global_step)

        # fix #7: validation loop — save best checkpoint
        if "val_path" in cfg and Path(cfg["val_path"]).exists():
            val_ds = DocForgeSFTDataset(cfg["val_path"])
            val_loader = DataLoader(
                val_ds,
                batch_size=1,
                collate_fn=lambda b: collate_sft(b, processor, max_len, balance_tasks=classification_weight > 0),
            )
            model.eval()
            if len(val_ds) == 0:
                raise ValueError('Validation set is empty')
            val_losses = []
            with torch.no_grad():
                for vbatch in val_loader:
                    vbatch = {k: v.to(input_device) if hasattr(v, "to") else v for k, v in vbatch.items()}
                    with torch.autocast(device_type="cuda", dtype=dtype):
                        val_losses.append(forward_loss(model, vbatch, classification_weight)[0].item())
            val_loss = sum(val_losses) / max(len(val_losses), 1)
            if not math.isfinite(val_loss):
                raise RuntimeError('Nonfinite validation loss')
            record({'epoch': epoch + 1, 'validation_loss': val_loss})
            print(f"[train] epoch {epoch+1} val_loss={val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_ckpt = out_dir / "best"
                model.save_pretrained(best_ckpt)
                processor.save_pretrained(best_ckpt)
                print(f"[train] ✓ new best val_loss={val_loss:.4f} — saved to {best_ckpt}")
            model.train()

    print("[train] saving final adapter ...")
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    adapter_cfg = out_dir / "adapter_config.json"
    if not adapter_cfg.exists():
        raise RuntimeError(f"Training finished but adapter_config.json missing in {out_dir}")
    meta = {
        "model_name_or_path": cfg["model_name_or_path"],
        "lora_r": cfg["lora_r"],
        "epochs": epochs,
        "steps": global_step,
        "samples": len(train_ds),
        "config": cfg,
        "history": history,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "resolved_model_revision": getattr(getattr(model, 'config', None), '_commit_hash', None),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] DONE — adapter ready at {adapter_cfg}")
    return out_dir
