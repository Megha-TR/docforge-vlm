"""Exercise the real training loop with a tiny CPU model instead of Qwen weights."""
import contextlib
import json
from types import SimpleNamespace

import torch

from docforge.train import sft
import docforge.models
from docforge.models import qwen_vl


def test_partial_accumulation_steps_and_checkpoints(tmp_path, monkeypatch):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.saved = []

        def forward(self, x):
            return SimpleNamespace(loss=(self.weight * x - 1).square().mean())

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
            (path / "adapter_config.json").write_text("{}")
            self.saved.append(path.name)

    model = TinyModel()
    processor = SimpleNamespace(image_processor=SimpleNamespace(), save_pretrained=lambda path: None)
    monkeypatch.setattr(docforge.models, "load_processor", lambda *a: processor)
    monkeypatch.setattr(docforge.models, "load_base_model", lambda *a, **k: model)
    monkeypatch.setattr(docforge.models, "attach_lora", lambda m, cfg: m)
    monkeypatch.setattr(qwen_vl, "compute_dtype", lambda *a: torch.float32)
    # Pass the entry guard, then keep every actual tensor and update on CPU.
    checks = iter([True])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: next(checks, False))
    monkeypatch.setattr(torch, "autocast", lambda **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(sft, "collate_sft", lambda batch, processor, max_len, **kwargs: {"x": torch.ones(len(batch))})
    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps({"id": i}) for i in range(3)))
    updates = []
    original_step = torch.optim.AdamW.step
    def record_step(optimizer, *args, **kwargs):
        updates.append(optimizer.param_groups[0]["lr"])
        return original_step(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", record_step)
    output = sft.train_lora({
        "seed": 42, "output_dir": str(tmp_path / "adapter"), "model_name_or_path": "tiny",
        "data_path": str(data), "num_epochs": 2, "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 2, "learning_rate": 0.01, "weight_decay": 0,
        "save_steps": 2, "lora_r": 2, "warmup_ratio": 0.5,
    })
    assert len(updates) == 4  # two updates per epoch, including both tail batches
    assert updates[0] == 0.005  # first update already uses warmup
    assert model.saved == ["checkpoint-2", "checkpoint-4", "adapter"]
    assert json.loads((output / "train_meta.json").read_text())["steps"] == 4
    assert model.weight.item() > 0
