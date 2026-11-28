from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from docforge.multimodal import collate_answers
from docforge.models.qwen_vl import resolve_target_modules, compute_dtype


class Processor:
    """Small processor double with image tokens and chat-template end tokens."""
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize):
        return "full" if messages[-1]["role"] == "assistant" else "prompt"

    def __call__(self, *, text, images, padding, truncation, return_tensors):
        assert not truncation
        assert images[0].size == (40, 80)  # no forced landscape stretching
        sequences = [[9, 99, 99, 8] + ([7, 6] if t == "full" else []) for t in text]
        return {"input_ids": torch.tensor(sequences), "attention_mask": torch.ones((len(text), len(sequences[0])), dtype=torch.long),
                "pixel_values": torch.tensor([[1.0]]), "image_grid_thw": torch.tensor([[1, 2, 4]])}


def row(tmp_path):
    image = tmp_path / "document.png"
    Image.new("RGB", (40, 80)).save(image)
    return {"id": "doc", "image": str(image), "target": "{}"}


def test_only_answer_tokens_are_supervised_and_vision_is_preserved(tmp_path):
    batch = collate_answers([row(tmp_path)], Processor(), 6)
    assert batch["input_ids"].tolist() == [[9, 99, 99, 8, 7, 6]]
    assert batch["labels"].tolist() == [[-100, -100, -100, -100, 7, 6]]
    assert batch["image_grid_thw"].tolist() == [[1, 2, 4]]


def test_short_budget_fails_instead_of_cutting_image_tokens(tmp_path):
    with pytest.raises(ValueError, match="image tokens must not be truncated"):
        collate_answers([row(tmp_path)], Processor(), 5)


def test_lora_globs_are_expanded_and_unmatched_targets_fail():
    model = SimpleNamespace(named_modules=lambda: iter([
        ("", None), ("model.layers.0.q_proj", None), ("visual.blocks.0.attn.proj", None),
        ("visual.blocks.1.attn.proj", None), ("visual.merger.mlp.0", None),
    ]))
    targets = resolve_target_modules(model, ["q_proj", "visual.blocks.*.attn.proj"])
    assert len(targets) == 3
    assert all("*" not in name for name in targets)
    with pytest.raises(ValueError, match="matched no"):
        resolve_target_modules(model, ["nonexistent"])


def test_t4_uses_fp16_instead_of_unsupported_bf16():
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False),
                           float32="fp32", float16="fp16", bfloat16="bf16")
    assert compute_dtype(fake, True) == "fp16"
