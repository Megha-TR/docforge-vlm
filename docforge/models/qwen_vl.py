from __future__ import annotations

from pathlib import Path
from typing import Any


def load_processor(model_name: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_name, trust_remote_code=True)


def load_base_model(model_name: str, *, bf16: bool = True, gradient_checkpointing: bool = True):
    import torch
    from transformers import Qwen2VLForConditionalGeneration

    dtype = torch.bfloat16 if bf16 and torch.cuda.is_available() else torch.float32
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model


def attach_lora(model, cfg: dict[str, Any]):
    """Attach LoRA. Avoids Colab's broken preinstalled torchao by not requiring it."""
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias="none",
        target_modules=list(cfg["target_modules"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def load_lora_model(base_name: str, adapter_path: str, *, bf16: bool = True):
    from peft import PeftModel

    adapter = Path(adapter_path)
    config_file = adapter / "adapter_config.json"
    if not adapter.is_dir() or not config_file.is_file():
        raise FileNotFoundError(
            f"LoRA checkpoint not found at '{adapter.resolve()}'.\n"
            "Training must finish successfully before eval.\n"
            "Re-run the train cell and confirm outputs/lora-qwen2vl-2b/adapter_config.json exists."
        )

    base = load_base_model(base_name, bf16=bf16, gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    return model
