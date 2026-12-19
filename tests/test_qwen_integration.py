"""Opt-in real Qwen/PEFT CPU integration; random tiny weights, no downloads."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv('DOCFORGE_MODEL_TESTS') != '1',
                                reason='Set DOCFORGE_MODEL_TESTS=1 in the declared model environment')


def test_qwen_vision_lora_forward_backward_and_reload(tmp_path):
    import torch
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    from peft import PeftModel
    from docforge.models.qwen_vl import attach_lora

    torch.manual_seed(42)
    config = Qwen2VLConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        rope_scaling={'type': 'mrope', 'mrope_section': [2, 1, 1]},
        image_token_id=124, video_token_id=126, vision_start_token_id=123, vision_end_token_id=125,
        vision_config={'depth': 1, 'embed_dim': 32, 'hidden_size': 32,
                       'num_heads': 4, 'mlp_ratio': 2, 'patch_size': 14,
                       'spatial_merge_size': 2, 'temporal_patch_size': 2},
    )
    base = Qwen2VLForConditionalGeneration(config)
    model = attach_lora(base, {'lora_r': 2, 'lora_alpha': 4, 'lora_dropout': 0.0,
                               'target_modules': ['q_proj', 'v_proj']})
    batch = {'input_ids': torch.tensor([[1, 123, 124, 125, 10, 11, 2]]),
             'attention_mask': torch.ones((1, 7), dtype=torch.long),
             'pixel_values': torch.randn(4, 3 * 2 * 14 * 14),
             'image_grid_thw': torch.tensor([[1, 2, 2]]),
             'labels': torch.tensor([[-100, -100, -100, -100, 10, 11, 2]])}
    from docforge.train.objectives import forward_loss
    balanced_batch = dict(batch, classification_mask=torch.tensor([[False, False, False, False, False, True, False]]))
    loss, components = forward_loss(model, balanced_batch, 1.0)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in components.values())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for name, p in model.named_parameters() if 'lora_' in name)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(**batch).logits
    model.save_pretrained(tmp_path / 'adapter')
    # Recreate the identical frozen base weights before loading the adapter.
    torch.manual_seed(42)
    restored = PeftModel.from_pretrained(Qwen2VLForConditionalGeneration(config), tmp_path / 'adapter')
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(expected, restored(**batch).logits, atol=1e-6)
