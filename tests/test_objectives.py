import json

import pytest
import torch
import torch.nn.functional as F

from docforge.train.objectives import classification_token_mask, task_balanced_causal_loss


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text],
                'offset_mapping': [(i, i + 1) for i in range(len(text))]}


def test_only_top_level_classification_values_receive_task_mask():
    target = json.dumps({'fields': {'name': 'Zoë', 'tamper_type': 'font_swap',
                                   'note': 'is_tampered: true'},
                         'is_tampered': False, 'tamper_type': 'none'}, ensure_ascii=False)
    ids = [ord(c) for c in target] + [1000]
    mask = classification_token_mask(target, ids, CharacterTokenizer())
    assert ''.join(c for c, chosen in zip(target, mask) if chosen) == 'false"none"'
    assert not mask[-1]  # chat end token
    with pytest.raises(ValueError, match='do not match'):
        classification_token_mask(target, [0] + ids[1:], CharacterTokenizer())
    with pytest.raises(ValueError, match='requires boolean'):
        classification_token_mask('{"is_tampered":"false"}', [], CharacterTokenizer())


def test_real_fast_tokenizer_offsets_match_the_answer():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    target = json.dumps({'fields': {'name': 'Zoë'}, 'is_tampered': False, 'tamper_type': 'none'}, ensure_ascii=False)
    backend = Tokenizer(models.BPE(unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.train_from_iterator([target], trainers.BpeTrainer(vocab_size=100, special_tokens=['[UNK]', '[END]']))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', eos_token='[END]')
    ids = tokenizer(target, add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
    mask = classification_token_mask(target, ids, tokenizer)
    assert any(mask) and not all(mask) and not mask[-1]


def test_equal_task_means_and_causal_shift_ignore_unsupervised_tokens():
    torch.manual_seed(5)
    logits = torch.randn(1, 6, 4, requires_grad=True)
    labels = torch.tensor([[-100, 0, 1, 2, 3, -100]])
    mask = torch.tensor([[False, False, False, True, False, True]])
    loss, components = task_balanced_causal_loss(logits, labels, mask)
    ce = F.cross_entropy(logits[0, :4], torch.tensor([0, 1, 2, 3]), reduction='none')
    assert torch.allclose(components['classification_loss'], ce[2])
    assert torch.allclose(components['extraction_structure_loss'], ce[[0, 1, 3]].mean())
    assert torch.allclose(loss, (ce[2] + ce[[0, 1, 3]].mean()) / 2)
    loss.backward()
    assert logits.grad[0, 2].abs().sum() > 0
    assert logits.grad[0, 4:].abs().sum() == 0


@pytest.mark.parametrize('weight', [0, -1, float('nan'), float('inf')])
def test_invalid_task_weights_fail(weight):
    with pytest.raises(ValueError, match='finite and positive'):
        task_balanced_causal_loss(torch.zeros(1, 3, 4), torch.tensor([[-100, 1, 2]]),
                                  torch.tensor([[False, False, True]]), weight)


def test_task_mask_must_include_supervised_classification():
    with pytest.raises(ValueError, match='Both extraction and classification'):
        task_balanced_causal_loss(torch.zeros(1, 3, 4), torch.tensor([[-100, 1, 2]]),
                                  torch.tensor([[True, False, False]]))


def test_balanced_collation_keeps_image_and_prompt_tokens_masked(tmp_path):
    from PIL import Image
    from docforge.multimodal import collate_answers
    target = '{"fields":{"a":"false"},"is_tampered":false,"tamper_type":"none"}'
    class Processor:
        tokenizer = CharacterTokenizer()
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]['content'] if messages[-1]['role'] == 'assistant' else ''
        def __call__(self, *, text, images, **kwargs):
            sequences = [[1001, 1002] + [ord(c) for c in s] + ([1000] if s else []) for s in text]
            ids = torch.tensor(sequences)
            return {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'pixel_values': torch.ones(1, 4)}
    path = tmp_path / 'image.png'
    Image.new('RGB', (30, 60)).save(path)
    batch = collate_answers([{'image': str(path), 'target': target}], Processor(), 200, balance_tasks=True)
    assert not batch['classification_mask'][0, :2].any()
    assert (batch['labels'][0, :2] == -100).all()
    assert batch['classification_mask'].sum() == 11
    assert batch['pixel_values'].shape == (1, 4)
