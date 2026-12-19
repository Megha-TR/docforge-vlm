"""Shared image prompt and answer-only collation without cutting image tokens."""
from __future__ import annotations

from docforge.utils.prompts import SYSTEM_PROMPT, USER_PROMPT


def user_messages(row: dict | None = None) -> list[dict]:
    row = row or {}
    return [
        {"role": "system", "content": row.get("system_prompt", SYSTEM_PROMPT)},
        {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": row.get("user_prompt", USER_PROMPT)},
        ]},
    ]


def collate_answers(batch: list[dict], processor, max_length: int, *, balance_tasks=False):
    import torch
    from PIL import Image

    if not batch:
        raise ValueError("Cannot collate an empty batch")
    images, prompts, conversations = [], [], []
    for row in batch:
        with Image.open(row["image"]) as image:
            images.append(image.convert("RGB"))
        messages = user_messages(row)
        prompts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        messages = messages + [{"role": "assistant", "content": row["target"]}]
        conversations.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    # The same processor controls aspect-preserving resolution at train and eval.
    kwargs = dict(images=images, padding=True, truncation=False, return_tensors="pt")
    prompt_inputs = processor(text=prompts, **kwargs)
    full = processor(text=conversations, **kwargs)
    labels = torch.full_like(full["input_ids"], -100)
    classification_mask = torch.zeros_like(labels, dtype=torch.bool) if balance_tasks else None
    for i, row in enumerate(batch):
        prompt_ids = prompt_inputs["input_ids"][i][prompt_inputs["attention_mask"][i].bool()]
        active = full["attention_mask"][i].bool()
        ids = full["input_ids"][i][active]
        if len(ids) > max_length:
            raise ValueError(f"Sample {row.get('id', i)} needs {len(ids)} tokens; max_seq_length={max_length}. "
                             "Increase max_seq_length or reduce processor max_pixels; image tokens must not be truncated.")
        n = len(prompt_ids)
        if n >= len(ids) or not torch.equal(ids[:n], prompt_ids):
            raise ValueError("Assistant tokens are missing or chat template prefix does not match")
        positions = active.nonzero(as_tuple=True)[0]
        labels[i, positions[n:]] = ids[n:]
        if balance_tasks:
            from docforge.train.objectives import classification_token_mask
            selected = classification_token_mask(row['target'], ids[n:].tolist(), processor.tokenizer)
            classification_mask[i, positions[n:]] = torch.tensor(selected, dtype=torch.bool)
    full["labels"] = labels
    if balance_tasks:
        full['classification_mask'] = classification_mask
    return full
