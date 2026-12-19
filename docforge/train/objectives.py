"""Optional task-balanced supervision for the small joint classification target."""
import json
import math


def classification_token_mask(target, answer_ids, tokenizer):
    """Locate top-level JSON values, then require exact tokenizer alignment.

    Tokens overlapping the boolean/edit-type values form the classification task.
    Offsets avoid accidentally selecting matching text inside extracted fields.
    Chat end tokens remain in the extraction/structure task.
    """
    decoder = json.JSONDecoder()
    spans = {}
    cursor = 0
    def whitespace(position):
        while position < len(target) and target[position].isspace():
            position += 1
        return position
    cursor = whitespace(cursor)
    if target[cursor:cursor + 1] != '{':
        raise ValueError('Joint target must be a JSON object')
    cursor += 1
    while True:
        cursor = whitespace(cursor)
        if target[cursor:cursor + 1] == '}':
            break
        key, cursor = decoder.raw_decode(target, cursor)
        cursor = whitespace(cursor)
        if not isinstance(key, str) or target[cursor:cursor + 1] != ':':
            raise ValueError('Malformed JSON target key')
        cursor = whitespace(cursor + 1)
        start = cursor
        value, cursor = decoder.raw_decode(target, cursor)
        if key in spans:
            raise ValueError('Duplicate JSON target key')
        spans[key] = (start, cursor, value)
        cursor = whitespace(cursor)
        if target[cursor:cursor + 1] == '}':
            break
        if target[cursor:cursor + 1] != ',':
            raise ValueError('Malformed JSON target separator')
        cursor += 1
    if type(spans.get('is_tampered', (None, None, None))[2]) is not bool or not isinstance(
            spans.get('tamper_type', (None, None, None))[2], str):
        raise ValueError('Joint loss requires boolean is_tampered and string tamper_type')
    encoded = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = encoded['input_ids']
    if list(answer_ids[:len(token_ids)]) != token_ids:
        raise ValueError('Joint-loss token offsets do not match the actual assistant tokens')
    selected = [spans[key][:2] for key in ('is_tampered', 'tamper_type')]
    mask = [any(start < right and end > left for left, right in selected)
            for start, end in encoded['offset_mapping']]
    if not any(mask):
        raise ValueError('Classification target has no aligned tokens')
    return mask + [False] * (len(answer_ids) - len(mask))


def task_balanced_causal_loss(logits, labels, classification_mask, weight=1.0):
    """Average each task first, then combine; ignored image/prompt tokens stay out."""
    import torch
    import torch.nn.functional as F
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('Classification loss weight must be finite and positive')
    if labels.shape != classification_mask.shape or logits.shape[:2] != labels.shape:
        raise ValueError('Logits, labels and classification mask do not align')
    totals, extraction, classification = [], [], []
    for sample_logits, sample_labels, sample_mask in zip(logits, labels, classification_mask):
        shifted_labels = sample_labels[1:]
        active = shifted_labels != -100
        selected = sample_mask[1:].bool()[active]
        if not bool(selected.any()) or not bool((~selected).any()):
            raise ValueError('Both extraction and classification need supervised tokens')
        # Select supervised tokens before upcasting, avoiding a full float32
        # image/prompt-token vocabulary tensor in this additional objective.
        token_loss = F.cross_entropy(sample_logits[:-1][active].float(), shifted_labels[active], reduction='none')
        field_loss, class_loss = token_loss[~selected].mean(), token_loss[selected].mean()
        extraction.append(field_loss)
        classification.append(class_loss)
        totals.append((field_loss + weight * class_loss) / (1 + weight))
    return torch.stack(totals).mean(), {
        'extraction_structure_loss': torch.stack(extraction).mean(),
        'classification_loss': torch.stack(classification).mean(),
    }


def forward_loss(model, batch, classification_weight=0.0):
    if not math.isfinite(classification_weight) or classification_weight < 0:
        raise ValueError('Classification loss weight must be finite and nonnegative')
    if classification_weight == 0:
        return model(**batch).loss, {}
    inputs = dict(batch)
    labels = inputs.pop('labels')
    mask = inputs.pop('classification_mask')
    outputs = model(**inputs)
    return task_balanced_causal_loss(outputs.logits, labels, mask, classification_weight)
