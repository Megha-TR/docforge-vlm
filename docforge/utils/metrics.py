from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort JSON object extraction from model output."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _normalize(s: Any) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def field_exact_match(pred_fields: dict | None, gold_fields: dict) -> float:
    if not isinstance(pred_fields, dict) or not gold_fields:
        return 0.0
    keys = list(gold_fields.keys())
    hits = sum(1 for k in keys if _normalize(pred_fields.get(k)) == _normalize(gold_fields.get(k)))
    return hits / max(len(keys), 1)


def token_f1(pred: str, gold: str) -> float:
    pred_toks = _normalize(pred).split()
    gold_toks = _normalize(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def micro_field_f1(pred_fields: dict | None, gold_fields: dict) -> float:
    if not isinstance(pred_fields, dict) or not gold_fields:
        return 0.0
    scores = [token_f1(pred_fields.get(k, ""), gold_fields.get(k, "")) for k in gold_fields]
    return sum(scores) / max(len(scores), 1)


def binary_f1(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "support_pos": tp + fn}


def evaluate_predictions(golds: list[dict], preds: list[dict]) -> dict[str, Any]:
    """Score a list of gold samples vs prediction dicts (already parsed or raw text)."""
    assert len(golds) == len(preds)

    json_ok = 0
    exacts, f1s = [], []
    y_true, y_pred = [], []

    for gold, pred in zip(golds, preds):
        if isinstance(pred, str):
            parsed = extract_json(pred)
        else:
            parsed = pred
        if parsed is None:
            exacts.append(0.0)
            f1s.append(0.0)
            y_true.append(int(bool(gold["is_tampered"])))
            y_pred.append(0)
            continue
        json_ok += 1
        exacts.append(field_exact_match(parsed.get("fields"), gold["fields"]))
        f1s.append(micro_field_f1(parsed.get("fields"), gold["fields"]))
        y_true.append(int(bool(gold["is_tampered"])))
        y_pred.append(int(bool(parsed.get("is_tampered", False))))

    tamper = binary_f1(y_true, y_pred)
    return {
        "n": len(golds),
        "json_parse_rate": json_ok / max(len(golds), 1),
        "field_exact_match": sum(exacts) / max(len(exacts), 1),
        "field_token_f1": sum(f1s) / max(len(f1s), 1),
        "tamper_precision": tamper["precision"],
        "tamper_recall": tamper["recall"],
        "tamper_f1": tamper["f1"],
    }
