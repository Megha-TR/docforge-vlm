from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any


FIELD_KEY_ALIASES = {
    "name": "full_name",
    "full name": "full_name",
    "dob": "dob",
    "date of birth": "dob",
    "id no": "id_number",
    "id number": "id_number",
    "address": "address",
    "nationality": "nationality",
    "vendor": "vendor",
    "invoice id": "invoice_id",
    "invoice_id": "invoice_id",
    "date": "date",
    "total amount": "total_amount",
    "total_amount": "total_amount",
    "currency": "currency",
    "buyer": "buyer",
    "account holder": "account_holder",
    "account_holder": "account_holder",
    "account number": "account_number",
    "account_number": "account_number",
    "statement period": "statement_period",
    "statement_period": "statement_period",
    "opening balance": "opening_balance",
    "opening_balance": "opening_balance",
    "closing balance": "closing_balance",
    "closing_balance": "closing_balance",
}


def extract_json(text: str) -> dict[str, Any] | None:
    """Accept JSON objects, optionally inside a Markdown code fence.

    Python literals and malformed JSON remain failures. Never execute output.
    """
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    # raw_decode handles braces inside quoted strings without a greedy regex.
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start >= 0:
        try:
            parsed, _ = decoder.raw_decode(text[start:])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
    return None


def _normalize(s: Any) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _canonicalize_field_key(key: Any) -> str:
    normalized = _normalize(key).replace("_", " ")
    return FIELD_KEY_ALIASES.get(normalized, normalized.replace(" ", "_"))


def _canonicalize_fields(pred_fields: dict | None) -> dict[str, Any]:
    if not isinstance(pred_fields, dict):
        return {}
    canonical: dict[str, Any] = {}
    for key, value in pred_fields.items():
        canonical[_canonicalize_field_key(key)] = value
    return canonical


def field_exact_match(pred_fields: dict | None, gold_fields: dict) -> float:
    if not gold_fields:
        return 0.0
    pred_fields = _canonicalize_fields(pred_fields)
    keys = list(gold_fields.keys())
    hits = sum(1 for k in keys if k in pred_fields and _normalize(pred_fields[k]) == _normalize(gold_fields.get(k)))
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
    if not gold_fields:
        return 0.0
    pred_fields = _canonicalize_fields(pred_fields)
    scores = [token_f1(pred_fields[k], gold_fields[k]) if k in pred_fields else 0.0 for k in gold_fields]
    return sum(scores) / max(len(scores), 1)


def binary_f1(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "support_pos": tp + fn}


def evaluate_predictions(golds: list[dict], preds: list[Any]) -> dict[str, Any]:
    """Score extraction on all rows and report tamper abstentions explicitly.

    Missing/malformed predictions on positive gold rows count as false negatives.
    Conditional metrics are supplementary and must not replace the primary F1.
    """
    if len(golds) != len(preds):
        raise ValueError("Gold and prediction counts must match")
    from docforge.utils.prompts import FIELD_SCHEMA

    json_fail_ids, schema_fail_ids, abstained_ids = [], [], []
    exacts, f1s = [], []
    valid_true, valid_pred = [], []
    tp = fp = fn = tn = schema_ok = 0
    for gold, pred in zip(golds, preds):
        parsed = extract_json(pred) if isinstance(pred, str) else pred
        row_id = gold.get("id", "?")
        if not isinstance(parsed, dict):
            parsed = None
            json_fail_ids.append(row_id)
        fields = parsed.get("fields") if parsed else None
        exacts.append(field_exact_match(fields, gold["fields"]))
        f1s.append(micro_field_f1(fields, gold["fields"]))
        label = parsed.get("is_tampered") if parsed else None
        # bool("false") is True; only actual JSON booleans are labels.
        valid_label = type(label) is bool
        doc_type = parsed.get("doc_type") if parsed else None
        required = FIELD_SCHEMA.get(doc_type, []) if isinstance(doc_type, str) else []
        canonical = _canonicalize_fields(fields)
        confidence = parsed.get("confidence") if parsed else None
        tamper_type = parsed.get("tamper_type") if parsed else None
        allowed_types = {"none", "font_swap", "field_paste", "jpeg_recompress", "copy_move", "glare_blur", "unknown"}
        if (required and isinstance(fields, dict) and valid_label
                and set(canonical) == set(required)
                and all(canonical[k] is None or isinstance(canonical[k], str) for k in required)
                and type(confidence) in (int, float) and 0 <= confidence <= 1
                and isinstance(parsed.get("rationale"), str)
                and isinstance(tamper_type, str)
                and all(t in allowed_types for t in tamper_type.split("+"))):
            schema_ok += 1
        else:
            schema_fail_ids.append(row_id)
        truth = bool(gold["is_tampered"])
        if not valid_label:
            abstained_ids.append(row_id)
            fn += int(truth)
            continue
        valid_true.append(int(truth))
        valid_pred.append(int(label))
        tp += int(truth and label)
        fp += int(not truth and label)
        fn += int(truth and not label)
        tn += int(not truth and not label)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    conditional = binary_f1(valid_true, valid_pred)
    n = len(golds)
    return {
        "n": n,
        "json_parse_rate": (n - len(json_fail_ids)) / max(n, 1),
        "json_parse_failures": len(json_fail_ids),
        "json_parse_fail_ids": json_fail_ids,
        "schema_valid_rate": schema_ok / max(n, 1),
        "schema_fail_ids": schema_fail_ids,
        "field_exact_match": sum(exacts) / max(n, 1),
        "field_token_f1": sum(f1s) / max(n, 1),
        "tamper_precision": precision,
        "tamper_recall": recall,
        "tamper_f1": f1,
        "tamper_support": n,
        "tamper_positive_support": sum(bool(g["is_tampered"]) for g in golds),
        "tamper_valid_predictions": len(valid_true),
        "tamper_prediction_coverage": len(valid_true) / max(n, 1),
        "tamper_abstained_ids": abstained_ids,
        "tamper_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "tamper_conditional_f1": conditional["f1"],
    }
