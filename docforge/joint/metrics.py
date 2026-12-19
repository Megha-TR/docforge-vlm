"""Joint task metrics with explicit abstentions and extraction-only ablations."""
import json

from docforge.utils.metrics import field_exact_match, micro_field_f1
from docforge.utils.prompts import FIELD_SCHEMA
from docforge.joint.data import OPERATORS


def score(golds, predictions, extraction_only=False):
    if not golds or len(golds) != len(predictions):
        raise ValueError('Nonempty aligned examples are required')
    parsed_count = schema_count = doc_hits = type_hits = joint_hits = covered = tp = fp = fn = tn = 0
    exact = f1 = 0.0
    failures, abstentions = [], []
    for gold, raw in zip(golds, predictions):
        try:
            prediction = json.loads(raw) if isinstance(raw, str) else raw
        except (ValueError, TypeError):
            prediction = None
        if not isinstance(prediction, dict):
            prediction = {}
        else:
            parsed_count += 1
        fields = prediction.get('fields')
        field_score = field_exact_match(fields, gold['fields'])
        exact += field_score
        f1 += micro_field_f1(fields, gold['fields'])
        doc_correct = prediction.get('doc_type') == gold['doc_type']
        doc_hits += doc_correct
        kind = prediction.get('doc_type')
        keys = FIELD_SCHEMA.get(kind, ()) if isinstance(kind, str) else ()
        required = {'doc_type', 'fields'} if extraction_only else {'doc_type', 'fields', 'is_tampered', 'tamper_type'}
        schema = bool(set(prediction) == required and keys and isinstance(fields, dict)
                      and set(fields) == set(keys) and all(isinstance(v, str) or v is None for v in fields.values()))
        if not extraction_only:
            label, manipulation = prediction.get('is_tampered'), prediction.get('tamper_type')
            valid_label = type(label) is bool
            parts = manipulation.split('+') if isinstance(manipulation, str) else []
            allowed = bool(parts) and (parts == ['none'] or (
                len(parts) == len(set(parts)) and all(t in OPERATORS for t in parts)))
            schema = schema and valid_label and allowed and ((manipulation == 'none') == (label is False))
            type_correct = allowed and set(parts) == set(gold.get('tamper_type', '').split('+'))
            type_hits += type_correct
            if valid_label:
                covered += 1
                tp += bool(gold['is_tampered'] and label)
                fp += bool(not gold['is_tampered'] and label)
                fn += bool(gold['is_tampered'] and not label)
                tn += bool(not gold['is_tampered'] and not label)
            else:
                fn += bool(gold['is_tampered'])
                abstentions.append(gold['id'])
        schema_count += schema
        correct = schema and doc_correct and field_score == 1 and (extraction_only or (
            prediction.get('is_tampered') == gold['is_tampered'] and type_correct))
        joint_hits += bool(correct)
        if not correct:
            failures.append(gold['id'])
    n = len(golds)
    metrics = {'n': n, 'json_parse_rate': parsed_count/n, 'schema_valid_rate': schema_count/n,
               'document_type_accuracy': doc_hits/n, 'field_exact_match': exact/n,
               'field_token_f1': f1/n, 'failure_ids': failures}
    if not extraction_only:
        precision, recall = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
        metrics.update(tamper_precision=precision, tamper_recall=recall,
                       tamper_f1=2*precision*recall/max(precision+recall, 1e-12),
                       tamper_accuracy=(tp+tn)/n,
                       tamper_type_accuracy=type_hits/n,
                       joint_document_exact_match=joint_hits/n,
                       false_positive_rate=fp/max(sum(not r['is_tampered'] for r in golds), 1),
                       prediction_coverage=covered/n, abstained_ids=abstentions,
                       tamper_confusion={'tp':tp, 'fp':fp, 'fn':fn, 'tn':tn})
    return metrics
