"""Strict extraction output and all-example metrics; no tamper scores."""
import json
import re

from docforge.extraction import FIELDS
from docforge.utils.metrics import token_f1


def parse_output(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    return value if isinstance(value, dict) else None


def normalize(value):
    return re.sub(r'\s+', ' ', value.strip()).casefold() if isinstance(value, str) else None


def score_extraction(golds, predictions):
    if not golds or len(golds) != len(predictions):
        raise ValueError('Need nonempty matching gold and prediction lists')
    counts = {key: 0 for key in FIELDS}
    parse_ok = schema_ok = documents_ok = 0
    f1 = 0.0
    failures = []
    for gold, prediction in zip(golds, predictions):
        parsed = parse_output(prediction)
        parse_ok += parsed is not None
        fields = parsed.get('fields') if parsed is not None else None
        schema = (isinstance(fields, dict) and set(parsed) == {'fields'}
                  and set(fields) == set(FIELDS)
                  and all(v is None or isinstance(v, str) for v in fields.values()))
        schema_ok += schema
        fields = fields if isinstance(fields, dict) else {}
        hits = []
        for key in FIELDS:
            target = gold['fields'][key]
            # Missing fields must never earn credit for an unreadable/null target.
            hit = key in fields and (fields[key] is None if target is None else
                                     isinstance(fields[key], str) and normalize(fields[key]) == normalize(target))
            counts[key] += hit
            hits.append(hit)
            if key in fields and isinstance(fields[key], str) and isinstance(target, str):
                f1 += token_f1(fields[key], target)
            elif hit and target is None:
                f1 += 1
        documents_ok += bool(schema and all(hits))
        if not schema or not all(hits):
            failures.append(gold['id'])
    n = len(golds)
    return {'n': n, 'json_parse_rate': parse_ok / n, 'schema_valid_rate': schema_ok / n,
            'field_exact_match': sum(counts.values()) / (n * len(FIELDS)),
            'field_token_f1': f1 / (n * len(FIELDS)), 'document_exact_match': documents_ok / n,
            'per_field_exact_match': {key: count / n for key, count in counts.items()},
            'failure_ids': failures}


def align_predictions(golds, predictions):
    ids = [row['id'] for row in predictions]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate prediction IDs')
    if set(ids) - {row['id'] for row in golds}:
        raise ValueError('Unknown prediction IDs')
    by_id = {row['id']: row.get('raw', row.get('prediction')) for row in predictions}
    return [by_id.get(row['id']) for row in golds]
