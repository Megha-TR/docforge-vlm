"""Extraction review and reference comparisons, without loading a model."""
import json
import re
from docforge.consistency import amount, check_fields

MONEY_FIELDS = {'total_amount', 'subtotal', 'tax', 'opening_balance', 'closing_balance', 'credits', 'debits'}


def document(value, doc_type=None):
    if isinstance(value, str):
        match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', value, re.DOTALL)
        value = json.loads(match.group(1) if match else value)
    if isinstance(value, dict) and 'prediction' in value:
        value = value['prediction']
    if not isinstance(value, dict) or not isinstance(value.get('fields'), dict):
        raise ValueError('Expected JSON containing a fields object.')
    if not all(isinstance(k, str) and (v is None or isinstance(v, (str, int, float)))
               and not isinstance(v, bool) for k, v in value['fields'].items()):
        raise ValueError('Field values must be text, numbers or null.')
    kind = value.get('doc_type', doc_type)
    if kind not in ('invoice', 'id_card', 'bank_statement'):
        raise ValueError('Choose invoice, id_card or bank_statement.')
    if doc_type and kind != doc_type:
        raise ValueError('Extracted document type differs from the selected type.')
    # Historical authenticity predictions are not part of extraction review.
    return {'doc_type': kind, 'fields': dict(value['fields'])}


def compare_reference(extracted, reference):
    """Only compare supplied reference keys; unknown values never count as matches."""
    current = document(extracted)
    expected = document(reference, current['doc_type'])
    records = []
    for key, old in expected['fields'].items():
        new = current['fields'].get(key)
        if old is None or new is None or str(old).strip() == '' or str(new).strip() == '':
            status, method = 'unavailable', 'missing_or_unreadable_value'
        elif key in MONEY_FIELDS:
            try:
                same = amount(old) == amount(new)
                status, method = ('match' if same else 'mismatch'), 'decimal_value'
            except ValueError:
                status, method = 'unavailable', 'unsupported_amount_format'
        else:
            status = 'match' if str(old).strip() == str(new).strip() else 'mismatch'
            method = 'text_ignoring_outer_whitespace'
        records.append({'field':key, 'reference':old, 'extracted':new,
                        'status':status, 'comparison':method})
    mismatches = sum(r['status']=='mismatch' for r in records)
    unavailable = sum(r['status']=='unavailable' for r in records)
    return {'status': 'mismatches_found' if mismatches else 'needs_review' if unavailable or not records
                    else 'matches_reference', 'mismatch_count':mismatches,
            'unavailable_count':unavailable, 'comparisons':records}


def review(extracted, reference=None, doc_type=None):
    current = document(extracted, doc_type)
    return {'extraction':current,
            'reference_comparison': compare_reference(current, reference) if reference is not None
                else {'status':'not_provided','comparisons':[]},
            'consistency':check_fields(current)}
