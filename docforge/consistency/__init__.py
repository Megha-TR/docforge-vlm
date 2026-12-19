"""Evidence-based document issue checking; no authenticity verdict."""
import json
import re
from datetime import datetime
from decimal import Decimal

VISUAL_TYPES = ('none', 'duplicate_field', 'font_mismatch', 'background_patch', 'uncertain')
SYSTEM_PROMPT = 'Inspect visible document formatting. Return only JSON. Do not assess authenticity.'
USER_PROMPT = (
    'Look only for obvious formatting issues: duplicate_field (a field value visibly repeated in an '
    'unrelated empty area), font_mismatch (one field value much larger than other field values), '
    'or background_patch (one field value on a conspicuous colored rectangle inconsistent with other values). '
    'Different heading/label sizes, consistently bold values, and consistently colored value backgrounds '
    'are normal. A consistent document has issue_type none. '
    'If you cannot tell, use uncertain. Return exactly '
    '{"issue_type":"none|duplicate_field|font_mismatch|background_patch|uncertain",'
    '"evidence":"brief visible observation and field/location, or no obvious issue detected"}. '
    'Do not infer editing history or claim fraud.'
)


def parse_visual(raw):
    """Invalid model responses are review cases, never clean predictions."""
    try:
        if isinstance(raw, str):
            # Accept a single whole-response Markdown fence, never search prose
            # for a convenient JSON fragment or discard trailing explanations.
            match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', raw, re.DOTALL)
            if match:
                raw = match.group(1)
        result = json.loads(raw)
        if (not isinstance(result, dict) or set(result) != {'issue_type', 'evidence'}
                or result['issue_type'] not in VISUAL_TYPES
                or not isinstance(result['evidence'], str) or not result['evidence'].strip()):
            raise ValueError('Invalid visual issue schema')
        return result
    except (ValueError, TypeError):
        return {'issue_type': 'uncertain', 'evidence': 'Model response was missing or invalid.'}


def amount(value):
    # Explicit contract: ungrouped decimals or comma-grouped thousands, dot cents.
    # Reject ambiguous locales, symbols, NaN/Infinity, booleans and guessed values.
    if isinstance(value, bool) or value is None:
        raise ValueError('Missing/invalid amount')
    text = str(value).strip()
    if not re.fullmatch(r'-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?', text):
        raise ValueError('Unsupported monetary format')
    return Decimal(text.replace(',', ''))


def check_fields(document):
    """Check extracted values; callers must retain/verify their extraction provenance.

    Dates must be ISO YYYY-MM-DD. Monetary totals use a one-cent tolerance.
    Missing operands produce explicit not_checked records, not a passing check.
    """
    if not isinstance(document, dict) or not isinstance(document.get('fields'), dict):
        raise ValueError('Expected an object containing fields')
    fields, checks, issues = document['fields'], [], []

    def money_check(name, operands, expected):
        try:
            values = {key: amount(fields.get(key)) for key in operands}
        except ValueError:
            checks.append({'check': name, 'status': 'not_checked',
                           'reason': 'Missing, unreadable or unsupported monetary values.'})
            return
        wanted, actual = expected(values), values[operands[-1]]
        status = 'issue' if abs(actual - wanted) > Decimal('0.01') else 'pass'
        evidence = {'observed': {k: str(v) for k, v in values.items()}, 'expected': str(wanted)}
        checks.append({'check': name, 'status': status, 'evidence': evidence})
        if status == 'issue':
            issues.append({'issue_type': name, 'fields': list(operands), 'evidence': evidence})

    if document.get('doc_type') == 'invoice':
        money_check('invoice_total_mismatch', ('subtotal', 'tax', 'total_amount'),
                    lambda v: v['subtotal'] + v['tax'])
    if document.get('doc_type') == 'bank_statement':
        money_check('balance_mismatch', ('opening_balance', 'credits', 'debits', 'closing_balance'),
                    lambda v: v['opening_balance'] + v['credits'] - v['debits'])
    if document.get('doc_type') == 'bank_statement' or any(
            key in fields for key in ('start_date', 'end_date')):
        try:
            dates = [fields.get(key) for key in ('start_date', 'end_date')]
            if not all(isinstance(v, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', v) for v in dates):
                raise ValueError('Dates must use ISO format')
            start, end = [datetime.strptime(v, '%Y-%m-%d') for v in dates]
            status = 'issue' if start > end else 'pass'
            evidence = {'start_date': dates[0], 'end_date': dates[1]}
            checks.append({'check': 'reversed_date_range', 'status': status, 'evidence': evidence})
            if status == 'issue':
                issues.append({'issue_type': 'reversed_date_range',
                               'fields': ['start_date', 'end_date'], 'evidence': evidence})
        except ValueError:
            checks.append({'check': 'reversed_date_range', 'status': 'not_checked',
                           'reason': 'Missing, unreadable or non-ISO dates.'})
    return {'scope': 'consistency_of_supplied_fields', 'issues': issues, 'checks': checks,
            'status': 'issues_found' if issues else 'needs_review' if not checks or any(
                c['status'] == 'not_checked' for c in checks) else 'no_issue_detected'}
