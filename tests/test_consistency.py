import pytest
from docforge.consistency import amount, check_fields, parse_visual


def test_invoice_evidence_and_missing_values():
    doc = {'doc_type': 'invoice', 'fields': {'subtotal': '1,000.00', 'tax': '50.00', 'total_amount': '1,100.00'}}
    result = check_fields(doc)
    assert result['issues'][0]['evidence']['expected'] == '1050.00'
    doc['fields']['total_amount'] = '1,050.01'
    assert check_fields(doc)['status'] == 'no_issue_detected'
    doc['fields']['tax'] = None
    assert check_fields(doc)['status'] == 'needs_review'


def test_bank_balance_and_dates_are_independent():
    doc = {'doc_type': 'bank_statement', 'fields': {'opening_balance': '100', 'credits': '50',
           'debits': '20', 'closing_balance': '130', 'start_date': '2026-12-19', 'end_date': '2026-01-01'}}
    result = check_fields(doc)
    assert [i['issue_type'] for i in result['issues']] == ['reversed_date_range']
    doc['fields']['end_date'] = '2026-12-20'
    doc['fields']['closing_balance'] = '120'
    assert [i['issue_type'] for i in check_fields(doc)['issues']] == ['balance_mismatch']
    doc['fields']['start_date'] = '19/12/2026'
    assert check_fields(doc)['checks'][1]['status'] == 'not_checked'


@pytest.mark.parametrize('value', [None, True, 'NaN', 'Infinity', '1.000,20', '1,00', '$20', '1e6'])
def test_ambiguous_amounts_are_rejected(value):
    with pytest.raises(ValueError):
        amount(value)


def test_unknown_and_invalid_visual_are_not_clean():
    assert check_fields({'fields': {}})['status'] == 'needs_review'
    for raw in ('{}', 'null', 'not json', '{"issue_type":"none","evidence":""}'):
        assert parse_visual(raw)['issue_type'] == 'uncertain'
    assert parse_visual('{"issue_type":"duplicate_field","evidence":"Invoice ID repeated in footer"}')['issue_type'] == 'duplicate_field'


def test_feasibility_pairs_and_abstentions(tmp_path):
    from PIL import Image, ImageChops
    from docforge.consistency.experiment import prepare, score
    rows = prepare(tmp_path/'pilot')
    assert len(rows) == 12
    for i in range(0, 12, 2):
        assert rows[i]['source_id'] == rows[i+1]['source_id']
        assert ImageChops.difference(Image.open(rows[i]['image']), Image.open(rows[i+1]['image'])).getbbox()
    predictions = [{'id':r['id'], 'raw': '{"issue_type":"none","evidence":"No issue"}'} for r in rows]
    metrics = score(rows, predictions)
    assert metrics['detection_accuracy'] == .5 and metrics['confusion_on_covered']['fn'] == 6
    predictions[0]['raw'] = '{}'
    metrics = score(rows, predictions)
    assert metrics['abstentions'] == 1 and metrics['detection_accuracy'] == 5/12
    with pytest.raises(ValueError):
        score(rows, predictions + predictions[:1])


def test_validation_balance_and_reproducibility(tmp_path):
    from collections import Counter
    from docforge.consistency.experiment import prepare_validation
    from docforge.extraction.data import sha256
    rows = prepare_validation(tmp_path/'first')
    other = prepare_validation(tmp_path/'second')
    assert Counter(r['issue_type'] for r in rows) == {'none':36,'duplicate_field':12,'font_mismatch':12,'background_patch':12}
    assert len({r['source_id'] for r in rows}) == 36
    assert Counter(r['doc_type'] for r in rows) == {'id_card':24,'invoice':24,'bank_statement':24}
    assert [r['id'] for r in rows] == [r['id'] for r in other]
    assert all(sha256(a['image'])==sha256(b['image']) for a,b in zip(rows,other))
