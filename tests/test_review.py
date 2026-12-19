import pytest
from docforge.review import review, document


def test_reference_changes_and_consistency_are_separate():
    result = review({'doc_type':'invoice','fields':{'invoice_id':'NEW','subtotal':'100','tax':'10','total_amount':'110'}},
                    {'fields':{'invoice_id':'OLD','total_amount':'110.00','buyer':None}})
    assert result['reference_comparison']['mismatch_count'] == 1
    assert result['reference_comparison']['unavailable_count'] == 1
    assert result['consistency']['status'] == 'no_issue_detected'
    assert result['reference_comparison']['comparisons'][0]['reference']=='OLD'


def test_amount_format_and_identifier_format():
    result = review({'doc_type':'id_card','fields':{'id_number':'00123','full_name':'Asha'}},
                    {'fields':{'id_number':'123','full_name':' Asha '}})
    assert [r['status'] for r in result['reference_comparison']['comparisons']] == ['mismatch','match']
    result = review({'fields':{'total_amount':'1,000.00'}},{'fields':{'total_amount':'1000'}},'invoice')
    assert result['reference_comparison']['status']=='matches_reference'


def test_missing_and_unsupported_values_never_match():
    for fields in ({}, {'date':None}, {'date':''}):
        assert review({'fields':fields},{'fields':{'date':'2026-01-01'}},'invoice')['reference_comparison']['status']=='needs_review'
    assert review({'fields':{}},{'fields':{}},'invoice')['reference_comparison']['status']=='needs_review'
    assert review({'fields':{'total_amount':'$1'}},{'fields':{'total_amount':'$1'}},'invoice')['reference_comparison']['status']=='needs_review'


def test_saved_prediction_and_legacy_flags():
    assert document({'prediction':{'fields':{'vendor':'X'},'is_tampered':False}},'invoice') == {
        'doc_type':'invoice','fields':{'vendor':'X'}}
    with pytest.raises(ValueError):
        document({'doc_type':'id_card','fields':{}},'invoice')
    for invalid in ('null','{}','{"fields":{"name":true}}','{"fields":{"name":{}}}'):
        with pytest.raises(ValueError):
            document(invalid,'invoice')


