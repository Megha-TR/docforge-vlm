import json
from pathlib import Path

import pytest

from docforge.joint.data import prepare_data, verify_data, SPLITS
from docforge.joint.metrics import score
from docforge.utils.io import read_jsonl


def test_joint_source_isolation_masks_and_benign_degradation(tmp_path):
    cfg = {'seed':42, 'num_train':12, 'num_val':6, 'num_test':6}
    prepare_data(cfg, tmp_path / 'data')
    verify_data(tmp_path / 'data')
    clean = read_jsonl(tmp_path / 'data/test_clean.jsonl')
    noisy = read_jsonl(tmp_path / 'data/test_noisy.jsonl')
    assert [(r['source_id'], r['fields'], r['is_tampered']) for r in clean] == [
        (r['source_id'], r['fields'], r['is_tampered']) for r in noisy]
    assert sum(r['is_tampered'] for r in noisy) == 3
    assert {r['doc_type'] for r in clean} == {'id_card','invoice','bank_statement'}
    assert all('confidence' not in json.loads(r['target']) for r in clean)
    for r in read_jsonl(tmp_path / 'data/train_extraction.jsonl'):
        assert set(json.loads(r['target'])) == {'doc_type','fields'}
        assert 'identify synthetic content edits' not in r['system_prompt']
        assert 'is_tampered' not in r['user_prompt']
    with pytest.raises(FileExistsError):
        prepare_data(cfg, tmp_path / 'data')


def test_joint_metrics_count_missing_positive_and_false_alarms():
    gold = {'id':'a','doc_type':'invoice','fields':{'vendor':'Example'}, 'is_tampered':True}
    negative = dict(gold,id='b',is_tampered=False)
    prediction = {'doc_type':'invoice','fields':{'vendor':'Example'},'is_tampered':True,'tamper_type':'font_swap'}
    result = score([gold,negative],[None,prediction])
    assert result['tamper_confusion'] == {'tp':0,'fp':1,'fn':1,'tn':0}
    assert result['prediction_coverage'] == 0.5
    assert result['false_positive_rate'] == 1
    assert result['json_parse_rate'] == 0.5
    ablation = score([gold],[{'doc_type':'invoice','fields':{'vendor':'Example'}}],extraction_only=True)
    assert ablation['field_exact_match'] == 1
    assert 'tamper_f1' not in ablation


def test_invalid_labels_are_errors_in_accuracy():
    row = {'id':'a','doc_type':'invoice','fields':{'vendor':'Example'},'is_tampered':False}
    result = score([row],[{'is_tampered':'false'}])
    assert result['tamper_accuracy'] == 0
    assert result['prediction_coverage'] == 0


def test_benign_training_degradation_crosses_both_classes(tmp_path):
    prepare_data({'seed':42,'num_train':24,'num_val':6,'num_test':6},tmp_path/'data')
    rows=read_jsonl(tmp_path/'data/train.jsonl')
    for quality in ('clean','degraded'):
        chosen=[r for r in rows if r['capture_quality']==quality]
        assert len(chosen)==12
        assert sum(r['is_tampered'] for r in chosen)==6


def test_bank_periods_are_chronological():
    from datetime import datetime
    from docforge.joint.data import sample_fields
    for _ in range(20):
        start,end=sample_fields('bank_statement')['statement_period'].split(' - ')
        assert datetime.strptime(start,'%d/%m/%Y') <= datetime.strptime(end,'%d/%m/%Y')


def test_wrong_or_inconsistent_tamper_types_are_failures():
    fields = {'vendor':'Example','invoice_id':'INV-1','date':'01/01/2026',
              'total_amount':'10.00','currency':'INR','buyer':'Example Buyer'}
    gold = {'id':'a','doc_type':'invoice','fields':fields,'is_tampered':True,
            'tamper_type':'font_swap+field_paste'}
    correct = {k:v for k,v in gold.items() if k != 'id'}
    correct['tamper_type'] = 'field_paste+font_swap'
    result = score([gold],[correct])
    assert result['joint_document_exact_match'] == 1
    assert result['failure_ids'] == []
    for manipulation in ('font_swap','none+font_swap','font_swap+font_swap'):
        result = score([gold],[dict(correct,tamper_type=manipulation)])
        assert result['tamper_accuracy'] == 1
        assert result['tamper_type_accuracy'] == 0
        assert result['joint_document_exact_match'] == 0
        assert result['failure_ids'] == ['a']
