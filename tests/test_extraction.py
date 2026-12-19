import json
from pathlib import Path

import pytest

from docforge.extraction import FIELDS, SYSTEM_PROMPT, USER_PROMPT
from docforge.extraction.data import build_extraction_dataset, sha256, verify_dataset
from docforge.extraction.experiment import prepare, validate_run, train_config, write_report, parse_ocr
from docforge.extraction.metrics import align_predictions, score_extraction
from docforge.multimodal import user_messages


def config(tmp_path):
    return {'run_dir': str(tmp_path / 'run'), 'seed': 42, 'num_train': 16, 'num_val': 2,
            'num_test': 2, 'model_name_or_path': 'tiny', 'min_pixels': 200704,
            'max_pixels': 401408, 'max_new_tokens': 192, 'overfit_epochs': 30,
            'training': {'lora_dropout': 0.05}}


def gold():
    return {'id': 'a', 'fields': dict(zip(FIELDS, ['Example Supplies', 'INV-123', '2026-01-02', '1,000.00']))}


def test_extraction_prompt_is_used_by_shared_message_builder():
    messages = user_messages({'system_prompt': SYSTEM_PROMPT, 'user_prompt': USER_PROMPT})
    assert messages[0]['content'] == SYSTEM_PROMPT
    assert messages[1]['content'][1]['text'] == USER_PROMPT
    assert 'tampered' not in str(messages)
    assert user_messages()[0]['content'] != SYSTEM_PROMPT


def test_grouped_data_holdouts_hashes_and_no_overwrite(tmp_path):
    cfg = config(tmp_path)
    output = tmp_path / 'data'
    manifest = build_extraction_dataset(cfg, output)
    assert manifest['counts']['train'] == 16
    assert manifest['counts']['test_degraded'] == 2
    assert verify_dataset(output) == manifest
    row = json.loads((output / 'test_degraded.jsonl').read_text().splitlines()[0])
    assert row['content_manipulated'] is False
    assert row['readability'] == 'unreviewed'
    assert set(json.loads(row['target'])) == {'fields'}
    with pytest.raises(FileExistsError):
        build_extraction_dataset(cfg, output)
    with (output / 'train.jsonl').open('a') as handle:
        handle.write('{}\n')
    with pytest.raises(ValueError, match='Dataset changed'):
        verify_dataset(output)


def test_holdout_leakage_fails_even_when_hashes_are_updated(tmp_path):
    output = tmp_path / 'data'
    build_extraction_dataset(config(tmp_path), output)
    path = output / 'test_unseen_clean.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['template_id'] = 0
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    # Change both pair metadata and hash to test the structural check, not only checksums.
    noisy = output / 'test_unseen_degraded.jsonl'
    noisy_rows = [json.loads(line) for line in noisy.read_text().splitlines()]
    noisy_rows[0]['template_id'] = 0
    noisy.write_text(''.join(json.dumps(row) + '\n' for row in noisy_rows))
    manifest = json.loads((output / 'manifest.json').read_text())
    for changed in (path, noisy):
        manifest['files'][changed.name] = sha256(changed)
    (output / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='template leakage'):
        verify_dataset(output)


def test_metrics_missing_malformed_extra_fields_and_nulls():
    g = gold()
    perfect = json.dumps({'fields': g['fields']})
    scores = score_extraction([g, g], [perfect, None])
    assert scores['json_parse_rate'] == 0.5
    assert scores['field_exact_match'] == 0.5
    assert scores['document_exact_match'] == 0.5
    extra = {'fields': g['fields'], 'confidence': 0.9}
    assert score_extraction([g], [extra])['schema_valid_rate'] == 0
    assert score_extraction([g], [extra])['document_exact_match'] == 0
    assert score_extraction([g], ['```json\n' + perfect + '\n```'])['json_parse_rate'] == 0
    g['fields']['vendor'] = None
    partial = {key: value for key, value in g['fields'].items() if key != 'vendor'}
    assert score_extraction([g], [{'fields': partial}])['per_field_exact_match']['vendor'] == 0
    with pytest.raises(ValueError):
        score_extraction([], [])


def test_prediction_alignment_does_not_hide_missing_or_duplicate_rows():
    assert align_predictions([gold()], []) == [None]
    with pytest.raises(ValueError, match='Duplicate'):
        align_predictions([gold()], [{'id': 'a'}, {'id': 'a'}])
    with pytest.raises(ValueError, match='Unknown'):
        align_predictions([gold()], [{'id': 'b'}])


def test_prepare_pending_report_and_frozen_config(tmp_path):
    cfg = config(tmp_path)
    prepare(cfg)
    validate_run(cfg)
    assert 'pending' in (Path(cfg['run_dir']) / 'REPORT.md').read_text()
    assert 'overfit |' not in (Path(cfg['run_dir']) / 'REPORT.md').read_text()
    assert 'val_path' not in train_config(cfg, True)
    assert train_config(cfg, True)['lora_dropout'] == 0
    cfg['seed'] = 43
    with pytest.raises(ValueError, match='Config differs'):
        validate_run(cfg)


def test_ocr_labels_with_inline_and_next_line_values():
    text = 'Vendor\nExample Supplies\nInvoice ID INV-123\nDate: 2026-01-02\nTotal 1,000.00\n'
    assert parse_ocr(text) == {'fields': gold()['fields']}


def test_full_training_requires_a_passing_diagnostic(tmp_path, monkeypatch):
    from docforge.extraction.experiment import train
    import docforge.train
    cfg = config(tmp_path)
    prepare(cfg)
    called = []
    monkeypatch.setattr(docforge.train, 'train_lora', lambda cfg: called.append(cfg))
    with pytest.raises(RuntimeError, match='overfit check'):
        train(cfg)
    (Path(cfg['run_dir']) / 'overfit_gate.json').write_text(json.dumps({'passed': False}))
    with pytest.raises(RuntimeError, match='overfit check'):
        train(cfg)
    assert not called


def test_report_rejects_results_for_another_dataset(tmp_path):
    cfg = config(tmp_path)
    prepare(cfg)
    output = Path(cfg['run_dir']) / 'zero_shot'
    output.mkdir()
    (output / 'metrics.json').write_text(json.dumps({'test_clean': {'n': 2}}))
    (output / 'metadata.json').write_text(json.dumps({'dataset_manifest_sha256': 'wrong', 'config': cfg}))
    with pytest.raises(ValueError, match='different data'):
        write_report(cfg)
