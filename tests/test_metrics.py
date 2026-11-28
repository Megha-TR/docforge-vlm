import json

import pytest

from docforge.utils.metrics import evaluate_predictions, extract_json
from docforge.eval.harness import run_offline_eval


def gold(id="a", tampered=True):
    return {"id": id, "doc_type": "id_card", "fields": {"full_name": "Example Person"}, "is_tampered": tampered}


@pytest.mark.parametrize("text", ["not json", "{'x': False}", '[]', 'null', '42', '"text"'])
def test_nonobjects_remain_failures(text):
    assert extract_json(text) is None


def test_fenced_json_with_braces_in_strings():
    assert extract_json('```json\n{"rationale":"brace } inside"}\n```') == {"rationale": "brace } inside"}


def test_parse_failure_is_not_an_empty_success():
    scores = evaluate_predictions([gold()], [None])
    assert scores["json_parse_rate"] == 0
    assert scores["tamper_prediction_coverage"] == 0
    assert scores["tamper_confusion"]["fn"] == 1
    assert scores["json_parse_fail_ids"] == ["a"]


def test_string_false_is_not_true_or_a_valid_boolean():
    scores = evaluate_predictions([gold()], [{"is_tampered": "false"}])
    assert scores["tamper_valid_predictions"] == 0
    assert scores["tamper_confusion"]["tp"] == 0


def test_failed_positive_is_included_in_primary_recall():
    scores = evaluate_predictions([gold("a"), gold("b")], [{"is_tampered": True}, None])
    assert scores["tamper_recall"] == 0.5
    assert scores["tamper_f1"] == pytest.approx(2 / 3)
    assert scores["tamper_conditional_f1"] == 1


def test_field_aliases_and_malformed_schema():
    scores = evaluate_predictions([gold()], [{"doc_type": [], "fields": {"Name": "Example Person"}}])
    assert scores["field_exact_match"] == 1
    assert scores["schema_valid_rate"] == 0


def test_missing_predictions_and_duplicate_ids(tmp_path):
    (tmp_path / "test_clean.jsonl").write_text(json.dumps(gold()) + "\n")
    predictions = tmp_path / "preds.jsonl"
    predictions.write_text("")
    assert run_offline_eval(str(predictions), str(tmp_path))["json_parse_failures"] == 1
    row = json.dumps({"id": "a", "raw": "broken", "prediction": {}})
    predictions.write_text(row + "\n" + row)
    with pytest.raises(ValueError, match="Duplicate"):
        run_offline_eval(str(predictions), str(tmp_path))


def test_offline_uses_raw_output_instead_of_stale_parsed_value(tmp_path):
    (tmp_path / "test_clean.jsonl").write_text(json.dumps(gold()) + "\n")
    predictions = tmp_path / "preds.jsonl"
    predictions.write_text(json.dumps({"id": "a", "raw": "broken", "prediction": {}}))
    assert run_offline_eval(str(predictions), str(tmp_path))["json_parse_rate"] == 0


def test_missing_nullable_field_does_not_get_extraction_credit():
    sample = gold()
    sample["fields"] = {"full_name": None}
    scores = evaluate_predictions([sample], [{"fields": {}}])
    assert scores["field_exact_match"] == 0
    assert scores["field_token_f1"] == 0
