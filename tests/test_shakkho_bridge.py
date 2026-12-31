"""Tests for the Shakkho -> BhashaForge bridge (verdict_to_dpo + adapter)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shakkho_bridge import adapter, verdict_to_dpo
from shakkho_bridge.adapter import ShakkhoLLMConfig, health_check
from shakkho_bridge.verdict_to_dpo import convert_report, load_sample


def test_sample_file_is_valid_and_labelled():
    sample = load_sample()
    assert sample["_sample"] is True
    assert "SAMPLE" in sample["sample_notice"]
    assert len(sample["claims"]) >= 3
    verdicts = {c["verdict"] for c in sample["claims"]}
    assert {"supported", "contradicted", "insufficient"} <= verdicts


def test_sample_converts_to_wellformed_pairs():
    pairs = convert_report(load_sample())
    assert len(pairs) == 4  # one per sample claim
    for pair in pairs:
        assert pair["prompt"] and pair["chosen"] and pair["rejected"]
        assert pair["chosen"] != pair["rejected"]
        assert pair["meta"]["source"] == "shakkho_verdict"
        assert pair["meta"]["sample"] is True
        # Template-built sides must be labelled as such, never passed off
        # as human/model-written answers.
        assert pair["meta"]["chosen_source"] == "verdict_template"
        assert pair["meta"]["rejected_source"] == "synthetic_ungrounded_template"


def test_contradicted_claim_chosen_cites_counter_evidence():
    pairs = convert_report(load_sample())
    pair = next(p for p in pairs if p["meta"]["verdict"] == "contradicted")
    assert "সমর্থিত নয়" in pair["chosen"]
    assert "sample-src-2" in pair["chosen"]          # evidence is cited
    assert "নিশ্চিতভাবেই সত্য" in pair["rejected"]      # bare assertion rejected


def test_insufficient_claim_chosen_abstains():
    pairs = convert_report(load_sample())
    pair = next(p for p in pairs if p["meta"]["verdict"] == "insufficient")
    assert "পর্যাপ্ত প্রমাণ নেই" in pair["chosen"]
    assert "নিশ্চিত উত্তর দেওয়া যাচ্ছে না" in pair["chosen"]


def test_explicit_answer_fields_take_precedence():
    report = {
        "question": "প্রশ্ন?",
        "claims": [{
            "claim": "একটি দাবি।",
            "verdict": "verified",
            "evidence": [{"quote": "প্রমাণের উদ্ধৃতি।"}],
            "answer_with_evidence": "প্রমাণসহ উত্তর।",
            "answer_without_evidence": "প্রমাণ ছাড়া উত্তর।",
        }],
    }
    (pair,) = convert_report(report)
    assert pair["chosen"] == "প্রমাণসহ উত্তর।"
    assert pair["rejected"] == "প্রমাণ ছাড়া উত্তর।"
    assert pair["meta"]["verdict"] == "supported"  # alias normalised
    assert pair["meta"]["chosen_source"] == "explicit_answer_field"


def test_alternative_field_names_and_bare_list():
    claims = [{
        "statement": "আরেকটি দাবি।",
        "verdict": "unsupported",
        "evidence": ["সাধারণ string প্রমাণ।"],
    }]
    (pair,) = convert_report(claims)
    assert pair["meta"]["verdict"] == "contradicted"
    assert "আরেকটি দাবি" in pair["prompt"]


def test_unusable_claims_are_skipped():
    report = {"claims": [{"verdict": "supported"}, {"text": "  "},
                         {"text": "বৈধ দাবি।", "verdict": "supported",
                          "for_evidence": [{"quote": "প্রমাণ।", "strength": 0.9}]}]}
    pairs = convert_report(report)
    assert len(pairs) == 1
    assert "বৈধ দাবি" in pairs[0]["chosen"]


def test_cli_sample_prints_parseable_jsonl(capsys):
    assert verdict_to_dpo.main(["--sample"]) == 0
    captured = capsys.readouterr()
    lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert len(lines) == 4
    for line in lines:
        row = json.loads(line)
        assert {"prompt", "chosen", "rejected"} <= set(row)
    assert "SAMPLE" in captured.err


def test_adapter_env_config_roundtrip(monkeypatch):
    monkeypatch.setenv("BHASHAFORGE_ENDPOINT",
                       "http://127.0.0.1:8001/v1/chat/completions")
    monkeypatch.setenv("BHASHAFORGE_MODEL", "bhashaforge")
    config = ShakkhoLLMConfig.from_env()
    assert config.base_url == "http://127.0.0.1:8001/v1"
    env = config.env_dict()
    assert env["BHASHAFORGE_ENDPOINT"] == "http://127.0.0.1:8001/v1/chat/completions"
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8001/v1"
    assert config.openai_client_kwargs()["base_url"] == config.base_url
    assert config.chat_kwargs()["model"] == "bhashaforge"


def test_adapter_health_check_fails_gracefully_when_nothing_serves():
    config = ShakkhoLLMConfig(base_url="http://127.0.0.1:9/v1")
    result = health_check(config, timeout=2.0)
    assert result["ok"] is False
    assert result["model_available"] is False
    assert result["error"]
