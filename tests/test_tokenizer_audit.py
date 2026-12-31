import json

import pytest

from tokenizer_audit.audit import (
    audit_pairs,
    byte_fallback_encode,
    load_bornoboonon_bpe,
    load_hf_tokenizer,
)
from tokenizer_audit.sample_texts import SAMPLE_PAIRS


def test_sample_pairs_are_labelled_and_parallel():
    assert len(SAMPLE_PAIRS) >= 8
    assert all(p["sample"] and p["bn"] and p["en"] for p in SAMPLE_PAIRS)


def test_byte_fallback_bengali_costs_more_bytes():
    # Bengali chars are 3 bytes in UTF-8, ASCII English 1 byte.
    assert len(byte_fallback_encode("বাংলা")) == len("বাংলা".encode("utf-8"))
    assert len(byte_fallback_encode("Bangla")) == 6
    report = audit_pairs(SAMPLE_PAIRS, byte_fallback_encode, "byte-fallback (test)")
    agg = report["aggregate"]
    assert agg["bn"]["total_tokens"] > agg["en"]["total_tokens"]
    assert agg["bn_en_token_ratio"] > 1.0
    assert agg["bn"]["bytes_per_token"] == 1.0  # by construction of fallback
    assert report["sample_data"] is True


def test_audit_cost_uses_supplied_price_only():
    no_price = audit_pairs(SAMPLE_PAIRS[:2], byte_fallback_encode, "byte-fallback")
    assert "cost_at_price_per_1m" not in no_price["aggregate"]["bn"]
    priced = audit_pairs(SAMPLE_PAIRS[:2], byte_fallback_encode,
                         "byte-fallback", price_per_1m=2.0)
    bn = priced["aggregate"]["bn"]
    assert bn["cost_at_price_per_1m"] == pytest.approx(
        bn["total_tokens"] / 1_000_000 * 2.0
    )
    assert priced["price_per_1m_tokens_input"] == 2.0


def test_bornoboonon_bpe_loader_greedy_match(tmp_path):
    fake = {
        "model": {
            "type": "BPE",
            "vocab": {"বাং": 0, "লা": 1, "বাংলা": 2, " ": 3, "ভাষা": 4, "a": 5},
            "merges": [],
        }
    }
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(fake, ensure_ascii=False), encoding="utf-8")
    encode = load_bornoboonon_bpe(path)
    assert encode("বাংলা ভাষা") == ["বাংলা", " ", "ভাষা"]
    # unknown chars still count as one token each, never crash
    assert encode("বাংলাz") == ["বাংলা", "z"]


def test_bornoboonon_bpe_missing_file_is_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bornoboonon_bpe(tmp_path / "nope.json")


def test_hf_tokenizer_without_transformers_is_clear_error():
    try:
        import transformers  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="transformers is not installed"):
            load_hf_tokenizer("Qwen/Qwen2.5-1.5B-Instruct")
    else:
        pytest.skip("transformers installed; offline env cannot download tokenizer")
