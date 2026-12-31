import json
from pathlib import Path

from data_forge.contamination import contamination_report
from data_forge.dedup import deduplicate, exact_hash, jaccard, normalize_text, shingles
from data_forge.license_ledger import LedgerEntry, LicenseLedger, sample_ledger
from data_forge.pii import find_pii, scrub_pii
from data_forge.pipeline import load_corpus, prepare_corpus
from data_forge.quality import quality_report, repetition_ratio, script_ratios

REPO_ROOT = Path(__file__).resolve().parents[1]
BN_LONG = ("বাংলাদেশ দক্ষিণ এশিয়ার একটি নদীমাতৃক দেশ। পদ্মা মেঘনা ও যমুনা নদী "
           "এই দেশের ভূগোল ও কৃষিকে গভীরভাবে প্রভাবিত করেছে প্রতিদিন।")


def test_normalize_and_exact_hash_ignore_punctuation_and_case():
    assert normalize_text("Hello,  WORLD!") == "hello world"
    assert exact_hash("Hello, world!") == exact_hash("hello world")
    assert exact_hash("hello world") != exact_hash("hello there")


def test_dedup_exact_and_near():
    docs = [
        {"id": "a", "text": BN_LONG},
        {"id": "b", "text": BN_LONG},  # exact duplicate
        {"id": "c", "text": BN_LONG + " আরও একটি বাক্য।"},  # near duplicate
        {"id": "d", "text": "সম্পূর্ণ আলাদা একটি লেখা যেখানে অন্য বিষয়ে আলোচনা করা হয়েছে বিস্তারিতভাবে।"},
    ]
    kept, removed = deduplicate(docs, near_threshold=0.7)
    assert [d["id"] for d in kept] == ["a", "d"]
    kinds = {d["id"]: d["kind"] for d in removed}
    assert kinds == {"b": "exact", "c": "near"}
    assert all(d["duplicate_of"] == "a" for d in removed)


def test_shingle_jaccard():
    a = shingles("one two three four five six")
    assert jaccard(a, a) == 1.0
    assert jaccard(a, set()) == 0.0
    assert jaccard(set(), set()) == 1.0


def test_quality_script_ratios_and_repetition():
    bn = script_ratios("বাংলা ভাষা সুন্দর")
    assert bn["bengali"] > 0.9 and bn["english"] == 0.0
    en = script_ratios("English text only here")
    assert en["english"] == 1.0
    assert repetition_ratio("ভালো ভালো ভালো ভালো") == 0.75
    assert quality_report("হ্যালো।")["passes"] is False
    assert quality_report(BN_LONG)["passes"] is True


def test_pii_scrub_bd_phone_email_nid():
    text = ("ফোন 01712345678, আরেকটি +8801812345678, "
            "ইমেইল demo.user@example.com, এনআইডি 1234567890123।")
    clean, counts = scrub_pii(text)
    assert "01712345678" not in clean and "[PHONE]" in clean
    assert "demo.user@example.com" not in clean and "[EMAIL]" in clean
    assert "1234567890123" not in clean and "[NID]" in clean
    assert counts == {"email": 1, "bd_phone": 2, "nid_like": 1}
    findings = find_pii(text)
    assert {f["type"] for f in findings} == {"email", "bd_phone", "nid_like"}
    # findings are masked, never raw
    assert all("01712345678" not in f["masked"] for f in findings)


def test_pii_does_not_eat_plain_numbers():
    clean, counts = scrub_pii("২০২৬ সালে ১২টি প্রকল্প এবং 42 টি বই।")
    assert counts == {}
    assert clean.startswith("২০২৬")


def test_license_ledger_roundtrip_and_validation(tmp_path):
    ledger = sample_ledger()
    assert ledger.validate() == []
    assert all(e.sample for e in ledger.entries)
    path = tmp_path / "ledger.json"
    ledger.save(path)
    loaded = LicenseLedger.load(path)
    assert [e.source for e in loaded.entries] == [e.source for e in ledger.entries]
    bad = LicenseLedger(entries=[LedgerEntry(source="x", license="Made-Up-1.0")])
    assert any("unknown license" in p for p in bad.validate())


def test_contamination_flags_shared_ngram():
    benchmark = [{"id": "q1", "text": "বাংলাদেশের রাজধানী কোনটি এবং কেন এটি গুরুত্বপূর্ণ শহর হিসেবে পরিচিত"}]
    docs = [
        {"id": "clean", "text": "কৃষি বাংলাদেশের অর্থনীতির একটি বড় ভিত্তি এবং অনেক মানুষ এতে কাজ করে।"},
        {"id": "leaky", "text": "প্রশ্ন: বাংলাদেশের রাজধানী কোনটি এবং কেন এটি গুরুত্বপূর্ণ শহর হিসেবে পরিচিত — উত্তর ঢাকা।"},
    ]
    report = contamination_report(docs, benchmark, n=8)
    assert [f["id"] for f in report["flagged"]] == ["leaky"]
    assert report["clean_ids"] == ["clean"]
    assert report["contamination_rate"] == 0.5


def test_pipeline_on_sample_corpus_end_to_end():
    docs = load_corpus(REPO_ROOT / "data" / "sample" / "sample_corpus.jsonl")
    assert len(docs) == 10
    assert all(d.get("sample") for d in docs)
    result = prepare_corpus(docs, sample=True)
    assert result["mode"] == "sample"
    rejected_ids = {r["id"] for r in result["quality_rejected"]}
    assert rejected_ids == {"sample-short-01", "sample-repetitive-01"}
    dup_ids = {d["id"] for d in result["duplicates_removed"]}
    assert dup_ids == {"sample-dup-01"}
    assert result["pii_scrubbed_totals"] == {"email": 1, "bd_phone": 1}
    kept_ids = [d["id"] for d in result["documents"]]
    assert "sample-pii-01" in kept_ids
    pii_doc = next(d for d in result["documents"] if d["id"] == "sample-pii-01")
    assert "01712345678" not in pii_doc["text"] and "[PHONE]" in pii_doc["text"]
    assert result["kept_docs"] == 7


def test_load_corpus_txt_and_jsonl(tmp_path):
    txt = tmp_path / "corpus.txt"
    txt.write_text("প্রথম অনুচ্ছেদ এখানে লেখা আছে।\n\nদ্বিতীয় অনুচ্ছেদ এখানে লেখা আছে।\n",
                   encoding="utf-8")
    assert len(load_corpus(txt)) == 2
    jsonl = tmp_path / "corpus.jsonl"
    jsonl.write_text(json.dumps({"text": "hello world"}, ensure_ascii=False) + "\n",
                     encoding="utf-8")
    docs = load_corpus(jsonl)
    assert docs[0]["text"] == "hello world" and docs[0]["id"]
