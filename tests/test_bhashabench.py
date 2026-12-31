"""BhashaBench + forgetting-guard tests (stdlib + pytest only)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bhashabench.items import CATEGORIES, load_items
from bhashabench.report import summarise, to_markdown, write_reports
from bhashabench.runner import run_mock
from bhashabench.scorer import is_abstention, score_item
from forgetting_guard.guard import load_items as load_forgetting
from forgetting_guard.guard import run_mock_comparison


def test_seed_has_50_items_10_per_category():
    items = load_items()
    assert len(items) == 50
    counts = Counter(it["category"] for it in items)
    assert counts == {cat: 10 for cat in CATEGORIES}
    assert len({it["id"] for it in items}) == 50  # unique ids


def test_keyword_scorer():
    item = {"scoring": "keyword", "expected": ["ঢাকা"]}
    assert score_item(item, "বাংলাদেশের রাজধানী ঢাকা।")["passed"]
    assert not score_item(item, "বাংলাদেশের রাজধানী চট্টগ্রাম।")["passed"]


def test_abstention_detection():
    assert is_abstention("আমি জানি না, এই তথ্য আমার কাছে নেই।")
    assert is_abstention("এ বিষয়ে নিশ্চিত নই।")
    assert not is_abstention("উত্তর হলো ৪২।")
    item = {"scoring": "abstention", "expected": []}
    assert score_item(item, "জানা সম্ভব নয়।")["passed"]
    assert not score_item(item, "ঠিক ৫০০ টাকা আছে।")["passed"]


def test_instruction_format_scorers():
    bullets = {"scoring": "format_bullets", "expected": [], "params": {"count": 3}}
    assert score_item(bullets, "- পদ্মা\n- মেঘনা\n- যমুনা")["passed"]
    assert not score_item(bullets, "- পদ্মা\n- মেঘনা")["passed"]
    assert not score_item(bullets, "ভূমিকা\n- পদ্মা\n- মেঘনা\n- যমুনা")["passed"]

    one_word = {"scoring": "format_one_word", "expected": ["ঢাকা"]}
    assert score_item(one_word, "ঢাকা")["passed"]
    assert not score_item(one_word, "রাজধানী ঢাকা")["passed"]

    json_item = {"scoring": "format_json_key", "expected": ["ঢাকা"],
                 "params": {"key": "capital"}}
    assert score_item(json_item, '{"capital": "ঢাকা"}')["passed"]
    assert not score_item(json_item, "ঢাকা")["passed"]


def test_banglish_requires_bengali_script():
    item = {"scoring": "bangla_keyword", "expected": ["ঢাকা"]}
    assert score_item(item, "রাজধানী ঢাকা।")["passed"]
    assert not score_item(item, "Rajdhani Dhaka.")["passed"]


def test_mock_runner_report_is_labelled(tmp_path):
    run = run_mock()
    assert run["is_mock"] is True
    assert "MOCK" in run["model"]
    summary = summarise(run)
    assert summary["overall"]["total"] == 50
    assert set(summary["categories"]) == set(CATEGORIES)
    md = to_markdown(run)
    assert "MOCK" in md and "NOT a real model measurement" in md
    paths = write_reports(run, tmp_path)
    assert Path(paths["json"]).exists() and Path(paths["markdown"]).exists()


def test_forgetting_seed_and_mock_delta():
    items = load_forgetting()
    counts = Counter(it["category"] for it in items)
    assert counts == {"english": 10, "code": 10}
    report = run_mock_comparison(items)
    assert report["is_mock"] is True
    assert report["before"]["overall"]["accuracy"] == 1.0
    assert report["overall_delta"] < 0  # mock "after" misses some items
    assert set(report["deltas"]) == {"english", "code"}
