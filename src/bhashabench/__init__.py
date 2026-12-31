"""BhashaBench — small Bengali evaluation seed set for BhashaForge.

Categories: grammar, factuality, instruction_following, banglish,
abstention. See ``data/bhashabench_seed.jsonl`` for the seed items and
``lm_eval_guide.md`` for running larger public Bangla benchmarks with
lm-evaluation-harness.
"""
from .items import CATEGORIES, load_items
from .scorer import is_abstention, score_item

__all__ = ["CATEGORIES", "load_items", "is_abstention", "score_item"]
