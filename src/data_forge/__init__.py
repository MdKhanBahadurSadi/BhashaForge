"""Data Forge — corpus preparation for BhashaForge.

Pipeline stages: quality filter -> PII scrub -> dedup -> contamination
check against benchmark items, with a license ledger recording where
every source came from and under what licence.
"""

from .contamination import contamination_report
from .dedup import deduplicate, exact_hash, jaccard, normalize_text
from .license_ledger import LedgerEntry, LicenseLedger
from .pii import find_pii, scrub_pii
from .quality import quality_report, script_ratios

__all__ = [
    "LedgerEntry",
    "LicenseLedger",
    "contamination_report",
    "deduplicate",
    "exact_hash",
    "find_pii",
    "jaccard",
    "normalize_text",
    "quality_report",
    "script_ratios",
    "scrub_pii",
]
