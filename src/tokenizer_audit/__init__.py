"""Tokenizer audit: how expensive is Bangla vs English per token?

Import audit helpers from ``tokenizer_audit.audit`` directly (kept out
of this module so ``python -m tokenizer_audit.audit`` runs cleanly).
"""

from .sample_texts import SAMPLE_PAIRS

__all__ = ["SAMPLE_PAIRS"]
