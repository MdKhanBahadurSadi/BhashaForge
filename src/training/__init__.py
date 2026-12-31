"""BhashaForge training stages: CPT -> SFT -> DPO (QLoRA, HF TRL).

Importing this package is cheap: heavy libraries (torch/trl/transformers/
peft/datasets) are only imported inside the ``train()`` functions, so
``--dry-run`` works anywhere. See ``training.common`` for config handling.
"""

from training.common import DEFAULT_BASE_MODEL, build_plan, load_config

__all__ = ["DEFAULT_BASE_MODEL", "build_plan", "load_config"]
