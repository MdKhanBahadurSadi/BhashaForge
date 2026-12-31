"""Shared helpers for BhashaForge training stages (CPT / SFT / DPO).

Design rules
------------
* Nothing heavy is imported at module level. ``torch`` / ``transformers`` /
  ``trl`` / ``peft`` / ``datasets`` are imported lazily inside functions, so
  ``--dry-run`` works on any machine (including Sadi's PC, which has no CUDA
  GPU) with only the standard library + PyYAML installed.
* Config comes from ``configs/default.yaml`` when present; anything missing
  falls back to :data:`DEFAULT_CONFIG` below. The yaml file is owned by the
  config/docs part of the project — this module only *reads* it and tolerates
  a few alternative key spellings.
* No training has happened yet. A dry-run prints the exact plan that a real
  Colab/Kaggle GPU run would execute; it never invents metrics.

Expected config shape (all keys optional)::

    model:
      base_model: Qwen/Qwen2.5-1.5B-Instruct   # Apache-2.0
      load_in_4bit: true
      attn_implementation: sdpa                # or flash_attention_2 on GPU
    lora:
      r: 16
      alpha: 32
      dropout: 0.05
      target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
    training:
      output_dir: outputs/bhashaforge
      per_device_train_batch_size: 2
      gradient_accumulation_steps: 8
      learning_rate: 2.0e-4
      num_train_epochs: 1
      max_seq_length: 1024
      logging_steps: 10
      save_strategy: epoch
      bf16: true
      seed: 42
      report_to: none
    cpt:  {dataset_path: data/cpt.jsonl,  output_dir: outputs/cpt,  learning_rate: 1.0e-4}
    sft:  {dataset_path: data/sft.jsonl,  output_dir: outputs/sft}
    dpo:  {dataset_path: data/dpo.jsonl,  output_dir: outputs/dpo, beta: 0.1,
           max_length: 1024, max_prompt_length: 512, learning_rate: 5.0e-6}
    data: {cpt_path: ..., sft_path: ..., dpo_path: ...}   # alternative spelling
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
from pathlib import Path
from typing import Any

# Qwen2.5-1.5B-Instruct is Apache-2.0. Qwen2.5-3B-Instruct is NOT — it ships
# under the Qwen Research licence (non-commercial). Keep the default on 1.5B.
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "base_model": DEFAULT_BASE_MODEL,
        "load_in_4bit": True,
        "attn_implementation": "sdpa",
        "trust_remote_code": False,
    },
    "lora": {
        "r": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "task_type": "CAUSAL_LM",
    },
    "training": {
        "output_dir": "outputs/bhashaforge",
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2.0e-4,
        "num_train_epochs": 1,
        "max_seq_length": 1024,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "bf16": True,
        "seed": 42,
        "report_to": "none",
    },
    "cpt": {
        "dataset_path": "data/cpt.jsonl",
        "output_dir": "outputs/cpt",
        "learning_rate": 1.0e-4,
        "num_train_epochs": 1,
    },
    "sft": {
        "dataset_path": "data/sft.jsonl",
        "output_dir": "outputs/sft",
        "learning_rate": 2.0e-4,
        "num_train_epochs": 2,
    },
    "dpo": {
        "dataset_path": "data/dpo.jsonl",
        "output_dir": "outputs/dpo",
        "learning_rate": 5.0e-6,
        "num_train_epochs": 1,
        "beta": 0.1,
        "max_length": 1024,
        "max_prompt_length": 512,
    },
}

STAGES = ("cpt", "sft", "dpo")

_STAGE_DESCRIPTIONS = {
    "cpt": "Continued pretraining on plain Bangla text (SFTTrainer, "
           "dataset_text_field='text', LoRA). Teaches language/domain, not chat.",
    "sft": "Supervised fine-tuning on Bangla instruction data (TRL SFTTrainer, "
           "QLoRA). Dataset rows: {'messages': [...]} or {'text': '...'}.",
    "dpo": "Direct Preference Optimization on prompt/chosen/rejected pairs "
           "(TRL DPOTrainer, beta=0.1). Pairs can come from Shakkho verdicts "
           "via shakkho_bridge.verdict_to_dpo.",
}


# --------------------------------------------------------------------------
# Config loading
# --------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged


_STAGE_KEY_ALIASES = {
    "epochs": "num_train_epochs",
    "per_device_batch_size": "per_device_train_batch_size",
    "batch_size": "per_device_train_batch_size",
    "grad_accum": "gradient_accumulation_steps",
    "gradient_accumulation": "gradient_accumulation_steps",
    "lr": "learning_rate",
}


def _normalise_aliases(cfg: dict) -> dict:
    """Accept the key spellings used by the project's configs/default.yaml.

    That file uses top-level ``base_model``, a ``qlora:`` section, and
    per-stage settings nested as ``training: {cpt: {...}, sft: {...},
    dpo: {...}}`` with short keys (``epochs``, ``grad_accum``, ...).
    Everything is folded into the canonical shape documented above.
    """
    model = cfg.setdefault("model", {})
    for alias in ("name", "model_id", "model_name", "id"):
        if alias in model and model.get("base_model") == DEFAULT_BASE_MODEL:
            model["base_model"] = model[alias]
    if "base_model" in cfg and isinstance(cfg["base_model"], str):
        model["base_model"] = cfg["base_model"]
    qlora = cfg.get("qlora") or {}
    if "load_in_4bit" in qlora:
        model["load_in_4bit"] = qlora["load_in_4bit"]

    training = cfg.setdefault("training", {})
    if isinstance(cfg.get("seed"), int):
        training["seed"] = cfg["seed"]
    for stage in STAGES:
        nested = training.pop(stage, None)
        if isinstance(nested, dict):
            for key, value in nested.items():
                canonical = _STAGE_KEY_ALIASES.get(key, key)
                cfg[stage][canonical] = value
                if key == "max_length":
                    cfg[stage]["max_seq_length"] = value
    data = cfg.get("data") or {}
    for stage in STAGES:
        for alias in (f"{stage}_path", f"{stage}_dataset", f"{stage}_file"):
            if alias in data:
                cfg[stage]["dataset_path"] = data[alias]
        stage_cfg = cfg.get(stage) or {}
        for alias in ("dataset", "data_path", "input_path", "path"):
            if alias in stage_cfg:
                stage_cfg["dataset_path"] = stage_cfg[alias]
    # max_length vs max_seq_length spelling, either direction.
    if "max_length" in training and "max_seq_length" not in training:
        training["max_seq_length"] = training["max_length"]
    return cfg


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load ``configs/default.yaml`` (or ``path``) merged over the defaults.

    A missing file is not an error — built-in defaults are returned and the
    returned dict records where the config came from under ``_config_source``.
    """
    cfg_path = Path(path) if path else Path("configs/default.yaml")
    user_cfg: dict[str, Any] = {}
    source = "built-in defaults (no config file found)"
    if cfg_path.is_file():
        try:
            import yaml  # PyYAML; only needed when a yaml file exists.
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                f"{cfg_path} exists but PyYAML is not installed. "
                "Install it with: pip install pyyaml"
            ) from exc
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{cfg_path}: top level must be a mapping, got {type(loaded).__name__}")
        user_cfg = loaded
        source = str(cfg_path)
    cfg = _normalise_aliases(_deep_merge(DEFAULT_CONFIG, user_cfg))
    cfg["_config_source"] = source
    return cfg


def base_model(cfg: dict) -> str:
    return str(cfg.get("model", {}).get("base_model") or DEFAULT_BASE_MODEL)


def stage_config(cfg: dict, stage: str) -> dict[str, Any]:
    """Effective settings for one stage: training defaults + stage overrides."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    effective = dict(cfg.get("training", {}))
    effective.update(cfg.get(stage, {}))
    return effective


def license_note(model_id: str) -> str:
    if "Qwen2.5-3B" in model_id:
        return ("WARNING: Qwen2.5-3B-Instruct is under the Qwen Research licence "
                "(non-commercial), NOT Apache-2.0. Do not use it for a public/"
                "commercial release; Qwen2.5-1.5B-Instruct is Apache-2.0.")
    if "Qwen2.5-1.5B" in model_id:
        return "Qwen2.5-1.5B-Instruct is Apache-2.0 — safe for public release."
    return f"Check the licence of {model_id} before publishing any weights."


# --------------------------------------------------------------------------
# Dry-run plan (no heavy imports)
# --------------------------------------------------------------------------

def build_plan(stage: str, cfg: dict) -> dict[str, Any]:
    """Describe exactly what a real run of ``stage`` would do. Pure function."""
    eff = stage_config(cfg, stage)
    model_id = base_model(cfg)
    dataset_path = eff.get("dataset_path", "")
    warnings: list[str] = []
    if "Qwen2.5-3B" in model_id:
        warnings.append(license_note(model_id))
    if dataset_path and not Path(dataset_path).is_file():
        warnings.append(
            f"dataset not found at {dataset_path!r} — expected on the GPU "
            "machine (Colab/Kaggle upload); a real run would fail until it exists."
        )

    plan: dict[str, Any] = {
        "stage": stage,
        "description": _STAGE_DESCRIPTIONS[stage],
        "config_source": cfg.get("_config_source", "built-in defaults"),
        "base_model": model_id,
        "license_note": license_note(model_id),
        "quantization": (
            "QLoRA 4-bit NF4 (bitsandbytes, double quant, bf16 compute)"
            if cfg.get("model", {}).get("load_in_4bit", True)
            else "none (full-precision LoRA)"
        ),
        "lora": {
            "r": cfg["lora"]["r"],
            "alpha": cfg["lora"]["alpha"],
            "dropout": cfg["lora"]["dropout"],
            "target_modules": list(cfg["lora"]["target_modules"]),
        },
        "dataset": {
            "path": dataset_path,
            "exists_locally": bool(dataset_path) and Path(dataset_path).is_file(),
            "format": {
                "cpt": "jsonl, one {'text': '...'} row per document/chunk",
                "sft": "jsonl, {'messages': [{'role': 'user', ...}, "
                       "{'role': 'assistant', ...}]} (or {'text': '...'})",
                "dpo": "jsonl, {'prompt': ..., 'chosen': ..., 'rejected': ...}",
            }[stage],
        },
        "hyperparameters": {
            "output_dir": eff.get("output_dir"),
            "per_device_train_batch_size": eff.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": eff.get("gradient_accumulation_steps"),
            "effective_batch_size": (
                int(eff.get("per_device_train_batch_size", 1))
                * int(eff.get("gradient_accumulation_steps", 1))
            ),
            "learning_rate": eff.get("learning_rate"),
            "num_train_epochs": eff.get("num_train_epochs"),
            "max_seq_length": eff.get("max_seq_length"),
            "logging_steps": eff.get("logging_steps"),
            "save_strategy": eff.get("save_strategy"),
            "bf16": eff.get("bf16"),
            "seed": eff.get("seed"),
        },
        "trainer": {
            "cpt": "trl.SFTTrainer with SFTConfig(dataset_text_field='text')",
            "sft": "trl.SFTTrainer with SFTConfig(...)",
            "dpo": "trl.DPOTrainer with DPOConfig(beta=..., max_length=..., "
                   "max_prompt_length=...)",
        }[stage],
        "runs_on": "Colab/Kaggle GPU (no CUDA GPU is assumed on the local PC)",
        "status": "PLAN ONLY — no training has been run yet; no metrics exist.",
        "warnings": warnings,
    }
    if stage == "dpo":
        plan["hyperparameters"].update({
            "beta": eff.get("beta", 0.1),
            "max_length": eff.get("max_length", 1024),
            "max_prompt_length": eff.get("max_prompt_length", 512),
        })
    return plan


def print_plan(plan: dict[str, Any]) -> None:
    print(f"=== BhashaForge {plan['stage'].upper()} dry-run plan ===")
    print(plan["description"])
    print(f"config source : {plan['config_source']}")
    print(f"base model    : {plan['base_model']}")
    print(f"licence       : {plan['license_note']}")
    print(f"quantization  : {plan['quantization']}")
    print(f"LoRA          : r={plan['lora']['r']} alpha={plan['lora']['alpha']} "
          f"dropout={plan['lora']['dropout']} targets={','.join(plan['lora']['target_modules'])}")
    print(f"dataset       : {plan['dataset']['path']} "
          f"(exists locally: {plan['dataset']['exists_locally']})")
    print(f"dataset format: {plan['dataset']['format']}")
    print(f"trainer       : {plan['trainer']}")
    print("hyperparameters:")
    for key, value in plan["hyperparameters"].items():
        print(f"  {key}: {value}")
    print(f"runs on       : {plan['runs_on']}")
    print(f"status        : {plan['status']}")
    for warning in plan["warnings"]:
        print(f"WARNING: {warning}")
    print("\n--- plan as JSON ---")
    print(json.dumps(plan, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------
# CLI helpers
# --------------------------------------------------------------------------

def add_common_args(parser: argparse.ArgumentParser, stage: str) -> None:
    parser.add_argument(
        "--config", default="configs/default.yaml",
        help="path to YAML config (missing file = built-in defaults)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the training plan and exit; imports no torch/trl and "
             "needs no GPU or dataset",
    )
    parser.add_argument("--dataset", default=None,
                        help=f"override the {stage} dataset jsonl path")
    parser.add_argument("--output-dir", default=None,
                        help="override the output/checkpoint directory")
    parser.add_argument("--base-model", default=None,
                        help="override the base model id (check its licence!)")


def apply_cli_overrides(cfg: dict, stage: str, args: argparse.Namespace) -> dict:
    if getattr(args, "dataset", None):
        cfg[stage]["dataset_path"] = args.dataset
    if getattr(args, "output_dir", None):
        cfg[stage]["output_dir"] = args.output_dir
    if getattr(args, "base_model", None):
        cfg["model"]["base_model"] = args.base_model
    return cfg


# --------------------------------------------------------------------------
# Heavy builders — lazy imports, real GPU runs only
# --------------------------------------------------------------------------

def build_bnb_config(cfg: dict):
    """4-bit NF4 BitsAndBytesConfig for QLoRA (lazy transformers import)."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def build_lora_config(cfg: dict):
    """PEFT LoraConfig from the ``lora:`` section (lazy peft import)."""
    from peft import LoraConfig

    lora = cfg["lora"]
    return LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        task_type=lora.get("task_type", "CAUSAL_LM"),
        bias="none",
    )


def load_tokenizer_and_model(cfg: dict, model_id: str | None = None):
    """Load tokenizer + (4-bit) causal LM. Real runs only — needs a GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = model_id or base_model(cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=bool(cfg["model"].get("trust_remote_code", False))
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict[str, Any] = {
        "attn_implementation": cfg["model"].get("attn_implementation", "sdpa"),
        "trust_remote_code": bool(cfg["model"].get("trust_remote_code", False)),
    }
    if cfg["model"].get("load_in_4bit", True):
        kwargs["quantization_config"] = build_bnb_config(cfg)
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    return tokenizer, model


def load_jsonl_dataset(path: str):
    """Load a .jsonl file as a HF datasets.Dataset (lazy import)."""
    from datasets import load_dataset

    if not Path(path).is_file():
        raise FileNotFoundError(
            f"dataset not found: {path}. Upload/prepare it first "
            "(see notebooks/bhashaforge_colab.ipynb, data section)."
        )
    return load_dataset("json", data_files=path, split="train")


def filter_kwargs(cls, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs ``cls`` accepts.

    TRL renamed some config fields across versions (e.g. SFTConfig
    ``max_seq_length`` -> ``max_length``); filtering by signature keeps the
    same script working on the Colab/Kaggle TRL version of the day.
    """
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def trainer_kwargs(trainer_cls, *, model, args, train_dataset, tokenizer, peft_config):
    """Build SFTTrainer/DPOTrainer kwargs across TRL versions.

    Current TRL: ``processing_class=tokenizer``. Older TRL used
    ``tokenizer=tokenizer``.
    """
    params = inspect.signature(trainer_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
    }
    if "processing_class" in params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:  # pragma: no cover - old TRL only
        kwargs["tokenizer"] = tokenizer
    return kwargs


def require_gpu(stage: str) -> None:
    """Fail early with a clear message when a real run has no CUDA GPU."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            f"[{stage}] No CUDA GPU detected. BhashaForge training is designed "
            "for Colab/Kaggle GPUs — use --dry-run locally, or open "
            "notebooks/bhashaforge_colab.ipynb on Colab/Kaggle."
        )
