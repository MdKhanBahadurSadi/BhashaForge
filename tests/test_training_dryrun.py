"""Dry-run tests for training stages — no GPU, no torch/trl needed."""

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from training import train_cpt, train_dpo, train_sft
from training.common import build_plan, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_missing_config_falls_back_to_defaults(tmp_path):
    cfg = load_config(tmp_path / "does-not-exist.yaml")
    assert cfg["model"]["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["lora"]["r"] == 16
    assert "built-in defaults" in cfg["_config_source"]


def test_yaml_config_merges_and_aliases_resolve(tmp_path):
    # Mirrors the real configs/default.yaml shape: top-level base_model,
    # qlora section, training.<stage> nested short keys.
    config_file = tmp_path / "default.yaml"
    config_file.write_text(
        "base_model: Qwen/Qwen2.5-1.5B-Instruct\n"
        "qlora:\n  load_in_4bit: true\n"
        "lora:\n  r: 32\n"
        "training:\n"
        "  sft:\n    epochs: 3\n    per_device_batch_size: 4\n"
        "    grad_accum: 8\n    max_length: 2048\n"
        "  dpo:\n    beta: 0.1\n    learning_rate: 0.000005\n",
        encoding="utf-8",
    )
    cfg = load_config(config_file)
    assert cfg["lora"]["r"] == 32
    assert cfg["lora"]["alpha"] == 32  # untouched default survives the merge
    sft_plan = build_plan("sft", cfg)
    assert sft_plan["hyperparameters"]["num_train_epochs"] == 3
    assert sft_plan["hyperparameters"]["per_device_train_batch_size"] == 4
    assert sft_plan["hyperparameters"]["effective_batch_size"] == 32
    assert sft_plan["hyperparameters"]["max_seq_length"] == 2048
    dpo_plan = build_plan("dpo", cfg)
    assert dpo_plan["hyperparameters"]["beta"] == 0.1
    assert dpo_plan["hyperparameters"]["learning_rate"] == 5e-6


def test_all_stage_plans_are_complete_and_honest():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    for stage in ("cpt", "sft", "dpo"):
        plan = build_plan(stage, cfg)
        assert plan["stage"] == stage
        assert plan["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert "Apache-2.0" in plan["license_note"]
        assert plan["dataset"]["path"].endswith(".jsonl")
        assert plan["hyperparameters"]["output_dir"]
        # No fabricated results: the plan must say training has not run.
        assert "no training has been run" in plan["status"]


def test_3b_model_triggers_license_warning(tmp_path):
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(
        "base_model: Qwen/Qwen2.5-3B-Instruct\n", encoding="utf-8"
    )
    plan = build_plan("sft", load_config(config_file))
    assert any("non-commercial" in w for w in plan["warnings"])
    assert "NOT Apache-2.0" in plan["license_note"]


def test_dry_run_mains_print_plan_without_heavy_imports(capsys):
    for module, stage in ((train_cpt, "CPT"), (train_sft, "SFT"), (train_dpo, "DPO")):
        assert module.main(["--config", str(ROOT / "configs" / "default.yaml"),
                            "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert f"{stage} dry-run plan" in out
        assert "Qwen/Qwen2.5-1.5B-Instruct" in out
    # The whole point of lazy imports: dry-run must not pull in the GPU stack.
    for heavy in ("torch", "trl", "transformers", "peft", "datasets"):
        assert heavy not in sys.modules


def test_dry_run_cli_subprocess():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-m", "training.train_sft",
         "--config", "configs/default.yaml", "--dry-run"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "SFT dry-run plan" in result.stdout
    # The JSON half of the output must be machine-readable.
    plan = json.loads(result.stdout.split("--- plan as JSON ---", 1)[1])
    assert plan["stage"] == "sft"
