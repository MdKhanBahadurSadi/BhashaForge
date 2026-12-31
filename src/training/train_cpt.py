"""Continued pretraining (CPT) for BhashaForge — plain Bangla text, LoRA.

CPT teaches the base model Bangla language/domain before instruction tuning.
It reuses TRL's SFTTrainer with ``dataset_text_field="text"``: every dataset
row is one plain-text document/chunk, no chat template involved.

Dataset (jsonl), e.g. chunks of the BornoBoonon Bangla Wikipedia corpus::

    {"text": "বাংলা উইকিপিডিয়ার একটি অনুচ্ছেদ ..."}
    {"text": "আরেকটি দলিল ..."}

Usage::

    # Local, no GPU/deps needed — prints the exact plan:
    PYTHONPATH=src python -m training.train_cpt --config configs/default.yaml --dry-run

    # Real run (Colab/Kaggle GPU, after: pip install -r requirements-training.txt):
    PYTHONPATH=src python -m training.train_cpt --config configs/default.yaml

Status: no CPT run has happened yet. This script is ready to run; it does
not contain or claim any training results.
"""

from __future__ import annotations

import argparse

from training.common import (
    add_common_args,
    apply_cli_overrides,
    build_lora_config,
    build_plan,
    filter_kwargs,
    load_config,
    load_jsonl_dataset,
    load_tokenizer_and_model,
    print_plan,
    require_gpu,
    stage_config,
    trainer_kwargs,
)

STAGE = "cpt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser, STAGE)
    return parser.parse_args(argv)


def train(cfg: dict) -> str:
    """Real CPT run. Heavy imports stay inside this function."""
    require_gpu(STAGE)
    from trl import SFTConfig, SFTTrainer

    eff = stage_config(cfg, STAGE)
    tokenizer, model = load_tokenizer_and_model(cfg)
    dataset = load_jsonl_dataset(eff["dataset_path"])
    if "text" not in dataset.column_names:
        raise ValueError(
            f"CPT dataset must have a 'text' column, got {dataset.column_names}. "
            "Each jsonl row should be {\"text\": \"...\"}."
        )

    sft_args = SFTConfig(**filter_kwargs(SFTConfig, {
        "output_dir": eff["output_dir"],
        "dataset_text_field": "text",
        "max_length": eff.get("max_seq_length", 1024),
        "max_seq_length": eff.get("max_seq_length", 1024),  # older TRL spelling
        "per_device_train_batch_size": eff["per_device_train_batch_size"],
        "gradient_accumulation_steps": eff["gradient_accumulation_steps"],
        "learning_rate": eff["learning_rate"],
        "num_train_epochs": eff["num_train_epochs"],
        "logging_steps": eff["logging_steps"],
        "save_strategy": eff["save_strategy"],
        "bf16": eff["bf16"],
        "seed": eff["seed"],
        "report_to": eff["report_to"],
        "packing": False,
    }))
    trainer = SFTTrainer(**trainer_kwargs(
        SFTTrainer,
        model=model,
        args=sft_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=build_lora_config(cfg),
    ))
    trainer.train()
    trainer.save_model(eff["output_dir"])
    tokenizer.save_pretrained(eff["output_dir"])
    print(f"[cpt] LoRA adapter saved to {eff['output_dir']}")
    return eff["output_dir"]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(args.config), STAGE, args)
    if args.dry_run:
        print_plan(build_plan(STAGE, cfg))
        return 0
    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
