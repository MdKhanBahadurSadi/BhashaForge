"""Supervised fine-tuning (SFT) for BhashaForge — Bangla instructions, QLoRA.

Uses HF TRL's current API::

    from trl import SFTConfig, SFTTrainer
    trainer = SFTTrainer(model=..., args=SFTConfig(...), train_dataset=...,
                         processing_class=tokenizer, peft_config=lora_config)

Dataset (jsonl). Preferred conversational format — TRL applies the model's
chat template automatically::

    {"messages": [{"role": "user", "content": "বাংলাদেশের রাজধানী কোথায়?"},
                  {"role": "assistant", "content": "বাংলাদেশের রাজধানী ঢাকা।"}]}

Plain ``{"text": "..."}`` rows (already chat-templated) also work.

Usage::

    # Local, no GPU/deps needed — prints the exact plan:
    PYTHONPATH=src python -m training.train_sft --config configs/default.yaml --dry-run

    # Real run (Colab/Kaggle GPU, after: pip install -r requirements-training.txt):
    PYTHONPATH=src python -m training.train_sft --config configs/default.yaml

Base model: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0). Do NOT silently swap in
Qwen2.5-3B-Instruct — that one is Qwen Research licence, non-commercial.

Status: no SFT run has happened yet. This script is ready to run; it does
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

STAGE = "sft"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser, STAGE)
    parser.add_argument(
        "--init-adapter", default=None,
        help="optional CPT LoRA adapter dir to start from instead of the bare "
             "base model (path on the GPU machine)",
    )
    return parser.parse_args(argv)


def train(cfg: dict, init_adapter: str | None = None) -> str:
    """Real SFT run. Heavy imports stay inside this function."""
    require_gpu(STAGE)
    from trl import SFTConfig, SFTTrainer

    eff = stage_config(cfg, STAGE)
    tokenizer, model = load_tokenizer_and_model(cfg)
    dataset = load_jsonl_dataset(eff["dataset_path"])
    if not ({"messages", "text"} & set(dataset.column_names)):
        raise ValueError(
            "SFT dataset needs a 'messages' column (preferred) or a 'text' "
            f"column, got {dataset.column_names}."
        )

    peft_config = build_lora_config(cfg)
    if init_adapter:
        # Continue from the CPT adapter instead of a fresh LoRA. SFTTrainer
        # then must not also receive peft_config, or it would wrap twice.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        peft_config = None
        print(f"[sft] continuing from CPT adapter: {init_adapter}")

    sft_args = SFTConfig(**filter_kwargs(SFTConfig, {
        "output_dir": eff["output_dir"],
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
        peft_config=peft_config,
    ))
    trainer.train()
    trainer.save_model(eff["output_dir"])
    tokenizer.save_pretrained(eff["output_dir"])
    print(f"[sft] LoRA adapter saved to {eff['output_dir']}")
    return eff["output_dir"]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(args.config), STAGE, args)
    if args.dry_run:
        plan = build_plan(STAGE, cfg)
        if args.init_adapter:
            plan["init_adapter"] = args.init_adapter
        print_plan(plan)
        return 0
    train(cfg, init_adapter=args.init_adapter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
