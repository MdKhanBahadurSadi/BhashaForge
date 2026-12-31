"""Direct Preference Optimization (DPO) for BhashaForge — QLoRA, beta=0.1.

Uses HF TRL's current API::

    from trl import DPOConfig, DPOTrainer
    trainer = DPOTrainer(model=..., args=DPOConfig(beta=0.1, max_length=...,
                         max_prompt_length=...), train_dataset=...,
                         processing_class=tokenizer, peft_config=lora_config)

Dataset (jsonl) — exactly these three columns are used; extra columns such
as the ``meta`` block written by ``shakkho_bridge.verdict_to_dpo`` are dropped
before training::

    {"prompt": "প্রশ্ন ...", "chosen": "প্রমাণসহ উত্তর ...",
     "rejected": "প্রমাণ ছাড়া অতিরিক্ত আত্মবিশ্বাসী উত্তর ..."}

The intended source of pairs is the closed loop with Shakkho (সাক্ষ্য,
Project 11): its evidence-courtroom verdicts become DPO pairs via
``python -m shakkho_bridge.verdict_to_dpo`` — evidence-grounded / abstaining
answers are *chosen*, ungrounded overconfident assertions are *rejected*.

With ``peft_config`` set and no explicit ``ref_model``, TRL uses the same
model with the adapter disabled as the reference policy — the standard
QLoRA-DPO setup, no second copy of the weights needed.

Usage::

    # Local, no GPU/deps needed — prints the exact plan:
    PYTHONPATH=src python -m training.train_dpo --config configs/default.yaml --dry-run

    # Real run (Colab/Kaggle GPU, after: pip install -r requirements-training.txt):
    PYTHONPATH=src python -m training.train_dpo --config configs/default.yaml

Status: no DPO run has happened yet. This script is ready to run; it does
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

STAGE = "dpo"
REQUIRED_COLUMNS = ("prompt", "chosen", "rejected")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser, STAGE)
    parser.add_argument(
        "--init-adapter", default=None,
        help="SFT LoRA adapter dir to start DPO from (recommended: DPO after "
             "SFT, not from the bare base model)",
    )
    parser.add_argument("--beta", type=float, default=None,
                        help="override DPO beta (default from config, 0.1)")
    return parser.parse_args(argv)


def train(cfg: dict, init_adapter: str | None = None) -> str:
    """Real DPO run. Heavy imports stay inside this function."""
    require_gpu(STAGE)
    from trl import DPOConfig, DPOTrainer

    eff = stage_config(cfg, STAGE)
    tokenizer, model = load_tokenizer_and_model(cfg)
    dataset = load_jsonl_dataset(eff["dataset_path"])
    missing = [c for c in REQUIRED_COLUMNS if c not in dataset.column_names]
    if missing:
        raise ValueError(
            f"DPO dataset is missing columns {missing}; it needs "
            "prompt/chosen/rejected (see shakkho_bridge.verdict_to_dpo)."
        )
    # Drop meta/extra columns so DPOTrainer sees exactly the pair schema.
    dataset = dataset.select_columns(list(REQUIRED_COLUMNS))

    peft_config = build_lora_config(cfg)
    if init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        peft_config = None
        print(f"[dpo] continuing from SFT adapter: {init_adapter}")

    dpo_args = DPOConfig(**filter_kwargs(DPOConfig, {
        "output_dir": eff["output_dir"],
        "beta": eff.get("beta", 0.1),
        "max_length": eff.get("max_length", 1024),
        "max_prompt_length": eff.get("max_prompt_length", 512),
        "per_device_train_batch_size": eff["per_device_train_batch_size"],
        "gradient_accumulation_steps": eff["gradient_accumulation_steps"],
        "learning_rate": eff["learning_rate"],
        "num_train_epochs": eff["num_train_epochs"],
        "logging_steps": eff["logging_steps"],
        "save_strategy": eff["save_strategy"],
        "bf16": eff["bf16"],
        "seed": eff["seed"],
        "report_to": eff["report_to"],
    }))
    trainer = DPOTrainer(**trainer_kwargs(
        DPOTrainer,
        model=model,
        args=dpo_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    ))
    trainer.train()
    trainer.save_model(eff["output_dir"])
    tokenizer.save_pretrained(eff["output_dir"])
    print(f"[dpo] LoRA adapter saved to {eff['output_dir']}")
    return eff["output_dir"]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(args.config), STAGE, args)
    if args.beta is not None:
        cfg[STAGE]["beta"] = args.beta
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
