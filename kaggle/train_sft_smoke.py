# BhashaForge — Kaggle QLoRA SFT smoke run (Project 12/12)
# Base: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0). Smoke subset only:
# 500 SFT rows, 1 epoch — pipeline যাচাই, আসল ফলাফল নয়।
import glob
import json
import os
import subprocess
import sys
import time

print("=== BhashaForge SFT smoke ===", flush=True)
t0 = time.time()

import torch  # noqa: E402
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU",
      flush=True)
assert torch.cuda.is_available(), \
    "GPU পাওয়া যায়নি — Kaggle phone verification লাগতে পারে (Settings > Phone verification)"

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "trl>=0.11", "peft>=0.12", "bitsandbytes>=0.43",
                "transformers>=4.44", "datasets>=2.20", "accelerate>=0.33"],
               check=False)
print("pip install done", round(time.time() - t0), "s", flush=True)

from datasets import load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
import trl, transformers, peft  # noqa: E402
print("trl", trl.__version__, "transformers", transformers.__version__,
      "peft", peft.__version__, flush=True)

candidates = glob.glob("/kaggle/input/**/sft.jsonl", recursive=True)
print("sft candidates:", candidates, flush=True)
assert candidates, "sft.jsonl পাওয়া যায়নি /kaggle/input-এ"
ds = load_dataset("json", data_files=candidates[0], split="train")
print("sft rows total:", len(ds), flush=True)
SMOKE_ROWS = 500
ds = ds.shuffle(seed=42).select(range(min(SMOKE_ROWS, len(ds))))
print("smoke rows:", len(ds), flush=True)

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(BASE)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)  # T4: no bf16
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto",
    attn_implementation="sdpa")
model.config.use_cache = False
print("model loaded", round(time.time() - t0), "s", flush=True)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM", bias="none")

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(output_dir="/kaggle/working/sft-smoke",
                   max_length=512,
                   per_device_train_batch_size=4,
                   gradient_accumulation_steps=4,
                   learning_rate=2e-4, num_train_epochs=1,
                   logging_steps=5, save_strategy="no",
                   fp16=True, seed=42, report_to="none"),
    train_dataset=ds,
    processing_class=tokenizer,
    peft_config=lora,
)
result = trainer.train()
print("TRAIN DONE", result.metrics, flush=True)

adapter_dir = "/kaggle/working/bhashaforge-sft-smoke-adapter"
trainer.model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print("adapter saved to", adapter_dir, os.listdir(adapter_dir), flush=True)

PROMPTS = [
    "বাংলাদেশের রাজধানী কোথায়? এক বাক্যে উত্তর দাও।",
    "পদ্মা নদী সম্পর্কে দুই লাইনে লেখো।",
    "amar laptop ta khub slow hoye geche, ki korbo?",
]
samples = []
model.config.use_cache = True
for p in PROMPTS:
    msgs = [{"role": "user", "content": p}]
    ids = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=120, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    text = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    samples.append({"prompt": p, "response": text})
    print("PROMPT:", p, flush=True)
    print("RESPONSE:", text, flush=True)

summary = {
    "run": "sft-smoke", "base_model": BASE, "rows": len(ds),
    "epochs": 1, "max_length": 512,
    "train_metrics": {k: float(v) for k, v in result.metrics.items()
                      if isinstance(v, (int, float))},
    "gpu": torch.cuda.get_device_name(0),
    "elapsed_seconds": round(time.time() - t0),
    "samples": samples,
    "note": "SMOKE RUN — pipeline verification only, not a benchmark result",
}
with open("/kaggle/working/smoke_result.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)
print("SMOKE_RESULT_JSON written", flush=True)
print(json.dumps(summary, ensure_ascii=False)[:3000], flush=True)
