# Model Card — BhashaForge (Template)

> ⚠️ এটি **template**। আসল training এখনো হয়নি; `TBD` জায়গাগুলো আসল run-এর
> পর measured তথ্য দিয়ে পূরণ হবে। TBD থাকা অবস্থায় কোনো সংখ্যাকে ফলাফল
> হিসেবে উদ্ধৃত করা যাবে না।

## Model Details

- **Model name:** BhashaForge — TBD (version, যেমন `bhashaforge-1.5b-v1`)
- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0)
  - ⚠️ `Qwen/Qwen2.5-3B-Instruct` Apache-2.0 নয় (Qwen Research,
    non-commercial) — base বদলালে এখানে license নতুন করে যাচাই করে লিখতে হবে।
- **Model type:** Decoder-only causal LM, QLoRA-tuned (CPT → SFT → DPO)
- **Parameters:** TBD (base 1.5B; adapter merged কিনা TBD)
- **Context length:** TBD
- **Languages:** বাংলা (primary), Banglish, English (retention মাপা হবে)
- **License:** TBD (base Apache-2.0; training data license অনুযায়ী চূড়ান্ত)
- **Release date:** TBD
- **Repository / weights:** TBD

## Intended Use

- বাংলা instruction-following, সাক্ষ্য (Shakkho)-র local brain, গবেষণা ও
  শিক্ষামূলক ব্যবহার।
- **Out of scope:** চিকিৎসা/আইনি/আর্থিক সিদ্ধান্তে একমাত্র ভরসা হিসেবে
  ব্যবহার; high-stakes ক্ষেত্রে human verification ছাড়া deployment।

## Training Data

- CPT corpus: TBD (উৎস, আকার, license — `dataset_card.md` দেখো)
- SFT dataset: TBD (আকার, উৎস, license)
- DPO preference pairs: সাক্ষ্য verdict থেকে — TBD (সংখ্যা, তৈরির পদ্ধতি)
- Contamination check: TBD (BhashaBench test item training data-তে নেই — পদ্ধতি ও ফলাফল)

## Training Procedure

- CPT: TBD (QLoRA rank/alpha, LR, epochs, batch, GPU, সময়)
- SFT: TBD (HF TRL config, epochs, LR)
- DPO: TBD (beta, pairs, epochs)
- Seed ও config: TBD (`reproducibility.md` checklist অনুযায়ী)
- Compute: TBD (Colab/Kaggle GPU মডেল ও ঘণ্টা)

## Evaluation

> আসল run-এর আগে সবই TBD। Demo app-এ দেখানো সংখ্যা sample — এখানে বসানো যাবে না।

| Benchmark | Base | BhashaForge | নোট |
|---|---|---|---|
| BhashaBench — Grammar | TBD | TBD | |
| BhashaBench — Factuality | TBD | TBD | |
| BhashaBench — Instruction | TBD | TBD | |
| BhashaBench — Banglish | TBD | TBD | |
| BhashaBench — Abstention | TBD | TBD | |
| Forgetting guard (general/English) | TBD | TBD | |
| Bangla MMLU (যদি চালানো হয়) | TBD | TBD | lm-evaluation-harness |

- Evaluation পদ্ধতি: TBD (prompt template, decoding, scoring, human বনাম auto)
- Quantization Pareto: TBD (GGUF level বনাম score/latency/memory — measured)

## Limitations & Bias

- ছোট (1.5B) মডেল — জটিল যুক্তি ও দীর্ঘ context-এ সীমাবদ্ধতা প্রত্যাশিত। TBD (পরীক্ষায় পাওয়া নির্দিষ্ট ব্যর্থতা)
- Training data-র bias: TBD
- Hallucination ঝুঁকি: TBD (abstention training-এর পর মাপা হার)
- Dialect/আঞ্চলিক বাংলা coverage: TBD

## Ethical Considerations

- Preference data সাক্ষ্য verdict থেকে — verdict-এর ভুল alignment-এ ঢুকতে
  পারে; red-team ধাপ ও human spot-check: TBD
- Privacy: local serving-এ ডেটা ডিভাইসেই থাকে — সাক্ষ্য তুলনায় মাপা হবে।

## Citation

TBD
