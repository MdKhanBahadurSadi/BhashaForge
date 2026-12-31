# Benchmark Report — BhashaForge (Template)

> ⚠️ এটি **template**। আসল benchmark run এখনো হয়নি; সব ফলাফলের জায়গায়
> `TBD`। Demo app-এর sample সংখ্যা এখানে বসানো যাবে না — শুধু measured
> ফলাফল, run-এর তারিখ ও config সহ।

- **Report date:** TBD
- **Model:** TBD (নাম, version, checkpoint hash)
- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0)
- **Evaluator:** TBD (script commit / lm-evaluation-harness version)
- **Hardware:** TBD (GPU/CPU, RAM)

## পদ্ধতি (Method)

- Prompt template: TBD (system prompt সহ হুবহু)
- Decoding: TBD (temperature, top-p, max tokens, seed)
- Scoring: TBD (exact match / rule-based / LLM-judge / human — category অনুযায়ী)
- Judge ব্যবহার হলে judge model ও তার bias নোট: TBD
- Contamination check-এর ফলাফল: TBD (`dataset_card.md` ledger-এর লিংক)

## BhashaBench ফলাফল (Before/After)

| Category | Items | Base | BhashaForge | Δ | নোট |
|---|---|---|---|---|---|
| Grammar (ব্যাকরণ) | TBD | TBD | TBD | TBD | |
| Factuality (তথ্য-সঠিকতা) | TBD | TBD | TBD | TBD | |
| Instruction Following (নির্দেশ পালন) | TBD | TBD | TBD | TBD | |
| Banglish Code-Switching | TBD | TBD | TBD | TBD | |
| Abstention (না-জানলে স্বীকার) | TBD | TBD | TBD | TBD | |
| **Overall** | TBD | TBD | TBD | TBD | |

- Per-category উদাহরণ (সফল ও ব্যর্থ দুটোই): TBD
- Statistical note: TBD (confidence interval / পুনরাবৃত্ত run-এর variance)

## Forgetting Guard

বাংলা শিখতে গিয়ে general ক্ষমতা কতটা হারালো:

| পরীক্ষা | Base | BhashaForge | Δ |
|---|---|---|---|
| English/general (TBD কোনটি) | TBD | TBD | TBD |

## বাইরের Benchmark (যদি চালানো হয়)

| Benchmark | পদ্ধতি | Base | BhashaForge |
|---|---|---|---|
| Bangla MMLU | lm-evaluation-harness, TBD shot | TBD | TBD |

## Quantization Pareto (Measured)

| Format | Size (GB) | BhashaBench | Tokens/sec | Peak memory | Hardware |
|---|---|---|---|---|---|
| FP16 | TBD | TBD | TBD | TBD | TBD |
| Q8_0 | TBD | TBD | TBD | TBD | TBD |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD |
| Q4_K_M | TBD | TBD | TBD | TBD | TBD |
| Q3_K_M | TBD | TBD | TBD | TBD | TBD |
| Q2_K | TBD | TBD | TBD | TBD | TBD |

## Tokenizer Audit (Measured)

| Tokenizer | Vocab | Fertility (tokens/word) | Bytes/token | Corpus |
|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD |

(Demo-র fallback sample হিসাব এখানে নয় — আসল tokenizer চালিয়ে মাপা সংখ্যা।)

## সাক্ষ্য End-to-End তুলনা

Gemini বনাম BhashaForge local brain — পদ্ধতি `shakkho_integration.md`-তে।
ফলাফল: TBD (accuracy / খরচ / latency / privacy — কোনো বানানো সংখ্যা নয়)।

## সীমাবদ্ধতা ও ব্যর্থতা

- TBD (কোথায় মডেল এখনো খারাপ, উদাহরণসহ — সৎভাবে)
