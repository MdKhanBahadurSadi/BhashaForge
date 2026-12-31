# Dataset Card — BhashaForge Training Data

> Colab smoke run + প্রথম আসল run-এর **training data pack তৈরি**
> (2026-12-30)। প্রতিটা ফাইলের পাশে `<file>.report.json` আছে — row সংখ্যা,
> বাদ পড়ার হিসাব সব সেখানে। যেখানে **seed** লেখা, সেটা seed-ই; বড়
> dataset বলে চালানো যাবে না। License ledger ছাড়া কোনো source
> training-এ যাবে না।

## Datasets Overview

| ধাপ | ফাইল | Row | আকার | License | অবস্থা |
|---|---|---|---|---|---|
| CPT | `data/cpt.jsonl` | 3,706 chunk | 26.2 MB | CC BY-SA (Bengali Wikipedia) | ✅ তৈরি (cap করা subset) |
| SFT | `data/sft.jsonl` | 8,000 | 23.7 MB | MIT (Bangla-Instruct) | ✅ তৈরি (subset) |
| SFT (Max) | `data/sft_max.jsonl` | 24,000 | 67 MB | MIT (Bangla-Instruct) | ✅ তৈরি (2026-12-31) |
| SFT (Strong) | `data/sft_strong.jsonl` | 16,000 | 45 MB (.gz 8.4 MB) | MIT (Bangla-Instruct) | ✅ তৈরি (2026-12-31) |
| DPO | `data/dpo.jsonl` | 44 pair | 0.04 MB | নিজস্ব seed | 🟡 **seed** — আসল verdict pair জমানো বাকি |
| Eval | `data/bhashabench_seed.jsonl` | 50 item | — | নিজস্ব | কাঠামো তৈরি, run বাকি |

## CPT Corpus (`data/cpt.jsonl`)

- **উৎস:** Bengali Wikipedia dump, BornoBoonon pipeline দিয়ে পরিষ্কার করা
  (dump 555 MB → cleaned 1.45 GB / 183,273 articles → capped 180 MB sample;
  train 19,409 docs)। এই pack এসেছে `train.txt` (155 MB) থেকে।
- **তৈরির script:** `src/data_forge/build_cpt.py` — paragraph জোড়া দিয়ে
  ~3,000 character-এর chunk (1024 token-এর character-ভিত্তিক approximation;
  trainer বেশি লম্বা হলে truncate করে), তারপর Data Forge: quality filter
  (min 200 char, Bengali ratio ≥ 0.5, repetition ≤ 0.92 — chunk আকারে
  স্বাভাবিক বাংলা গদ্যের repetition 0.61–0.89 মাপা হয়েছে, তাই sample
  default 0.6 এখানে চলবে না), PII scrub, exact + near dedup (bottom-k
  sketch), BhashaBench contamination check (8-gram; শুধু ≥8 শব্দের prompt,
  ছোট prompt-এ n-gram ছোট হয়ে 1,499টা ভুয়া flag এসেছিল বলে)।
- **হিসাব (report.json):** 23,152 chunk → quality বাদ 141, exact dup 6,
  near dup 5, contamination বাদ 298, PII scrub (nid_like 165, email 3) →
  পরিষ্কার 22,702 chunk; seed 42 shuffle করে 25 MB cap-এ **3,706 row**
  লেখা হয়েছে (Colab upload-যোগ্য আকার)।
- **Full version:** `--full` flag দিয়ে সব 22,702 chunk (~160 MB) বানানো
  যায় বড় run-এর জন্য; সেটা Colab-এ হাতে upload না করে Drive-এ রাখতে হবে।
- **License:** Wikipedia content **CC BY-SA**। Derivative data/model
  বিতরণে attribution ও share-alike শর্ত প্রযোজ্য হতে পারে — public release-এর
  আগে শর্ত যাচাই করে এখানে নথি হালনাগাদ করতে হবে।

## SFT Dataset (`data/sft.jsonl`)

- **উৎস:** Hugging Face `md-nishat-008/Bangla-Instruct` (TigerLLM,
  Raihan & Zampieri, ACL 2025) — মোট 342,391 instruction/response row।
- **License:** **MIT** (dataset card-এ যাচাই, 2026-12-30)। Teacher model
  ছিল GPT-4o / Claude-3.5-Sonnet (paper অনুযায়ী) — provenance লুকানো নয়,
  এখানেই নথিভুক্ত।
- **তৈরির script:** `src/data_forge/build_sft.py` — পুরো 867 MB CSV না
  নামিয়ে datasets-server rows API দিয়ে strided sample (সারা dataset জুড়ে
  ছড়ানো 100-row block), তারপর filter: খালি/ছোট, দৈর্ঘ্য, Bengali ratio
  ≥ 0.4, exact dedup, contamination check। Output chat format:
  `{"messages": [user, assistant]}`।
- **হিসাব (report.json):** fetch 10,000 → খালি/ছোট 6, low Bengali ratio
  1,176, exact dup 22, contamination 11 → **8,000 row** লেখা হয়েছে।
- **Scale করা:** `--rows 50000` দিলে বড় subset আসবে একই script-এ।
- **Max subset (`data/sft_max.jsonl`, 2026-12-31):** একই script-এ
  `--rows 24000` — fetch 30,000 → খালি/ছোট 11, too long 1, low Bengali
  ratio 3,370, exact dup 157, contamination 28 → **24,000 row, 67 MB**
  (report: `data/sft_max.jsonl.report.json`)। Max notebook-এ upload না
  করলে HF থেকে auto-download fallback আছে, তবে তাতে contamination
  check থাকে না — upload করা ফাইলটাই প্রামাণ্য।

- **Strong subset (`data/sft_strong.jsonl`, 2026-12-31):** `sft_max.jsonl`-এর
  24,000 row seeded shuffle (seed 42) করে প্রথম **16,000 row** — একই
  filter/contamination check উত্তরাধিকারসূত্রে থাকে (report:
  `data/sft_strong.jsonl.report.json`)। গড় 1,184 char/row। PC-তে
  50 MB copy সীমার কারণে `sft_strong.jsonl.gz` (8.4 MB) আছে; Strong
  notebook upload-এ .gz পেলেই নিজে unzip করে।

## DPO Preference Pairs (`data/dpo.jsonl`) — SEED

- **অবস্থা: seed, পূর্ণ preference dataset নয়।** মোট **44 pair**:
  - 4টা — সাক্ষ্য sample verdict থেকে converter
    (`shakkho_bridge.verdict_to_dpo`) চালিয়ে; label
    `shakkho-sample-verdict (seed)`।
  - 40টা — হাতে লেখা seed (`data/sample/dpo_seed_handwritten.jsonl`):
    প্রমাণসহ সতর্ক উত্তর chosen, বানানো/অতিরঞ্জিত উত্তর rejected;
    category: factuality, abstention, statistics, health, history,
    geography, science, current-events, Banglish।
- **তৈরির script:** `src/data_forge/build_dpo.py`। প্রতিটা row-তে
  `meta.source` label আছে, যাতে পরে seed row আলাদা করে বাদ দেওয়া যায়।
- **আসল pair জমানো:** সাক্ষ্য দিয়ে আসল প্রশ্নে run করে verdict report
  JSON জমাও, তারপর
  `PYTHONPATH=src python -m data_forge.build_dpo --verdict-dir <reports-folder>`
  — বিস্তারিত `docs/shakkho_integration.md`। লক্ষ্য অন্তত কয়েকশো আসল pair,
  তার আগে DPO ফলাফলকে চূড়ান্ত বলা যাবে না।
- **Human spot-check:** seed pair হাতে লেখা/যাচাই করা; আসল verdict pair-এর
  spot-check অনুপাত run-এর সময় নথিভুক্ত করতে হবে।

## License Ledger

| Source | License | Commercial ব্যবহার | Attribution শর্ত | যাচাইয়ের তারিখ |
|---|---|---|---|---|
| Bangla Wikipedia (CPT) | CC BY-SA | শর্তসাপেক্ষ (share-alike) | হ্যাঁ | 2026-12-30 (release-এর আগে পুনঃযাচাই) |
| md-nishat-008/Bangla-Instruct (SFT) | MIT | হ্যাঁ | License notice | 2026-12-30 |
| DPO seed (নিজস্ব) | নিজস্ব | হ্যাঁ | — | 2026-12-30 |
| Qwen2.5-1.5B-Instruct (base) | Apache-2.0 | হ্যাঁ | License notice | 2026-12-30 |

⚠️ সতর্কতা: `Qwen/Qwen2.5-3B-Instruct` Apache-2.0 নয় (Qwen Research,
non-commercial)। Base বদলালে ledger-এ নতুন লাইন ও যাচাই ছাড়া training নয়।

## Contamination Ledger

- BhashaBench prompt (≥8 শব্দেরগুলো) বনাম CPT/SFT training data-তে
  8-gram overlap check চালানো হয়েছে pack তৈরির সময়; flagged row বাদ
  গেছে (CPT 298, SFT 11)। ছোট prompt (<8 শব্দ) এই পদ্ধতিতে নির্ভরযোগ্য
  নয় — সেগুলোর জন্য exact-match আলাদা করে দেখতে হবে eval-এর আগে।
- Public benchmark (Bangla MMLU ইত্যাদি) training data-তে ছিল কিনা:
  Bangla-Instruct-এর ভেতরে benchmark item আছে কিনা যাচাই হয়নি — lm-eval
  run-এর আগে এই সীমাবদ্ধতা report-এ লিখতে হবে।
- Val/test split: CPT pack শুধু BornoBoonon `train.txt` থেকে; val/test
  আলাদা রাখা আছে।

## Data Versioning

- প্রতিটা pack ফাইলের পাশে `<file>.report.json` (উৎস, হিসাব, seed)।
- যাচাই: `PYTHONPATH=src python -m data_forge.validate_pack`
  (schema + valid JSON, তিনটা ফাইলই)।
- পুনরায় তৈরি: `build_cpt.py` / `build_sft.py` / `build_dpo.py`
  (উপরে প্রতিটার command)।

## Kaggle অবস্থান (2026-12-30)

- Private Kaggle dataset: `mdkhanbahadursadi/bhashaforge-training-data`
  (https://www.kaggle.com/datasets/mdkhanbahadursadi/bhashaforge-training-data)
  — `cpt.jsonl`, `sft.jsonl`, `dpo.jsonl` upload করে file list দিয়ে যাচাই করা।
- Training kernel: `mdkhanbahadursadi/bhashaforge-sft-smoke`
  (https://www.kaggle.com/code/mdkhanbahadursadi/bhashaforge-sft-smoke),
  script `kaggle/train_sft_smoke.py`, ops `kaggle/kaggle_ops.py`।
- প্রথম smoke run (2026-12-30) ব্যর্থ: GPU+internet metadata চালু থাকলেও
  runtime CPU-only ও internet-বিহীন ছিল — Kaggle phone verification
  (Settings → Phone verification) শেষ না হলে GPU/internet মেলে না।
  Log: `kaggle/output-smoke/kernel.log`। কোনো trained model বা
  benchmark সংখ্যা এখনো নেই।
