# BhashaForge — বাংলায় প্রমাণিত মডেল

**Project 12/12** · Bengali LLM: Training, Alignment & Deployment

> বাংলা মডেল নয়, **বাংলায় প্রমাণিত** মডেল। দাবি নয় — before/after benchmark,
> tokenizer audit, quantization Pareto আর closed-loop মূল্যায়ন দিয়ে প্রমাণ।

BhashaForge হলো "12 Projects in 12 Months" সিরিজের final capstone। আগের
প্রজেক্টগুলো এখানে এসে জোড়া লাগে: **BornoBoonon** (scratch থেকে বাংলা LM —
scale study ও corpus), **সাক্ষ্য / Shakkho** (evidence-courtroom multi-agent
গবেষণা — verdict থেকে preference data, তারপর local brain হিসেবে মডেল ফেরত)।

---

## Architecture — Closed Loop

```
                        ┌──────────────────────────────────────────────┐
                        │              সাক্ষ্য (Shakkho)                 │
                        │   planner → researcher → analyst →           │
                        │   red-team → verifier (claim-by-claim verdict)│
                        └───────────────┬──────────────────────────────┘
                                        │ verdict: chosen / rejected
                                        │ (প্রমাণসহ রায় = preference pair)
                                        ▼
┌─────────────┐   ┌──────────────┐   ┌─────┐   ┌─────┐   ┌──────────────┐
│ Data Forge  │──▶│ Tokenizer    │──▶│ CPT │──▶│ SFT │──▶│ DPO          │
│ (corpus,    │   │ Audit        │   │     │   │     │   │ (সাক্ষ্য       │
│ license     │   │ (fertility)  │   │     │   │     │   │  verdict)    │
│ ledger)     │   └──────────────┘   └─────┘   └─────┘   └──────┬───────┘
└─────────────┘                                                │
                                                               ▼
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────────┐
│ সাক্ষ্য Local     │◀──│ Quantize / Serve │◀──│ BhashaBench              │
│ Brain            │   │ (GGUF/vLLM,      │   │ grammar · factuality ·   │
│ (Gemini বনাম     │   │  Pareto frontier)│   │ instruction · Banglish · │
│  BhashaForge     │   └──────────────────┘   │ abstention, before/after)│
│  end-to-end)     │                          └──────────────────────────┘
└──────────────────┘
        │
        └──▶ সাক্ষ্য-র নতুন verdict আবার DPO-তে — loop ঘুরতে থাকে
```

মূল ধারণা: সাক্ষ্য-র evidence-courtroom verdict শুধু report নয় — সেটাই
alignment-এর preference data। প্রশিক্ষিত মডেল আবার সাক্ষ্য-র local brain হয়ে
ফিরে আসে, আর Gemini-র সঙ্গে end-to-end তুলনায় (accuracy / খরচ / latency /
privacy) নিজেকে প্রমাণ করে।

## Quickstart (Demo)

```bash
python start.py
```

- প্রথমবার backend virtualenv ও frontend `node_modules` তৈরি হবে।
- Backend: http://127.0.0.1:8000 · Frontend: http://localhost:5173 (browser নিজে খুলবে)
- বন্ধ করতে `Ctrl+C`। Windows-compatible (`npm.cmd`, venv `Scripts/` path)।

Demo-তে যা দেখবে: pipeline overview, BhashaBench category chart, quantization
Pareto scatter, tokenizer audit table, chat demo — **সব সংখ্যাই sample/demo
লেবেলসহ, measured নয়** (আসল run এখনো হয়নি)।

আসল মডেল serve করা থাকলে chat live করা যায়:

```bash
# OpenAI-compatible endpoint (vLLM / Ollama / LM Studio ইত্যাদি)
set BHASHAFORGE_ENDPOINT=http://127.0.0.1:11434/v1/chat/completions   # Windows cmd
export BHASHAFORGE_ENDPOINT=http://127.0.0.1:8001/v1/chat/completions  # Linux/macOS
python start.py
```

ঐচ্ছিক: `BHASHAFORGE_MODEL` (default `bhashaforge`), `BHASHAFORGE_API_KEY`।

### API

| Endpoint | কী দেয় |
|---|---|
| `GET /api/health` | `{status, mode: "demo"\|"live"}` |
| `GET /api/overview` | Pipeline stages ও প্রতিটার সৎ status |
| `GET /api/bhashabench` | Category-wise ফলাফল (**sample**, `"sample": true`) |
| `GET /api/pareto` | Quantization points (**sample**, measured নয়) |
| `GET /api/tokenizer-audit` | Tokenizer audit (**sample**, fallback পদ্ধতি) |
| `POST /api/chat` `{message}` | Endpoint থাকলে forward, না হলে লেবেলসহ demo/mock উত্তর |

## Honest Status

| অংশ | অবস্থা |
|---|---|
| Demo app (FastAPI + React/TS, এই repo) | ✅ চলছে — `python start.py`। 2026-12-31 glossy forge UI redesign: aurora glass, animated ember/বাংলা অক্ষর backdrop, floating nav, live training-status panel (আসল তথ্য), animated BhashaBench/Pareto (sample লেবেলসহ) — preview `docs/assets/ui-glossy-preview.png`। 2026-12-31 সন্ধ্যায় Sadi-র কথায় hero kicker/subtitle, honest-note banner, footer ও লম্বা sample ব্যাখ্যার লেখা UI থেকে সরানো হয়েছে; ছোট SAMPLE/mode badge রাখা আছে; পরে hero stat chip সারিটাও (Base/Smoke loss/Strong run/Max 7B) সরানো হয়েছে; এরপর Pipeline কার্ডের সব status badge (Demo/সম্পন্ন ✓/GPU বাকি/চলছে ●) সরানো হয়েছে; তারপর Training Status কার্ডের badge-ও (সম্পন্ন/চলছে ●/v2 পরিকল্পনা) সরানো হয়েছে, stage pill রাখা আছে; এরপর section title-এর badge-ও (BhashaBench/Pareto SAMPLE, Tokenizer Audit SAMPLE fallback, Chat Demo আংশিক checkpoint ও nav-এর একই badge) সরানো হয়েছে; এরপর "Chat Demo" title বদলে "Chat" করা হয়েছে, Tokenizer/Pareto নামের "(sample)" ও chat উত্তরের DEMO badge-ও সরানো হয়েছে; এরপর sticky floating nav-এর overlap ঠিক করা হয়েছে (গাঢ় প্রায়-অস্বচ্ছ background + blur 28px, scroll করলে nav ছোট হয়, mobile scroll-margin বাড়ানো) |
| Pipeline নকশা, docs, model/dataset card template | ✅ তৈরি |
| Data Forge / corpus | ✅ Training data pack তৈরি: `data/cpt.jsonl` 3,706 chunk (Wikipedia, CC BY-SA), `data/sft.jsonl` 8,000 row (Bangla-Instruct, MIT), `data/dpo.jsonl` 44 pair (**seed**) — হিসাব `docs/dataset_card.md`-এ |
| Tokenizer audit | 🟡 পদ্ধতি তৈরি; demo-তে fallback sample হিসাব — আসল tokenizer দিয়ে run বাকি |
| BhashaBench | 🟡 কাঠামো তৈরি; আসল run হয়নি — demo সংখ্যা sample |
| Kaggle data + kernel | ✅ Private dataset `mdkhanbahadursadi/bhashaforge-training-data` ও kernel `mdkhanbahadursadi/bhashaforge-sft-smoke` তৈরি (2026-12-30); ops script `kaggle/kaggle_ops.py` |
| CPT / SFT / DPO training | 🟡 **Colab SFT smoke run সফল (2026-12-31)** — Tesla T4 (15.6 GB), Qwen2.5-1.5B-Instruct QLoRA (nf4, fp16), 500 row × 1 epoch, 31 step, train runtime 283s, train_loss 0.911, mean_token_accuracy 0.728 (pipeline যাচাই, benchmark নয়)। শেষ cell-এ generation-এ transformers v5 API বদলে error হয়েছিল; fix করা cell পরে একই Colab runtime-এ চালিয়ে 3টা generation sample পাওয়া গেছে (মান দুর্বল — 500 row smoke-এ প্রত্যাশিত) ও `bhashaforge-smoke-output.zip` (70.2 MB, adapter + smoke_result.json) Colab runtime-এ তৈরি হয়েছে, zip Drive-এ copy করে (`MyDrive/bhashaforge-smoke-output.zip`) সেখান থেকে PC-র Downloads-এ নামানো হয়েছে (70,237,673 byte, আকার যাচাই করা; Downloads-এ দুটো copy আছে)। `C:\BhashaForge\outputs\`-এ সরানো PC sandbox-এ আটকেছে — Sadi নিজে সরিয়ে নেবে। Kaggle পথ বাদ (phone verification)। পুরো 8,000-row SFT, CPT, DPO এখনো বাকি |
| Strong training | 🟡 **Run শুরু 2026-12-31 ~11:08 Asia/Dhaka (Colab Tesla T4), সন্ধ্যায় runtime disconnect — training শেষ হয়নি** — CPT stage (3,706 row, resume None থেকে শুরু যাচাই করা); CPT শেষ (232 step, ~67 মিনিট, train_loss 1.090), SFT 14:34-এ 603/2000 step loss 0.626, মাপা গতি ~13s/step, শেষ estimate ছিল ~19:40 Asia/Dhaka; 19:08-এ যাচাইয়ে runtime disconnected পাওয়া গেছে, সর্বশেষ checkpoint-এর step যাচাই হয়নি — একই notebook-এ Run all দিলে Drive checkpoint থেকে resume হবে। Demo-তে আংশিক checkpoint (SFT step 600/2000) চলছে। Recipe: — Sadi Strong recipe বেছেছে (Max 7B পরে v2): Qwen2.5-1.5B-Instruct QLoRA r=32, CPT 3,706 chunk × 1 epoch (232 step, ~1–1.5h estimate) → SFT 16,000 row × 2 epoch (2,000 step, ~4–5h estimate) → DPO 44 seed pair ঐচ্ছিক। Estimate smoke-এর মাপা throughput (~862 token/s) থেকে, মোট ~5–6.5h এক session-এ (অনুমান), Drive checkpoint/resume (`MyDrive/BhashaForgeStrong/`)। Notebook: `notebooks/bhashaforge_colab_strong.ipynb`, data: `data/sft_strong.jsonl` (16,000 row, 45 MB; PC-তে .gz 8.4 MB) |
| Max training (v2 পরিকল্পনা) | 🟡 **Recipe তৈরি, run শুরু হয়নি (2026-12-31)** — আগে Max শক্তি বাছা হয়েছিল, পরে Strong আগে করার সিদ্ধান্ত: Qwen2.5-7B-Instruct (Apache-2.0) QLoRA r=32, CPT 3,706 chunk × 1 epoch (232 step, ~4h estimate) → SFT 24,000 row × 2 epoch (3,000 step, ~27h estimate) → DPO 44 seed pair ঐচ্ছিক। Qwen2.5-7B-Instruct (Apache-2.0) QLoRA r=32, CPT 3,706 chunk × 1 epoch (232 step, ~4h estimate) → SFT 24,000 row × 2 epoch (3,000 step, ~27h estimate) → DPO 44 seed pair ঐচ্ছিক। Estimate smoke-এর মাপা throughput থেকে, 7B-র জন্য 3.5× ধীর ধরে (মোট 25–40h, multi-session, Drive checkpoint/resume)। Notebook: `notebooks/bhashaforge_colab_max.ipynb`, data: `data/sft_max.jsonl` (24,000 row, 67 MB) |
| Quantization / serving measurement | ⏳ বাকি — demo Pareto sample |
| আংশিক checkpoint chat | 🟡 **SFT step 600/2000 adapter demo app-এ integrate (2026-12-31)** — Drive `MyDrive/BhashaForgeStrong/checkpoints/sft/checkpoint-600` থেকে adapter ফাইল PC-র Downloads-এ নামানো (adapter_model.safetensors 147,770,496 byte, adapter_config.json 1,206 byte; r=32, base Qwen2.5-1.5B-Instruct)। `outputs/strong-partial-step600/`-এ সরানো PC sandbox-এ আটকেছে বলে backend Downloads fallback থেকে পড়ে; UI-তে স্পষ্ট badge "আংশিক checkpoint — SFT step 600/2000, training চলছে", final model নয়। CPU inference ধীর; প্রথম chat-এ base model ~3 GB নামবে ও torch CPU dependency বসবে (`python start.py` নিজে চেষ্টা করে, ব্যর্থ হলে লেবেলসহ mock)। Final adapter এলে `outputs/adapter/`-এ (বা নতুন strong-partial-step<N> folder-এ) বসালেই হবে, code বদল লাগবে না। আসল CPU generation PC-তে এখনো যাচাই হয়নি |
| সাক্ষ্য local brain plug-in | 🟡 Endpoint পদ্ধতি তৈরি (`BHASHAFORGE_ENDPOINT`); আসল মডেল বসানো বাকি |

কোনো benchmark সংখ্যাই এখনো measured নয়। Sample সংখ্যা যেখানেই আছে,
সেখানে "sample/demo — measured নয়" লেখা আছে।

## Base Model ও License সতর্কতা

- **বাছাই করা base:** `Qwen/Qwen2.5-1.5B-Instruct` — **Apache-2.0**।
  ছোট, permissive, Colab/Kaggle free GPU-তে QLoRA চালানো যায়।
- ⚠️ **সতর্কতা:** `Qwen/Qwen2.5-3B-Instruct` **Apache-2.0 নয়** — সেটি
  Qwen Research License (non-commercial)। 3B ব্যবহারের আগে license যাচাই
  বাধ্যতামূলক; commercial ব্যবহারের পরিকল্পনা থাকলে 1.5B (Apache-2.0) বা
  অন্য permissive base নিতে হবে। প্রতিটি base বদলের সময় license ledger-এ
  নথি রাখতে হবে (দেখো `docs/dataset_card.md` ও `docs/reproducibility.md`)।
- BornoBoonon (6.8M scratch model) এখানে before/after প্রতিদ্বন্দ্বী নয় —
  এটি scale study: ছোট scratch model বনাম বড় pretrained base-এর পার্থক্য
  বোঝার ভিত্তি।

## Folder Structure

```
bhashaforge/
├── start.py                  # এক command: backend + frontend
├── README.md
├── configs/default.yaml      # base model, LoRA/QLoRA, stage hyperparams, eval, serving
├── requirements.txt          # core/demo deps
├── requirements-training.txt # Colab/Kaggle GPU deps (torch, trl, peft, ...)
├── backend/                  # FastAPI demo API (heavy import নেই)
├── frontend/                 # Vite + React + TypeScript (কোনো .js নয়)
├── src/
│   ├── bhashaforge/          # config loader
│   ├── data_forge/           # dedup, quality, PII, license ledger, contamination, pipeline
│   ├── tokenizer_audit/      # Bangla vs English token fertility audit
│   ├── training/             # CPT / SFT / DPO (HF TRL, --dry-run আছে)
│   ├── shakkho_bridge/       # সাক্ষ্য verdict → DPO pair + local-brain adapter
│   ├── bhashabench/          # 50-item seed benchmark + scorer/runner/report
│   ├── forgetting_guard/     # English + code before/after guard
│   └── serving/              # latency benchmark, Pareto chart, GGUF/vLLM guide
├── data/                     # cpt/sft/dpo training pack + bhashabench/forgetting seed
├── notebooks/bhashaforge_colab.ipynb  # Colab/Kaggle QLoRA training
├── tests/                    # pytest suite
└── docs/                     # proposal, model/dataset card, report template,
                              # reproducibility, shakkho integration, pareto demo chart
```

CLI উদাহরণ (repo root থেকে, `PYTHONPATH=src` দিয়ে):
`python -m data_forge.validate_pack`, `python -m data_forge.build_cpt --help`,
`python -m tokenizer_audit.audit`,
`python -m training.train_sft --config configs/default.yaml --dry-run`,
`python -m shakkho_bridge.verdict_to_dpo --sample`,
`python -m bhashabench.runner --mock`

## Roadmap

1. **Tokenizer audit আসল run** — Qwen2.5 / Llama 3 / BornoBoonon BPE-8k
   বাংলা corpus-এ চালিয়ে fertility মাপা; base বাছাই প্রমাণসহ চূড়ান্ত।
2. **CPT (QLoRA)** — Colab/Kaggle-এ বাংলা corpus দিয়ে continued pretraining।
3. **SFT** — বাংলা instruction dataset (HF TRL), catastrophic-forgetting guard
   (English/general ক্ষমতা ধরে রাখা হয়েছে কিনা মাপা)।
4. **DPO** — সাক্ষ্য verdict থেকে preference pair; abstention-কে পুরস্কৃত করা।
5. **BhashaBench আসল run** — before/after, category-wise, contamination-free।
6. **Quantize + serve** — GGUF Q8→Q2, quality/latency/memory Pareto আসল মাপে।
7. **সাক্ষ্য local brain** — Gemini বনাম BhashaForge end-to-end তুলনা
   (accuracy/খরচ/latency/privacy), closed loop সম্পূর্ণ।
8. **Release** — model card, dataset card, benchmark report, reproducible recipe।

## Docs

- [Proposal (one-pager)](docs/proposal.md)
- [Model card (template)](docs/model_card.md)
- [Dataset card](docs/dataset_card.md)
- [Benchmark report template](docs/benchmark_report_template.md)
- [Reproducibility checklist](docs/reproducibility.md)
- [সাক্ষ্য integration](docs/shakkho_integration.md)
