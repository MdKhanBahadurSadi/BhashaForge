# BhashaForge — Proposal (One-Pager)

**Project 12/12 · Bengali LLM: Training, Alignment & Deployment**
Tagline: *বাংলা মডেল নয়, বাংলায় প্রমাণিত মডেল।*

## সমস্যা

- বড় LLM-গুলো বাংলায় দুর্বল: tokenizer fertility বেশি (একই বাংলা বাক্যে
  অনেক বেশি token → বেশি খরচ, কম কার্যকর context), instruction-following
  অনিয়মিত, Banglish code-switching-এ ভেঙে পড়ে, আর না জানলেও আত্মবিশ্বাসী
  ভুল উত্তর দেয় (abstention নেই)।
- "বাংলা মডেল বানালাম" দাবির পেছনে সাধারণত before/after প্রমাণ থাকে না:
  কোন benchmark-এ, কতটা উন্নতি, কী খরচে — মাপা হয় না।
- Alignment data কোথা থেকে এলো, license কী, test data training-এ ঢুকেছে
  কিনা (contamination) — এসবের ledger থাকে না।

## Closed-Loop ধারণা

আগের দুই প্রজেক্টকে এক loop-এ জোড়া দেওয়া:

1. **সাক্ষ্য (Project 11/12)** evidence-courtroom পদ্ধতিতে claim-by-claim
   verdict দেয় — প্রতিটি রায়ের পেছনে for/against প্রমাণ থাকে।
2. সেই verdict থেকে **preference pair** (chosen = প্রমাণভিত্তিক/সৎ উত্তর,
   rejected = অপ্রমাণিত/অতিরিক্ত আত্মবিশ্বাসী উত্তর) তৈরি করে **DPO**।
3. প্রশিক্ষিত **BhashaForge** আবার সাক্ষ্য-র **local brain** হিসেবে plug হয়
   এবং Gemini-র সঙ্গে end-to-end তুলনায় নিজেকে প্রমাণ করে।
4. সাক্ষ্য-র নতুন verdict আবার পরের DPO round-এর data — loop ঘোরে।

ভিত্তি: **BornoBoonon**-এর বাংলা corpus (180 MB Bangla Wikipedia sample) ও
scratch-model অভিজ্ঞতা scale study হিসেবে; base model হিসেবে permissive
`Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0)।

## Scope

### Core (অবশ্যই)
- Tokenizer fertility audit (বাংলা corpus-এ, প্রমাণসহ base বাছাই)
- Data license + contamination ledger
- QLoRA CPT → বাংলা instruction SFT (Colab/Kaggle GPU)
- BhashaBench before/after (grammar, factuality, instruction, Banglish, abstention)
- Quantized serving (GGUF) + quality/latency/memory Pareto
- Model card, dataset card, benchmark report, reproducible recipe
- Demo app (এই repo) — sample লেবেলসহ, সৎ status

### Wow (লক্ষ্য)
- সাক্ষ্য verdict → DPO preference pair (closed loop-এর প্রথম অর্ধেক)
- সাক্ষ্য-তে local brain plug + Gemini বনাম BhashaForge end-to-end তুলনা
  (accuracy/খরচ/latency/privacy)
- Catastrophic-forgetting guard (বাংলা শিখতে গিয়ে general ক্ষমতা হারালো কিনা)
- Abstention-কে alignment-এ পুরস্কৃত করা (না জানলে স্বীকার করা)

### Stretch (সময়/সম্পদ থাকলে)
- DPO-র একাধিক round (loop সত্যিই ঘোরানো)
- বড় base (license যাচাই সাপেক্ষে; Qwen2.5-3B-Instruct Apache নয় — সতর্কতা README-তে)
- Distributed training (PyTorch FSDP2) — শুধু একাধিক GPU থাকলে
- Public demo deployment (HF Spaces ইত্যাদি)

## সাফল্যের মাপকাঠি

- BhashaBench-এ base বনাম tuned category-wise উন্নতি, contamination-free
  test set-এ, পুনরুৎপাদনযোগ্য (seed/config/data version সহ)।
- Quantization Pareto-তে এমন point যেখানে quality প্রায় ধরে রেখে size/
  latency উল্লেখযোগ্যভাবে কমে।
- সাক্ষ্য end-to-end তুলনায় সৎ রিপোর্ট — BhashaForge কোথায় জেতে, কোথায়
  হারে, দুটোই সংখ্যাসহ।

## সৎ অবস্থা

আসল training/benchmark এখনো হয়নি। Demo app ও docs তৈরি; GPU ধাপ
Colab/Kaggle-এ বাকি। Demo-র সব সংখ্যা sample — measured নয়।
