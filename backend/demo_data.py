"""BhashaForge demo data.

সতর্কতা: এখানকার সব সংখ্যাই SAMPLE / DEMO — measured নয়।
Smoke training সফল (2026-12-31, loss 0.911), Strong run Colab-এ চলছে
(CPT শেষ, SFT চলছে); benchmark/quantization measurement এখনো হয়নি। UI ও API-তে প্রতিটি sample ফলাফল স্পষ্ট
"sample": true লেবেলসহ ফেরত যায়, যাতে কেউ এগুলোকে আসল ফলাফল
বলে ভুল না করে।
"""
from __future__ import annotations

SAMPLE_NOTE_BN = "এটি sample/demo ডেটা — আসল মাপা (measured) ফলাফল নয়।"
SAMPLE_NOTE_EN = "Sample/demo data only — not measured results."

# status: "built" = কোড/পদ্ধতি তৈরি ও demo-তে চলছে, "running" = GPU run চলছে,
#         "demo" = demo/mock আকারে আছে,
#         "gpu-pending" = GPU/Colab-এ আসল run বাকি
PIPELINE_STAGES = [
    {
        "id": "data-forge",
        "name": "Data Forge",
        "name_bn": "ডেটা ফোর্জ",
        "description": "বাংলা corpus সংগ্রহ, পরিষ্কার, dedup, contamination check ও license ledger। BornoBoonon-এর 180 MB Bangla Wikipedia corpus পুনর্ব্যবহার।",
        "status": "built",
        "status_note": "Corpus pipeline তৈরি; license/contamination ledger-এর কাঠামো আছে।",
    },
    {
        "id": "tokenizer-audit",
        "name": "Tokenizer Audit",
        "name_bn": "টোকেনাইজার অডিট",
        "description": "বাংলা text-এ বিভিন্ন tokenizer-এর fertility (tokens/word), bytes/token ও compression মাপা — কোন base model বাংলায় সাশ্রয়ী তা প্রমাণসহ বাছাই।",
        "status": "demo",
        "status_note": "Audit পদ্ধতি তৈরি; এই demo-তে fallback হিসাব দেখানো হয়, আসল tokenizer দিয়ে run বাকি।",
    },
    {
        "id": "cpt",
        "name": "Continued Pretraining (CPT)",
        "name_bn": "কন্টিনিউড প্রিট্রেনিং",
        "description": "Permissively licensed base model (Qwen/Qwen2.5-1.5B-Instruct, Apache-2.0)-এ বাংলা corpus দিয়ে QLoRA continued pretraining।",
        "status": "built",
        "status_note": "Strong run-এ CPT শেষ (2026-12-31, Colab T4, 232 step)।",
    },
    {
        "id": "sft",
        "name": "Instruction SFT",
        "name_bn": "ইনস্ট্রাকশন SFT",
        "description": "বাংলা instruction dataset দিয়ে supervised fine-tuning (HF TRL), যাতে মডেল বাংলায় নির্দেশ মেনে উত্তর দেয়।",
        "status": "running",
        "status_note": "Strong run চলছে Colab T4-তে (শুরু 2026-12-31 ~11:08, SFT 16,000 row × 2 epoch)।",
    },
    {
        "id": "dpo",
        "name": "DPO (সাক্ষ্য verdict)",
        "name_bn": "DPO (সাক্ষ্য রায় থেকে)",
        "description": "সাক্ষ্য (Shakkho)-এর evidence-courtroom verdict থেকে preference pair তৈরি করে Direct Preference Optimization — প্রমাণভিত্তিক উত্তরের দিকে alignment।",
        "status": "gpu-pending",
        "status_note": "Preference-pair তৈরির নকশা আছে; আসল DPO run GPU-তে বাকি।",
    },
    {
        "id": "bhashabench",
        "name": "BhashaBench",
        "name_bn": "ভাষাবেঞ্চ",
        "description": "নিজস্ব বাংলা benchmark: grammar, factuality, instruction-following, Banglish code-switching, abstention — before/after তুলনাসহ।",
        "status": "demo",
        "status_note": "Benchmark-এর কাঠামো তৈরি; আসল run হয়নি, demo-তে sample ফলাফল দেখানো হয়।",
    },
    {
        "id": "quantize-serve",
        "name": "Quantize / Serve",
        "name_bn": "কোয়ান্টাইজ / সার্ভ",
        "description": "GGUF/AWQ quantization ও vLLM/Ollama serving; quality বনাম latency/memory Pareto frontier মাপা।",
        "status": "gpu-pending",
        "status_note": "আসল quantization ও measurement বাকি; demo-তে sample Pareto দেখানো হয়।",
    },
    {
        "id": "shakkho-local-brain",
        "name": "সাক্ষ্য Local Brain",
        "name_bn": "সাক্ষ্য-র লোকাল ব্রেইন",
        "description": "BhashaForge-কে সাক্ষ্য-তে local brain হিসেবে plug করে Gemini-র সঙ্গে end-to-end তুলনা (accuracy/খরচ/latency/privacy)। Closed loop সম্পূর্ণ হয়।",
        "status": "demo",
        "status_note": "Endpoint plug-in-এর পদ্ধতি তৈরি (BHASHAFORGE_ENDPOINT); আসল মডেল বসানো বাকি।",
    },
]

# SAMPLE — measured নয়। আসল BhashaBench run হলে এই কাঠামোতেই ফলাফল আসবে।
BHASHABENCH_SAMPLE = {
    "sample": True,
    "note_bn": SAMPLE_NOTE_BN,
    "note_en": SAMPLE_NOTE_EN,
    "benchmark": "BhashaBench",
    "run_status": "not-run-yet",
    "categories": [
        {"id": "grammar", "name": "Grammar", "name_bn": "ব্যাকরণ", "base_score": 0.42, "tuned_score": 0.68, "items": 100},
        {"id": "factuality", "name": "Factuality", "name_bn": "তথ্য-সঠিকতা", "base_score": 0.38, "tuned_score": 0.61, "items": 100},
        {"id": "instruction", "name": "Instruction Following", "name_bn": "নির্দেশ পালন", "base_score": 0.45, "tuned_score": 0.72, "items": 100},
        {"id": "banglish", "name": "Banglish Code-Switching", "name_bn": "বাংলিশ কোড-সুইচিং", "base_score": 0.31, "tuned_score": 0.58, "items": 100},
        {"id": "abstention", "name": "Abstention", "name_bn": "না-জানলে স্বীকার", "base_score": 0.22, "tuned_score": 0.64, "items": 100},
    ],
}

# SAMPLE — measured নয়। Quantization-এর আসল measurement হলে বদলে যাবে।
PARETO_SAMPLE = {
    "sample": True,
    "note_bn": SAMPLE_NOTE_BN,
    "note_en": SAMPLE_NOTE_EN,
    "axes": {
        "x": "model size (GB)",
        "y": "BhashaBench score (0-1)",
        "latency": "tokens/sec",
    },
    "points": [
        {"label": "FP16", "size_gb": 3.1, "score": 0.65, "tokens_per_sec": 18},
        {"label": "Q8_0", "size_gb": 1.6, "score": 0.64, "tokens_per_sec": 27},
        {"label": "Q5_K_M", "size_gb": 1.1, "score": 0.63, "tokens_per_sec": 34},
        {"label": "Q4_K_M", "size_gb": 0.95, "score": 0.61, "tokens_per_sec": 41},
        {"label": "Q3_K_M", "size_gb": 0.75, "score": 0.56, "tokens_per_sec": 48},
        {"label": "Q2_K", "size_gb": 0.6, "score": 0.47, "tokens_per_sec": 55},
    ],
}

# SAMPLE — fallback পদ্ধতিতে হিসাব করা নমুনা। আসল audit-এ প্রতিটি
# tokenizer সত্যিকারের বাংলা corpus-এর উপর চালিয়ে মাপা হবে।
TOKENIZER_AUDIT_SAMPLE = {
    "sample": True,
    "note_bn": SAMPLE_NOTE_BN,
    "note_en": SAMPLE_NOTE_EN,
    "method": "fallback-estimate",
    "method_note_bn": "Fallback পদ্ধতি: আসল tokenizer না চালিয়ে প্রকাশিত vocab/coverage থেকে অনুমান করা sample হিসাব। আসল audit-এ প্রতিটি tokenizer বাংলা corpus-এ চালিয়ে fertility মাপা হবে।",
    "corpus": "Bangla Wikipedia sample (BornoBoonon corpus থেকে, পরিকল্পিত)",
    "rows": [
        {"tokenizer": "Qwen2.5 BPE", "vocab_size": 151936, "fertility_tokens_per_word": 1.9, "bytes_per_token": 4.6, "chars_per_token": 1.7},
        {"tokenizer": "Llama 3 BPE", "vocab_size": 128256, "fertility_tokens_per_word": 2.4, "bytes_per_token": 3.7, "chars_per_token": 1.4},
        {"tokenizer": "BornoBoonon BPE-8k", "vocab_size": 8000, "fertility_tokens_per_word": 1.6, "bytes_per_token": 6.85, "chars_per_token": 2.5},
        {"tokenizer": "GPT-4 cl100k", "vocab_size": 100256, "fertility_tokens_per_word": 2.8, "bytes_per_token": 3.2, "chars_per_token": 1.2},
    ],
}

# Demo chat-এর canned উত্তর — keyword ভিত্তিক। এগুলো আসল মডেলের
# উত্তর নয়; response-এ mode:"demo" ও সতর্ক নোট সবসময় থাকে।
DEMO_CHAT_RULES = [
    (
        ["সালাম", "হ্যালো", "hello", "hi", "আসসালামু"],
        "ওয়ালাইকুম আসসালাম! আমি BhashaForge-এর demo চ্যাট। মনে রাখো, আমি আসল প্রশিক্ষিত মডেল নই — শুধু UI দেখানোর জন্য canned উত্তর দিচ্ছি।",
    ),
    (
        ["bhashaforge", "ভাষাফোর্জ", "project 12", "প্রজেক্ট ১২"],
        "BhashaForge হলো Sadi-র Project 12/12: বাংলায় প্রমাণিত একটি LLM alignment capstone। পরিকল্পনা: Qwen2.5-1.5B-Instruct (Apache-2.0) base model-এ বাংলা CPT + SFT + সাক্ষ্য-র verdict থেকে DPO, তারপর BhashaBench দিয়ে before/after প্রমাণ। (Demo উত্তর — আসল মডেল নয়।)",
    ),
    (
        ["সাক্ষ্য", "shakkho"],
        "সাক্ষ্য (Shakkho) হলো Project 11/12 — evidence-courtroom multi-agent গবেষণা ব্যবস্থা। BhashaForge-এর closed loop: সাক্ষ্য-র verdict থেকে DPO preference pair তৈরি হবে, তারপর প্রশিক্ষিত মডেল সাক্ষ্য-র local brain হিসেবে plug হবে। (Demo উত্তর — আসল মডেল নয়।)",
    ),
    (
        ["বাংলাদেশ", "ঢাকা", "খুলনা"],
        "বাংলাদেশের রাজধানী ঢাকা। তবে সাবধান — এটা demo canned উত্তর, আসল মডেলের জ্ঞান নয়। আসল মডেল প্রশিক্ষিত হলে BhashaBench-এর factuality category দিয়ে এমন উত্তরের সঠিকতা মাপা হবে।",
    ),
    (
        ["কবিতা", "গল্প", "ছড়া"],
        "Demo mode-এ আমি কবিতা/গল্প বানাতে পারি না — আমি canned উত্তর দেওয়া mock। আসল BhashaForge মডেল SFT-এর পর বাংলা সৃজনশীল লেখায় কেমন করে, তা BhashaBench দিয়ে মাপা হবে।",
    ),
    (
        ["training", "ট্রেনিং", "প্রশিক্ষণ", "gpu", "colab"],
        "আসল training এখনো হয়নি — সেটা Colab/Kaggle GPU notebook-এ QLoRA দিয়ে চলবে (CPT → SFT → DPO)। এই demo শুধু pipeline ও UI দেখায়। (Demo উত্তর — আসল মডেল নয়।)",
    ),
    (
        ["benchmark", "বেঞ্চমার্ক", "score", "ফলাফল"],
        "BhashaBench-এর আসল run এখনো হয়নি, তাই এই demo-তে দেখানো সব score-ই sample — measured নয়। আসল run হলে grammar, factuality, instruction-following, Banglish ও abstention category-তে before/after ফলাফল আসবে।",
    ),
]

DEMO_CHAT_DEFAULT = (
    "Demo mode-এ আছি বলে তোমার প্রশ্নের আসল উত্তর দিতে পারছি না — "
    "আমি প্রশিক্ষিত মডেল নই, শুধু canned উত্তর দেওয়া mock। "
    "BHASHAFORGE_ENDPOINT env বসালে এই চ্যাট আসল (serve করা) মডেলের কাছে যাবে।"
)

DEMO_CHAT_NOTE_BN = "Demo/mock উত্তর — এটা আসল প্রশিক্ষিত মডেল নয়।"
