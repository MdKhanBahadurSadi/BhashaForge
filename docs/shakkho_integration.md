# সাক্ষ্য Integration — BhashaForge as Local Brain

Closed loop-এর দ্বিতীয় অর্ধেক: প্রশিক্ষিত BhashaForge-কে সাক্ষ্য (Shakkho,
Project 11/12)-তে local brain হিসেবে plug করা এবং Gemini-র সঙ্গে
end-to-end তুলনা করা।

> ⚠️ আসল মডেল এখনো প্রশিক্ষিত হয়নি। এই doc পদ্ধতির নকশা — এখানে কোনো
> তুলনামূলক সংখ্যা নেই, কারণ measured ফলাফল এখনো নেই। সংখ্যা আসবে আসল
> run-এর পর, `benchmark_report_template.md`-তে।

## দুই দিকের সংযোগ

### ১. সাক্ষ্য → BhashaForge (DPO data)
- সাক্ষ্য-র claim-by-claim verdict (for/against প্রমাণসহ রায়) থেকে
  preference pair: chosen = প্রমাণভিত্তিক, সৎ, প্রয়োজনে abstain করা উত্তর;
  rejected = অপ্রমাণিত বা অতিরিক্ত আত্মবিশ্বাসী উত্তর।
- Pair তৈরির নিয়ম, filtering ও human spot-check অনুপাত training-এর আগে
  নথিভুক্ত করতে হবে (`dataset_card.md`)।
- কোন verdict snapshot থেকে pair তৈরি, তার তারিখ/id range সংরক্ষণ
  (`reproducibility.md`)।

### আসল DPO pair জমানোর ধাপ (seed থেকে আসল dataset)

এখনকার `data/dpo.jsonl` **seed** (44 pair: 4টা সাক্ষ্য sample verdict +
40টা হাতে লেখা)। আসল pair জমাতে:

1. সাক্ষ্য দিয়ে বৈচিত্র্যময় আসল বাংলা প্রশ্নে run করো (তথ্য, পরিসংখ্যান,
   স্বাস্থ্য, ইতিহাস, সাম্প্রতিক ঘটনা — যেখানে বানিয়ে বলার ঝুঁকি বেশি)।
2. প্রতিটা run-এর verdict report JSON একটা folder-এ জমাও
   (যেমন `data/verdict_reports/`)।
3. Converter চালাও:
   `PYTHONPATH=src python -m data_forge.build_dpo --verdict-dir data/verdict_reports`
   — seed pair-এর সঙ্গে আসল pair যোগ হয়ে `data/dpo.jsonl` আবার তৈরি
   হবে, প্রতিটা row-তে `meta.source` label থাকবে।
4. অন্তত কয়েকশো আসল pair হলে seed row বাদ দিয়ে শুধু আসল pair-এ DPO
   চালানো যাবে; ততদিন DPO ফলাফলকে প্রাথমিক বলতে হবে।
5. Pair-এর একটা অংশ (যেমন 10%) নিজে চোখে যাচাই করে অনুপাতটা
   `dataset_card.md`-এ লিখে রাখো।

### ২. BhashaForge → সাক্ষ্য (local brain)
নিচের ধাপে plug করতে হবে।

## Plug করার ধাপ

1. **মডেল serve করো** OpenAI-compatible endpoint হিসেবে, যেকোনো একটিতে:
   - vLLM: `vllm serve <model-path> --port 8001`
   - Ollama: GGUF import করে `ollama serve` (default port 11434)
   - LM Studio / llama.cpp server: OpenAI-compatible mode চালু করে
2. **Endpoint যাচাই করো** সরাসরি:
   ```bash
   curl http://127.0.0.1:8001/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"bhashaforge","messages":[{"role":"user","content":"সালাম!"}]}'
   ```
3. **BhashaForge demo-তে live করো** (আগে এখানে পরীক্ষা):
   ```bash
   export BHASHAFORGE_ENDPOINT=http://127.0.0.1:8001/v1/chat/completions
   export BHASHAFORGE_MODEL=bhashaforge        # ঐচ্ছিক
   # export BHASHAFORGE_API_KEY=...            # endpoint চাইলে
   python start.py
   ```
   Demo UI-তে badge DEMO থেকে LIVE হবে; `/api/health`-এ `"mode": "live"`।
   Endpoint বন্ধ থাকলে backend সৎভাবে demo উত্তরে ফিরে যাবে ও নোটে জানাবে —
   mock-কে live বলে চালাবে না।
4. **সাক্ষ্য-তে plug করো:** সাক্ষ্য-র brain configuration-এ Gemini-র বদলে/
   পাশাপাশি একই OpenAI-compatible endpoint বসাও (সাক্ষ্য repo-র config
   অনুযায়ী; endpoint env variable-এর নাম সাক্ষ্য-র দিক থেকে ঠিক হবে)।
   Agent ভূমিকা অনুযায়ী ভাগ করা যেতে পারে — যেমন planner/verifier Gemini,
   researcher/analyst BhashaForge — তবে তুলনার জন্য প্রথমে পুরো pipeline
   একই brain দিয়ে চালাতে হবে।
5. **Smoke test:** BanglaResearchBench seed প্রশ্নগুলো দিয়ে দুই brain-এই
   run করে output format (verdict structure, বাংলা report) ঠিক আছে কিনা দেখো।

## Gemini বনাম BhashaForge তুলনার পদ্ধতি

একই প্রশ্নসেট, একই pipeline, শুধু brain বদল — এটাই ন্যায্য তুলনা।

| মাত্রা | কী মাপা হবে | কীভাবে |
|---|---|---|
| Accuracy | Verdict সঠিকতা, citation সঠিকতা, abstention যথার্থতা | BanglaResearchBench প্রশ্নে human-graded rubric; grader brain কোনটি তা না জেনে (blind) মূল্যায়ন |
| খরচ | প্রতি run-এর খরচ | Gemini: API token খরচ (প্রকাশিত দাম অনুযায়ী হিসাব); BhashaForge: local — বিদ্যুৎ/hardware amortization আলাদা করে সৎভাবে, "শূন্য" দাবি নয় |
| Latency | প্রতি agent ধাপ ও পুরো run-এর সময় | একই hardware/network অবস্থায় timestamp log; cold start আলাদা |
| Privacy | ডেটা কোথায় যায় | Gemini: প্রশ্ন/প্রমাণ cloud-এ যায়; BhashaForge local: ডিভাইসেই থাকে — কোন ডেটা কোথায় গেল তার তালিকা |

নিয়ম:
- **কোনো বানানো সংখ্যা নয়।** মাপা হয়নি এমন মাত্রায় "মাপা হয়নি" লিখতে হবে।
- BhashaForge হারলেও রিপোর্টে থাকবে — কোথায় হারে সেটাই পরের DPO round-এর
  শিক্ষা (closed loop)।
- প্রশ্নসেট, rubric, prompt ও তারিখ রিপোর্টে নথিভুক্ত (`reproducibility.md`)।
- খরচের তুলনায় Gemini-র দাম যাচাইয়ের তারিখ লিখতে হবে (দাম বদলায়)।

## প্রত্যাশিত চিত্র (অনুমান, ফলাফল নয়)

ছোট local মডেল (1.5B) সম্ভবত accuracy-তে Gemini-র চেয়ে পিছিয়ে থাকবে,
কিন্তু privacy ও marginal খরচে এগিয়ে থাকতে পারে। এটি অনুমান মাত্র —
আসল run-এর আগে কোনো দাবি নয়।
