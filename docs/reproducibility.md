# Reproducibility — BhashaForge

লক্ষ্য: অন্য কেউ (বা ছয় মাস পরের নিজে) একই config, seed ও data version
দিয়ে একই ফলাফল পুনরুৎপাদন করতে পারবে। প্রতিটি training/eval run-এর
আগে-পরে এই checklist পূরণ করতে হবে।

## Run-এর আগে

- [ ] Base model-এর exact নাম ও revision/hash নথিভুক্ত
      (`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0 — license যাচাইয়ের তারিখসহ;
      ⚠️ Qwen2.5-3B-Instruct Apache নয়, base বদলালে নতুন যাচাই)
- [ ] Data version বাঁধা: প্রতিটি dataset-এর sha256 hash ও তৈরির script-এর
      git commit (`dataset_card.md` ledger হালনাগাদ)
- [ ] License ledger সম্পূর্ণ — কোনো source যাচাই ছাড়া training-এ নেই
- [ ] Contamination check চালানো ও ফলাফল নথিভুক্ত (BhashaBench test item
      training data-তে নেই)
- [ ] Config ফাইল repo-তে commit করা (QLoRA rank/alpha, LR, schedule,
      batch size, epochs, max length, DPO beta ইত্যাদি — notebook-এর
      ভেতরে ছড়ানো magic number নয়)
- [ ] Seed ঠিক করা ও নথিভুক্ত (Python, NumPy, PyTorch, data shuffle —
      সবকটার seed; deterministic flag ব্যবহার হলে তা-ও)
- [ ] Library version pin করা (`requirements.txt` / notebook-এ
      `pip freeze` output সংরক্ষণ: torch, transformers, trl, peft,
      bitsandbytes, datasets, accelerate)
- [ ] Hardware নথিভুক্ত (GPU মডেল, VRAM, Colab/Kaggle কোনটি)

## Run-এর সময়

- [ ] Training log সংরক্ষণ (loss curve, LR schedule, step/time)
- [ ] Checkpoint naming-এ run id + step (যেমন `cpt-run03-step1200`)
- [ ] মাঝপথে config বদলালে নতুন run id — পুরনো run-এর উপর overwrite নয়
- [ ] ব্যর্থ/বাতিল run-ও নথিভুক্ত (কেন ব্যর্থ — পরের জনের জন্য শিক্ষা)

## Run-এর পরে

- [ ] Eval config নথিভুক্ত (prompt template হুবহু, decoding parameter, seed)
- [ ] Benchmark report template পূরণ — শুধু measured সংখ্যা, তারিখসহ
      (`benchmark_report_template.md`)
- [ ] Model card-এর TBD পূরণ (`model_card.md`)
- [ ] Quantization measurement-এর hardware ও পদ্ধতি নথিভুক্ত
- [ ] Artifact hash (merged model / GGUF ফাইলের sha256)
- [ ] Notebook-এর final version repo-তে commit (output সহ বা আলাদা log ফাইলে)

## Seed নীতি

- একই seed দিয়ে অন্তত eval পুনরাবৃত্তিযোগ্য হতে হবে।
- Training-এ GPU nondeterminism থাকলে তা সৎভাবে লিখতে হবে — "হুবহু একই
  weights" দাবি নয়, "একই config-এ কাছাকাছি ফলাফল" যাচাইযোগ্য দাবি।
- একাধিক seed-এ run হলে variance রিপোর্ট করতে হবে, সেরাটা বেছে নেওয়া নয়।

## Data Version নীতি

- Dataset বদলালেই নতুন version + নতুন hash; পুরনো version মুছে ফেলা নয়।
- সাক্ষ্য verdict থেকে তৈরি preference pair-এর ক্ষেত্রে: কোন verdict
  snapshot (তারিখ/id range) থেকে তৈরি, তা নথিভুক্ত।
- BhashaBench item বদলালে benchmark version বাড়াতে হবে — পুরনো score-এর
  সঙ্গে সরাসরি তুলনা তখন আর বৈধ নয়, রিপোর্টে তা লিখতে হবে।
