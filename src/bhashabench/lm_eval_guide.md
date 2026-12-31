# lm-evaluation-harness দিয়ে Bangla benchmark চালানোর গাইড

BhashaBench (এই repo-র ৫০-item seed set) হলো দ্রুত smoke test। বড়,
তুলনীয় ফলাফলের জন্য [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
ব্যবহার করো — এতে Bangla task আগে থেকেই আছে।

## যাচাই করা task নাম (হুবহু বানান)

নিচের task নামগুলো harness repo-তে যেভাবে আছে, হুবহু সেভাবেই লেখা:

| Task | কী মাপে |
|---|---|
| `bangla_mmlu` | Bangla MMLU (বহুনির্বাচনি জ্ঞান) |
| `bangla_commonsenseQA` | সাধারণ জ্ঞান / commonsense MCQ |
| `bangla_boolQA` | হ্যাঁ/না প্রশ্ন |
| `bangla_piQA` | physical commonsense |
| `bangla_poenbookQA` | open-book QA (বানানটা repo-তেই এমন — `poenbook`, `openbook` নয়) |

`bangla_mmlu` task-এর dataset: **`hishab/titulm-bangla-mmlu`** (Hugging Face)।
বাকি task-গুলোর dataset harness নিজেই টেনে নেয়; আলাদা করে নাম দেওয়ার দরকার নেই।

## ইনস্টল

```bash
pip install lm-eval          # মূল প্যাকেজ
# HF মডেল চালাতে:
pip install "lm-eval[hf]"
```

GPU-ওয়ালা মেশিন (Colab/Kaggle/Linux) সুপারিশ করা হয়; ছোট মডেল CPU-তেও চলতে
পারে, তবে ধীর হবে।

## উদাহরণ command

```bash
lm-eval --model hf \
  --model_args pretrained=<your-model-or-hf-id> \
  --tasks bangla_mmlu,bangla_commonsenseQA,bangla_boolQA,bangla_piQA,bangla_poenbookQA \
  --batch_size auto \
  --output_path results/before
```

- `<your-model-or-hf-id>`: Hugging Face model id অথবা local checkpoint-এর পথ
  (যেমন `pretrained=./checkpoints/bhashaforge-sft`)।
- Before/after তুলনার জন্য একই command base model আর fine-tuned model — দুটোর
  জন্যই চালাও, শুধু `--model_args` আর `--output_path` বদলে। একই task, একই
  few-shot সেটিং না হলে সংখ্যা তুলনীয় নয়।
- দ্রুত যাচাইয়ের জন্য `--limit 100` দিয়ে প্রতি task-এ ১০০টা item চালানো যায়;
  তবে সেটা আংশিক ফল — report-এ `--limit` ব্যবহারের কথা স্পষ্ট লিখতে হবে।

## ফলাফল পড়া

- `--output_path`-এর ভেতরে JSON ফাইলে প্রতি task-এর metric (সাধারণত
  `acc` / `acc_norm`) থাকে।
- এই সংখ্যাগুলোই BhashaForge-এর before/after benchmark report-এ যাবে —
  BhashaBench seed score-এর পাশাপাশি, আলাদা করে লেবেল দিয়ে।
- Mock/sample সংখ্যা কখনো এই ফলাফলের জায়গায় বসানো যাবে না।

## সতর্কতা

- Task নামের বানান ভুল হলে harness error দেবে — বিশেষ করে
  `bangla_poenbookQA`-এর বানানটা খেয়াল করো।
- Dataset download-এর জন্য internet লাগবে; কিছু dataset-এ HF login/token
  লাগতে পারে।
- Quantized (GGUF/AWQ/GPTQ) মডেল harness-এ সরাসরি চালানো জটিল; সাধারণত
  full-precision/LoRA-merged checkpoint দিয়ে benchmark করে, serving
  benchmark আলাদাভাবে মাপা হয় (দেখো `src/serving/`)।
