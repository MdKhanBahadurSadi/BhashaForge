# vLLM serving + quantization গাইড

[vLLM](https://github.com/vllm-project/vllm) হলো GPU-তে high-throughput
LLM serving engine; OpenAI-compatible server দেয়, ফলে BhashaBench আর
serving benchmark সরাসরি চালানো যায়।

## সৎ সীমাবদ্ধতা: Windows

**vLLM Windows-এ সরাসরি (native) চলে না।** চালাতে হলে লাগবে:

- Linux মেশিন, অথবা
- Windows-এ **WSL2** (Ubuntu) + NVIDIA GPU driver, অথবা
- Colab / Kaggle-এর GPU notebook।

GPU ছাড়া vLLM ব্যবহারিক নয় — CPU-only মেশিনে GGUF + llama.cpp
(`gguf_guide.md`) ভালো পথ।

## ইনস্টল (Linux / WSL2 / Colab)

```bash
pip install vllm
```

## সাধারণ serving

```bash
vllm serve <model-or-hf-id> --port 8000
# endpoint: http://localhost:8000/v1  (OpenAI-compatible)
```

## Quantization: AWQ / GPTQ

vLLM AWQ আর GPTQ quantized checkpoint সাপোর্ট করে।

```bash
# Pre-quantized AWQ checkpoint হলে quantization flag লাগে না —
# vLLM checkpoint-এর config দেখেই বুঝে নেয়:
vllm serve <org/model-AWQ>

# দরকার হলে স্পষ্ট করে বলা যায়:
vllm serve <model> --quantization awq
vllm serve <model> --quantization gptq
```

মানে: **pre-quantized checkpoint-এ `--quantization` flag বাধ্যতামূলক নয়**;
flag মূলত তখনই লাগে যখন config থেকে বোঝা যাচ্ছে না বা জোর করে নির্দিষ্ট
পদ্ধতি চাও।

নিজে quantize করতে চাইলে **LLM Compressor** (vLLM project-এরই টুল)
ব্যবহার করা যায় — AWQ/GPTQসহ বিভিন্ন scheme-এ checkpoint বানিয়ে তারপর
`vllm serve` দিয়ে চালানো যায়। Calibration data হিসেবে Bangla text-এর
ছোট sample ব্যবহার করা ভালো, যাতে Bangla quality কম না পড়ে।

## GGUF নিয়ে নোট

vLLM-এর GGUF support আছে, তবে সেটা মূল পথ নয় এবং সব architecture/quant
type-এ সমান পরিপক্ব নয়। GGUF মডেল চালানোর জন্য llama.cpp-ই সুপারিশ করা
পথ (`gguf_guide.md`); vLLM-এ AWQ/GPTQ-ই প্রধান quantization রুট।

## BhashaForge দিয়ে মাপা

```bash
# Quality (BhashaBench)
PYTHONPATH=src python -m bhashabench.runner \
  --endpoint http://localhost:8000/v1 --model <model-or-hf-id>

# Latency / throughput (GPU memory nvidia-smi থেকে পড়ে --memory-mb দাও)
PYTHONPATH=src python -m serving.benchmark \
  --endpoint http://localhost:8000/v1 --model <model-or-hf-id> \
  --runs 5 --memory-mb <nvidia-smi থেকে পড়া MB>
```

FP16 বনাম AWQ বনাম GPTQ — প্রতিটার quality (BhashaBench / lm-eval),
latency আর memory মেপে Pareto chart-এ তুলনা করো
(`src/serving/pareto.py`)। মাপা হয়নি এমন সংখ্যা কখনো ফলাফল হিসেবে
চালানো যাবে না; demo chart-এ sample লেবেল থাকতেই হবে।
