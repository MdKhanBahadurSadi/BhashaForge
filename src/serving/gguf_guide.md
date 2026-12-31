# GGUF conversion + llama-server গাইড (llama.cpp)

GGUF হলো [llama.cpp](https://github.com/ggml-org/llama.cpp)-এর মডেল ফরম্যাট।
সুবিধা: CPU-তেও চলে, Windows-এ সরাসরি চলে (vLLM-এর মতো WSL2 লাগে না),
আর `llama-server` OpenAI-compatible endpoint দেয় — ফলে BhashaBench আর
serving benchmark দুটোই একইভাবে চালানো যায়।

## ১. llama.cpp পাওয়া

- সবচেয়ে সহজ: llama.cpp-এর GitHub Releases থেকে Windows-এর prebuilt
  binary (`llama-*-bin-win-*.zip`) নামাও। CUDA build নিলে NVIDIA GPU
  ব্যবহার করা যাবে; CPU build সব মেশিনে চলে।
- অথবা source থেকে build করো (CMake লাগবে)।

## ২. HF checkpoint → GGUF

llama.cpp repo clone করে conversion script চালাও:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
pip install -r requirements.txt

# প্রথমে f16 GGUF বানাও
python convert_hf_to_gguf.py <path-to-hf-checkpoint> \
  --outfile model-f16.gguf --outtype f16
```

`<path-to-hf-checkpoint>` হলো merged মডেলের ফোল্ডার (LoRA adapter নয় —
আগে base-এর সাথে merge করে নিতে হবে)।

## ৩. Quantize: Q8_0 আর Q4_K_M

```bash
# প্রায় lossless, বড় ফাইল
./llama-quantize model-f16.gguf model-Q8_0.gguf Q8_0

# ছোট ফাইল, সামান্য quality drop — সাধারণত সেরা balance
./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
```

(Windows-এ binary-র নাম `llama-quantize.exe`।)

মোটামুটি ধারণা (আসল সংখ্যা মডেলভেদে বদলায়, মেপে নিতে হবে):
Q8_0 ≈ প্রতি parameter ~১ byte, Q4_K_M ≈ প্রতি parameter ~০.৫–০.৬ byte।

## ৪. llama-server চালানো (OpenAI-compatible)

```bash
./llama-server -m model-Q4_K_M.gguf --host 127.0.0.1 --port 8080
# GPU থাকলে layer offload: -ngl 99
```

Endpoint: `http://127.0.0.1:8080/v1` — OpenAI-compatible
`/v1/chat/completions` সাপোর্ট করে।

## ৫. BhashaForge দিয়ে মাপা

```bash
# Quality (BhashaBench)
PYTHONPATH=src python -m bhashabench.runner \
  --endpoint http://127.0.0.1:8080/v1 --model local-gguf

# Latency / throughput (memory হাতে মেপে --memory-mb দাও)
PYTHONPATH=src python -m serving.benchmark \
  --endpoint http://127.0.0.1:8080/v1 --model local-gguf \
  --runs 5 --memory-mb <Task Manager থেকে পড়া MB>
```

Q8_0 আর Q4_K_M — দুটোর জন্যই একইভাবে মেপে quality/latency/memory
Pareto chart-এ বসাও (`src/serving/pareto.py`)। Sample সংখ্যা দিয়ে
chart বানালে সেটা demo হিসেবে লেবেল থাকতেই হবে।
