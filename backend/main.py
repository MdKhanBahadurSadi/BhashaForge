"""BhashaForge demo backend (FastAPI).

- কোনো heavy module import করে না; শুধু নিজের demo_data থেকে পড়ে।
- BHASHAFORGE_ENDPOINT env থাকলে /api/chat সেখানে (OpenAI-compatible)
  forward করে — তখন mode="live"।
- না থাকলে স্পষ্ট লেবেলসহ demo/mock উত্তর — mode="demo"।
- Sample ফলাফল সবসময় "sample": true লেবেলসহ যায়; Strong training
  Colab-এ চলছে, benchmark run এখনো হয়নি।
"""
from __future__ import annotations

import os

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:  # uvicorn backend.main:app (repo root থেকে) ও uvicorn main:app (backend/ থেকে) — দুটোই চলবে
    from . import demo_data, local_model
except ImportError:  # pragma: no cover
    import demo_data  # type: ignore[no-redef]
    import local_model  # type: ignore[no-redef]

app = FastAPI(title="BhashaForge Demo API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def endpoint() -> str | None:
    value = os.environ.get("BHASHAFORGE_ENDPOINT", "").strip()
    return value or None


def mode() -> str:
    if endpoint():
        return "live"
    if local_model.available():
        return "partial" if local_model.status()["partial"] else "local"
    return "demo"


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "mode": mode(), "service": "bhashaforge-demo",
            "local_model": local_model.status()}


@app.get("/api/overview")
def overview() -> dict:
    return {
        "project": "BhashaForge",
        "tagline_bn": "বাংলা মডেল নয়, বাংলায় প্রমাণিত মডেল",
        "mode": mode(),
        "honest_note_bn": "Smoke training সফল (loss 0.911), Strong run Colab-এ চলছে (CPT শেষ, SFT চলছে)। Chat-এ আংশিক checkpoint থাকলে সেটা আসল মডেলের উত্তর তবে final নয়; benchmark/pareto সংখ্যা sample — measured নয়।",
        "local_model": local_model.status(),
        "training": {
            "smoke": {"status": "done", "loss": 0.911, "rows": 500, "gpu": "Tesla T4"},
            "strong": {"status": "running", "started": "2026-12-31 11:08 Asia/Dhaka",
                       "cpt": "done (232 step)", "sft": "running (16,000 row x 2 epoch, 2,000 step)",
                       "note_bn": "সর্বশেষ যাচাই 13:44 — SFT চলছে, হুবহু step live নয়।"},
            "max": {"status": "planned-v2", "note_bn": "7B Max recipe তৈরি, v2 পরিকল্পনা।"},
        },
        "stages": demo_data.PIPELINE_STAGES,
    }


@app.get("/api/bhashabench")
def bhashabench() -> dict:
    return demo_data.BHASHABENCH_SAMPLE


@app.get("/api/pareto")
def pareto() -> dict:
    return demo_data.PARETO_SAMPLE


@app.get("/api/tokenizer-audit")
def tokenizer_audit() -> dict:
    return demo_data.TOKENIZER_AUDIT_SAMPLE


class ChatRequest(BaseModel):
    message: str


def demo_reply(message: str) -> str:
    text = message.lower()
    for keywords, reply in demo_data.DEMO_CHAT_RULES:
        if any(keyword.lower() in text for keyword in keywords):
            return reply
    return demo_data.DEMO_CHAT_DEFAULT


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict:
    if not endpoint() and local_model.available():
        from fastapi.concurrency import run_in_threadpool

        st = local_model.status()
        try:
            reply = await run_in_threadpool(local_model.generate, request.message)
            step = st["step"]
            note = (
                f"আংশিক checkpoint — SFT step {step}/{st['total_steps']}, training এখনো চলছে। "
                "এটা final model নয়; CPU-তে চলছে বলে উত্তর ধীর।"
                if st["partial"]
                else "Local adapter দিয়ে আসল মডেলের উত্তর (CPU, ধীর হতে পারে)।"
            )
            return {"reply": reply, "mode": "partial" if st["partial"] else "local",
                    "note_bn": note, "step": step, "total_steps": st["total_steps"]}
        except Exception as exc:  # আসল মডেল ব্যর্থ হলে mock-কে আসল বলে চালিয়ো না
            return {"reply": demo_reply(request.message), "mode": "demo",
                    "note_bn": f"Local model চালানো যায়নি ({type(exc).__name__}) — তাই demo/mock উত্তর। এটা আসল মডেল নয়।",
                    "error": str(exc)}
    url = endpoint()
    if not url:
        return {
            "reply": demo_reply(request.message),
            "mode": "demo",
            "note_bn": demo_data.DEMO_CHAT_NOTE_BN,
        }

    # OpenAI-compatible endpoint-এ forward (যেমন vLLM / Ollama / LM Studio)।
    model = os.environ.get("BHASHAFORGE_MODEL", "bhashaforge")
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("BHASHAFORGE_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": request.message}],
    }
    try:
        # trust_env=False: local endpoint যেন system proxy দিয়ে না যায়
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        reply = data["choices"][0]["message"]["content"]
        return {"reply": reply, "mode": "live", "model": model}
    except Exception as exc:  # endpoint ভুল/বন্ধ থাকলে সৎভাবে জানাও, mock-কে live বলে চালিয়ো না
        return {
            "reply": demo_reply(request.message),
            "mode": "demo",
            "note_bn": f"Live endpoint-এ পৌঁছানো যায়নি ({type(exc).__name__}) — তাই demo/mock উত্তর দেওয়া হলো। এটা আসল মডেল নয়।",
            "error": str(exc),
        }
