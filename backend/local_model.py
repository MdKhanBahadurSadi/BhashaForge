"""Local LoRA adapter দিয়ে আসল মডেল চালানো (CPU)।

- Adapter folder খোঁজা: BHASHAFORGE_ADAPTER env, না হলে
  <repo>/outputs/strong-partial-step<N>/ (সবচেয়ে বড় N), না হলে
  <repo>/outputs/adapter/। Final adapter এলে শুধু folder বদলালেই হবে
  (বা env বসালেই হবে) — code বদলাতে হবে না।
- torch/transformers/peft না থাকলে বা adapter না থাকলে available=False;
  backend তখন লেবেলসহ demo/mock mode-এ নেমে যায়, ভেঙে পড়ে না।
- Model lazy load হয় প্রথম chat-এ; base model (Qwen2.5-1.5B-Instruct,
  ~3 GB) প্রথমবার Hugging Face থেকে নামবে। CPU inference ধীর —
  উত্তর আসতে মিনিটখানেক লাগতে পারে, UI-তে সেটা লেখা থাকে।
- Checkpoint আংশিক হলে (training চলছে) সেটা status-এ স্পষ্ট থাকে:
  step N/2000 — final model নয়।
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = os.environ.get("BHASHAFORGE_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
TOTAL_SFT_STEPS = 2000

_lock = threading.Lock()
_state: dict = {"loaded": False, "loading": False, "error": None}
_model = None
_tokenizer = None


def adapter_dir() -> Path | None:
    env = os.environ.get("BHASHAFORGE_ADAPTER", "").strip()
    if env:
        path = Path(env)
        return path if (path / "adapter_config.json").exists() else None
    outputs = ROOT / "outputs"
    if outputs.is_dir():
        candidates = []
        for child in outputs.iterdir():
            match = re.fullmatch(r"strong-partial-step(\d+)", child.name)
            if match and (child / "adapter_config.json").exists():
                candidates.append((int(match.group(1)), child))
        if candidates:
            return max(candidates)[1]
        plain = outputs / "adapter"
        if (plain / "adapter_config.json").exists():
            return plain
    # Fallback: Drive থেকে নামানো adapter Downloads-এ থাকলে (outputs-এ
    # সরানো sandbox-এ আটকালে) সেখান থেকেই চলবে; step adapter_meta.json-এ।
    downloads = Path.home() / "Downloads"
    if (downloads / "adapter_config.json").exists() and (
        downloads / "adapter_model.safetensors"
    ).exists():
        return downloads
    return None


def adapter_step(path: Path | None) -> int | None:
    if path is None:
        return None
    meta = path / "adapter_meta.json"
    if meta.exists():
        try:
            return int(json.loads(meta.read_text(encoding="utf-8"))["step"])
        except Exception:
            pass
    match = re.search(r"step(\d+)", path.name)
    return int(match.group(1)) if match else None


def deps_available() -> bool:
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    return True


def status() -> dict:
    path = adapter_dir()
    step = adapter_step(path)
    return {
        "adapter_present": path is not None,
        "adapter_dir": str(path) if path else None,
        "step": step,
        "total_steps": TOTAL_SFT_STEPS,
        "partial": step is not None and step < TOTAL_SFT_STEPS,
        "deps_available": deps_available(),
        "loaded": _state["loaded"],
        "loading": _state["loading"],
        "error": _state["error"],
        "base_model": BASE_MODEL,
        "device": "cpu",
    }


def available() -> bool:
    return adapter_dir() is not None and deps_available()


def _load() -> None:
    global _model, _tokenizer
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = adapter_dir()
    if path is None:
        raise RuntimeError("adapter folder পাওয়া যায়নি")
    _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    _model = PeftModel.from_pretrained(base, str(path))
    _model.eval()


def generate(message: str, max_new_tokens: int = 160) -> str:
    """আসল মডেলের উত্তর। ব্যর্থ হলে exception — caller mock-এ নামবে লেবেলসহ।"""
    global _model, _tokenizer
    with _lock:
        if not _state["loaded"]:
            _state["loading"] = True
            try:
                _load()
                _state["loaded"] = True
                _state["error"] = None
            except Exception as exc:
                _state["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                _state["loading"] = False
        import torch

        enc = _tokenizer.apply_chat_template(
            [{"role": "user", "content": message}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"] if hasattr(enc, "keys") else enc
        with torch.no_grad():
            out = _model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=_tokenizer.pad_token_id,
            )
        return _tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
