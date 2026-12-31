#!/usr/bin/env python3
"""BhashaForge demo এক command-এ চালু করো:

    python start.py

প্রথমবার backend-এর virtualenv ও frontend-এর node_modules তৈরি হবে।
তারপর backend (http://127.0.0.1:8000) ও frontend (http://localhost:5173)
একসঙ্গে চলবে। বন্ধ করতে Ctrl+C।

আসল (serve করা) মডেল থাকলে BHASHAFORGE_ENDPOINT env বসালে chat live
mode-এ যাবে; না হলে স্পষ্ট লেবেলসহ demo/mock উত্তর আসবে।
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
IS_WINDOWS = os.name == "nt"


def venv_python() -> Path:
    if IS_WINDOWS:
        return BACKEND / ".venv" / "Scripts" / "python.exe"
    return BACKEND / ".venv" / "bin" / "python"


def run_checked(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=str(cwd), check=True)


def ensure_backend() -> Path:
    python = venv_python()
    if not python.exists():
        print("Backend virtualenv তৈরি হচ্ছে (প্রথমবার)...")
        run_checked([sys.executable, "-m", "venv", str(BACKEND / ".venv")], ROOT)
    probe = subprocess.run(
        [str(python), "-c", "import fastapi, uvicorn, httpx, yaml"],
        capture_output=True,
    )
    if probe.returncode != 0:
        print("Backend dependencies বসানো হচ্ছে (প্রথমবার একটু সময় লাগবে)...")
        run_checked([str(python), "-m", "pip", "install", "--upgrade", "pip"], BACKEND)
        run_checked(
            [str(python), "-m", "pip", "install", "-r", str(BACKEND / "requirements.txt")],
            BACKEND,
        )
    return python


def adapter_present() -> bool:
    if os.environ.get("BHASHAFORGE_ADAPTER"):
        return True
    outputs = ROOT / "outputs"
    if outputs.is_dir() and any(
        (child / "adapter_config.json").exists() for child in outputs.iterdir() if child.is_dir()
    ):
        return True
    downloads = Path.home() / "Downloads"
    return (downloads / "adapter_config.json").exists() and (
        downloads / "adapter_model.safetensors"
    ).exists()


def ensure_local_model_deps(python: Path) -> None:
    """Adapter থাকলে CPU inference-এর dependency বসাও; ব্যর্থ হলে mock mode।"""
    if not adapter_present():
        return
    probe = subprocess.run(
        [str(python), "-c", "import torch, transformers, peft"], capture_output=True
    )
    if probe.returncode == 0:
        print("Local adapter পাওয়া গেছে — chat আসল (আংশিক) মডেলে চলবে, CPU-তে ধীর হতে পারে।")
        print("প্রথম chat-এ base model (~3 GB) Hugging Face থেকে নামবে।\n")
        return
    print("Local adapter আছে কিন্তু torch/transformers/peft নেই — বসানো হচ্ছে (প্রথমবার সময় লাগবে)...")
    try:
        run_checked(
            [str(python), "-m", "pip", "install", "--index-url",
             "https://download.pytorch.org/whl/cpu", "torch"],
            BACKEND,
        )
        run_checked(
            [str(python), "-m", "pip", "install", "-r",
             str(BACKEND / "requirements-local-model.txt")],
            BACKEND,
        )
        print("Local model dependency তৈরি। প্রথম chat-এ base model (~3 GB) নামবে।\n")
    except Exception as exc:  # dependency না বসলেও app mock mode-এ চলুক
        print(f"Local model dependency বসানো যায়নি ({exc}) — chat demo/mock mode-এ চলবে।\n")


def ensure_frontend() -> str:
    npm = shutil.which("npm.cmd" if IS_WINDOWS else "npm") or shutil.which("npm")
    if not npm:
        raise SystemExit("Node.js/npm পাওয়া যায়নি। https://nodejs.org থেকে Node LTS বসাও।")
    if not (FRONTEND / "node_modules").exists():
        print("Frontend dependencies বসানো হচ্ছে (প্রথমবার একটু সময় লাগবে)...")
        run_checked([npm, "install"], FRONTEND)
    return npm


def open_browser_later() -> None:
    time.sleep(4)
    webbrowser.open("http://localhost:5173")


def main() -> int:
    python = ensure_backend()
    ensure_local_model_deps(python)
    npm = ensure_frontend()

    if os.environ.get("BHASHAFORGE_ENDPOINT"):
        print("\nBHASHAFORGE_ENDPOINT পাওয়া গেছে — chat LIVE mode-এ চলবে।\n")
    else:
        if adapter_present():
            print("\nLocal adapter দিয়ে chat চলবে (আংশিক checkpoint হলে UI-তে লেবেল থাকবে)।\n")
        else:
            print("\nBHASHAFORGE_ENDPOINT বসানো নেই — chat DEMO mode-এ চলবে (mock উত্তর, আসল মডেল নয়)।")
            print("আসল মডেল serve করে BHASHAFORGE_ENDPOINT বসালে chat live হবে।\n")

    backend = subprocess.Popen(
        [str(python), "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BACKEND),
    )
    frontend = subprocess.Popen([npm, "run", "dev"], cwd=str(FRONTEND))
    threading.Thread(target=open_browser_later, daemon=True).start()
    print("\nBhashaForge চালু হচ্ছে: http://localhost:5173  (বন্ধ করতে Ctrl+C)\n")
    try:
        while True:
            if backend.poll() is not None:
                print("Backend বন্ধ হয়ে গেছে।")
                return backend.returncode or 1
            if frontend.poll() is not None:
                print("Frontend বন্ধ হয়ে গেছে।")
                return frontend.returncode or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nবন্ধ করা হচ্ছে...")
        return 0
    finally:
        for proc in (frontend, backend):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend, backend):
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
