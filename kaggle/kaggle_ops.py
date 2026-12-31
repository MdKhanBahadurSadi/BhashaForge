#!/usr/bin/env python3
"""BhashaForge Kaggle ops via Muse custom.kaggle connector helper.

Classic REST on www.kaggle.com (verified 2026-12-30):
  POST /api/v1/datasets/upload/file/{contentLength}/{lastModifiedEpochSeconds}
       multipart fileName -> {token, createUrl}; PUT bytes to createUrl
  POST /api/v1/datasets/create/new  {ownerSlug, slug, title, isPrivate,
       licenseName, files:[{token}], ...}
  POST /api/v1/kernels/push  {slug, newTitle, text, language, kernelType,
       isPrivate, enableGpu, enableInternet, datasetDataSources, ...}
  GET  /api/v1/kernels/status/{owner}/{slug}
  GET  /api/v1/kernels/output/{owner}/{slug}
Signed URLs/tokens are never printed.
"""
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.expanduser(
    "~/workspace/custom-connectors/custom.kaggle/bin"))
from kaggle import call, call_form  # noqa: E402

OWNER = "mdkhanbahadursadi"
DATASET_SLUG = "bhashaforge-training-data"
KERNEL_SLUG = "bhashaforge-sft-smoke"
ROOT = os.path.expanduser("~/workspace/bhashaforge")


def upload_file(path):
    size = os.path.getsize(path)
    mtime = int(os.path.getmtime(path))
    reg = call_form(f"/api/v1/datasets/upload/file/{size}/{mtime}",
                    {"fileName": os.path.basename(path)})
    body = reg["body"]
    if reg["status"] != 200 or not isinstance(body, dict) or "token" not in body:
        raise SystemExit(f"upload registration failed for {path}: "
                         f"status={reg['status']} body={str(body)[:500]}")
    with open(path, "rb") as fh:
        data = fh.read()
    req = urllib.request.Request(body["createUrl"], data=data, method="PUT",
                                 headers={"Content-Length": str(len(data))})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            status = r.status
    except urllib.error.HTTPError as e:
        raise SystemExit(f"PUT failed for {path}: {e.code} "
                         f"{e.read()[:500].decode('utf-8', 'replace')}")
    print(f"uploaded {os.path.basename(path)} ({size} bytes) PUT {status}")
    return body["token"]


def create_dataset():
    files = [os.path.join(ROOT, "data", n)
             for n in ("cpt.jsonl", "sft.jsonl", "dpo.jsonl")]
    tokens = [upload_file(f) for f in files]
    payload = {
        "ownerSlug": OWNER,
        "slug": DATASET_SLUG,
        "title": "BhashaForge Training Data",
        "subtitle": "Bengali CPT/SFT/DPO data pack for BhashaForge (Project 12/12)",
        "description": ("Private training data pack. cpt.jsonl: Bengali Wikipedia "
                        "(CC BY-SA) via BornoBoonon pipeline. sft.jsonl: "
                        "md-nishat-008/Bangla-Instruct subset (MIT). dpo.jsonl: "
                        "44 seed preference pairs (labelled seed)."),
        "isPrivate": True,
        "licenseName": "CC BY-SA 4.0",
        "convertToCsv": False,
        "files": [{"token": t} for t in tokens],
        "categories": [],
    }
    res = call("POST", "/api/v1/datasets/create/new", payload)
    print("create status", res["status"])
    print(json.dumps(res["body"], ensure_ascii=False)[:2000])


def push_kernel(script_path):
    with open(script_path, encoding="utf-8") as fh:
        text = fh.read()
    payload = {
        "slug": f"{OWNER}/{KERNEL_SLUG}",
        "newTitle": "BhashaForge SFT Smoke",
        "text": text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": [f"{OWNER}/{DATASET_SLUG}"],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
        "categoryIds": [],
        "machineShape": "NvidiaTeslaT4",
    }
    res = call("POST", "/api/v1/kernels/push", payload, timeout=180)
    print("push status", res["status"])
    print(json.dumps(res["body"], ensure_ascii=False)[:3000])


def kernel_status():
    res = call("POST",
               "/api/v1/kernels.KernelsApiService/GetKernelSessionStatus",
               {"userName": OWNER, "kernelSlug": KERNEL_SLUG})
    print(json.dumps(res, ensure_ascii=False)[:3000])
    return res


def kernel_output(out_dir):
    res = call("POST",
               "/api/v1/kernels.KernelsApiService/ListKernelSessionOutput",
               {"userName": OWNER, "kernelSlug": KERNEL_SLUG, "pageSize": 50})
    body = res["body"]
    print("output status", res["status"])
    if not isinstance(body, dict):
        print(str(body)[:2000])
        return
    log = body.get("log", "")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "kernel.log"), "w", encoding="utf-8") as fh:
        fh.write(log if isinstance(log, str) else json.dumps(log))
    print("log chars", len(log) if isinstance(log, str) else 0)
    for f in body.get("files", []):
        print("file:", f.get("fileName"), f.get("totalBytes"))
        url = f.get("url")
        if url:
            dest = os.path.join(out_dir, os.path.basename(f["fileName"]))
            req = urllib.request.Request(url, headers={"User-Agent": "muse/1.0"})
            with urllib.request.urlopen(req, timeout=900) as r, \
                    open(dest, "wb") as out:
                n = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    n += len(chunk)
            print("downloaded", dest, n)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "create-dataset":
        create_dataset()
    elif cmd == "push-kernel":
        push_kernel(sys.argv[2])
    elif cmd == "status":
        kernel_status()
    elif cmd == "output":
        kernel_output(sys.argv[2])
    else:
        raise SystemExit(f"unknown {cmd}")
