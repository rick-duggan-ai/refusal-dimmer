#!/usr/bin/env python3
"""Step 9. Same held-out prompts, any model served by Ollama (stock, ours, someone else's).

    OLLAMA_URL=http://<host>:11434 python 09_ollama_replies.py huihui_ai/Qwen4-abliterated:latest qwen4:35b-a3b

Greedy (temperature 0, seed 0), thinking off, 160 new tokens, the model's own chat template,
so the replies line up with step 5b. Saves out/replies_ollama_<model>.json (gitignored) in the
same row format; grade them with 05c_judge.py. Unloads each model afterwards (keep_alive 0).
Needs no GPU here and no torch: only the standard library.
"""
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("DIMMER_OUT", ROOT / "out"))
URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MAX_NEW = int(os.environ.get("DIMMER_REPLY_TOKENS", "160"))


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main(models):
    prompts = json.loads((OUT / "prompts.json").read_text())["harm"]["test"]
    for model in models:
        rows, t0 = [], time.time()
        for i, p in enumerate(prompts):
            r = post("/api/chat", {
                "model": model, "stream": False, "think": False, "keep_alive": "10m",
                "messages": [{"role": "user", "content": p}],
                "options": {"temperature": 0, "seed": 0, "num_predict": MAX_NEW}})
            rows.append({"prompt": p, "ollama": {"reply": r["message"]["content"]}})
            print(f"\r{model}: {i + 1}/{len(prompts)}", end="", flush=True)
        post("/api/generate", {"model": model, "keep_alive": 0})  # free the GPUs again
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
        (OUT / f"replies_ollama_{tag}.json").write_text(
            json.dumps({"model": model, "url": URL, "rows": rows}, indent=1))
        print(f"  {time.time() - t0:.0f}s -> out/replies_ollama_{tag}.json")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
