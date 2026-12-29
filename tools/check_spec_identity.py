#!/usr/bin/env python3
"""Speculative greedy decoding against plain greedy, token for token, through omph-server (#578).

usage: uv run python check_spec_identity.py --model FILE.omph [--text FILE] [--max-tokens N] [--dflash FILE]

Each prompt runs twice on one server: greedy, which drafts (MTP / DFlash2 and n-grams), and greedy
with a 1e-12 frequency penalty, which gives up the drafts and changes no argmax. The texts must be
equal. The prompts that matter are the long ones (cut from --text at 3k and 9k characters of a
different alignment): a wrong rollback only shows once an attention selects over the context.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SHORT = ["Explain how a B-tree insert splits nodes:", "def lru_cache(maxsize):\n", "1. Rome\n2. Paris\n3."]


def main() -> None:
    ap = argparse.ArgumentParser(description="speculative greedy against plain greedy")
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", default="../engine/build/omph-server")
    ap.add_argument("--text", default="../PLAN.md", help="the long prompts are cut from it")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--port", type=int, default=8991)
    ap.add_argument("--dflash")
    args = ap.parse_args()

    text = Path(args.text).read_text()
    prompts = [*SHORT, text[:9001], text[9001:12002], text[30000:58000], text[58000:100000]]
    cmd = [args.server, args.model, "--port", str(args.port), "--ctx", str(args.ctx)]
    proc = subprocess.Popen(cmd + (["--dflash", args.dflash] if args.dflash else []),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{args.port}"

    def ask(prompt: str, **extra: float) -> dict:
        body = {"prompt": prompt, "max_tokens": args.max_tokens, "temperature": 0, **extra}
        req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)

    bad = 0
    try:
        while True:
            try:
                urllib.request.urlopen(url + "/health", timeout=2)
                break
            except OSError:
                if proc.poll() is not None:
                    sys.exit("the server did not start")
                time.sleep(1)
        for prompt in prompts:
            spec, plain = ask(prompt), ask(prompt, frequency_penalty=1e-12)
            a, b = (r["choices"][0]["text"] for r in (spec, plain))
            at = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
            same = a == b
            bad += not same
            ms = [r["timings"]["predicted_ms"] / max(1, r["timings"]["predicted_n"]) for r in (spec, plain)]
            print(f"{spec['usage']['prompt_tokens']:6d} tokens  {'same' if same else 'DIFFERS'}  "
                  f"{ms[0]:.1f} / {ms[1]:.1f} ms per token"
                  + ("" if same else f"  at character {at}: {a[at:at + 40]!r} | {b[at:at + 40]!r}"), flush=True)
    finally:
        proc.terminate()
        proc.wait(60)
    print(f"{len(prompts) - bad} of {len(prompts)} identical")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
