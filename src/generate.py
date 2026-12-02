"""
generate.py -- query every LLM with the same prompt, R independent times,
and save each raw answer untouched (for the revised paper's repeated-sampling
protocol: Reviewer 2 Comment 2, Reviewer 3 Comment 8).

Uses OpenRouter (one API key reaches OpenAI, Anthropic, DeepSeek and Meta
models). Settings match the paper: temperature 0.7, no system prompt, a fresh
conversation for every run.

    export OPENROUTER_API_KEY=sk-or-...        (Mac/Linux)
    python generate.py --check                  # which models are available?
    python generate.py --prompt prompts/universal_prompt.txt --runs 5 --tag trial1
    python generate.py --prompt prompts/parallel_prompt.txt  --runs 5 --tag cuda

Every answer is written to outputs/<tag>/<model>/run_<k>.json (full API
response, with the exact model version and timestamp) and run_<k>.txt
(the text only). Existing files are never overwritten, so the script can be
re-run safely after an interruption.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://openrouter.ai/api/v1"

# Preferred ID first, then fall-backs if the original version has been retired.
# Any substitution is printed and must be reported in the paper.
MODELS = {
    "GPT-4o": ["openai/gpt-4o", "openai/gpt-4o-2024-11-20"],
    "GPT-5.1": ["openai/gpt-5.1", "openai/gpt-5.1-chat"],
    "Claude": ["anthropic/claude-3.5-sonnet", "anthropic/claude-3.7-sonnet",
               "anthropic/claude-sonnet-4.5"],
    "DeepSeek": ["deepseek/deepseek-chat-v3-0324", "deepseek/deepseek-chat"],
    "LLaMA": ["meta-llama/llama-3.1-70b-instruct", "meta-llama/llama-3.3-70b-instruct"],
}
TEMPERATURE = 0.7


def _req(path, payload=None, key=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(API + path, data=data, method="POST" if data else "GET")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def available_ids(key):
    return {m["id"] for m in _req("/models", key=key)["data"]}


def resolve(key):
    avail = available_ids(key)
    chosen = {}
    for name, ids in MODELS.items():
        pick = next((i for i in ids if i in avail), None)
        chosen[name] = pick
        note = "" if pick == ids[0] else ("  <-- SUBSTITUTE, report in paper" if pick else "  <-- NOT AVAILABLE")
        print(f"{name:9s} -> {pick}{note}")
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only list which models are available")
    ap.add_argument("--prompt", help="one prompt file sent to every model")
    ap.add_argument("--prompt-dir", help="folder with one prompt per model: <Model>.txt (refinement rounds)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--tag", default="trial1")
    ap.add_argument("--only", nargs="*", help="limit to these model names, e.g. --only Claude LLaMA")
    a = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY first (see README).")
    chosen = resolve(key)
    if a.check:
        return
    if bool(a.prompt) == bool(a.prompt_dir):
        sys.exit("Give either --prompt or --prompt-dir.")
    if a.prompt:
        shared = open(a.prompt, encoding="utf-8").read()
        if "PASTE THE EXACT TEXT" in shared:
            sys.exit(f"{a.prompt} still contains the placeholder; paste the real prompt first.")

    for name, model_id in chosen.items():
        if a.only and name not in a.only:
            continue
        if not model_id:
            print(f"skip {name}: no available version")
            continue
        if a.prompt_dir:
            pfile = os.path.join(a.prompt_dir, f"{name}.txt")
            if not os.path.exists(pfile):
                print(f"skip {name}: no {pfile}")
                continue
            prompt = open(pfile, encoding="utf-8").read()
        else:
            pfile, prompt = a.prompt, shared
        out_dir = os.path.join("outputs", a.tag, name)
        os.makedirs(out_dir, exist_ok=True)
        for k in range(1, a.runs + 1):
            jpath = os.path.join(out_dir, f"run_{k}.json")
            if os.path.exists(jpath):
                print(f"{name} run {k}: exists, skipping")
                continue
            payload = {"model": model_id, "temperature": TEMPERATURE,
                       "messages": [{"role": "user", "content": prompt}]}
            for attempt in range(3):
                try:
                    resp = _req("/chat/completions", payload, key)
                    break
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"  retry {attempt + 1}: {e}")
                    time.sleep(10)
            else:
                print(f"{name} run {k}: FAILED, re-run the script later")
                continue
            resp["_request"] = {"requested_model": model_id, "temperature": TEMPERATURE,
                                "prompt_file": pfile, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with open(jpath, "w", encoding="utf-8") as f:
                json.dump(resp, f, indent=1, ensure_ascii=False)
            text = resp["choices"][0]["message"]["content"]
            with open(jpath[:-5] + ".txt", "w", encoding="utf-8") as f:
                f.write(text)
            print(f"{name} run {k}: saved ({resp.get('model')})")
    print("\nDone. Zip the 'outputs' folder and send it to Claude.")


if __name__ == "__main__":
    main()
