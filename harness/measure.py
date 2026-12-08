"""Time real streamed chat completions against the local server.

Run with the server up (harness/local.py start). Short mode runs three tasks; --long builds a
needle-in-haystack prompt of approximately N tokens and verifies exact recall.

    python harness/measure.py short --repeat 2
    python harness/measure.py 16k --long 16000
    python harness/measure.py 256k --long 261000

The --long path needs a tokenizer. It uses, in order:
  1. the `tokenizers` package on $QWEN4_TOKENIZER (default tokenizer/tokenizer-compat/tokenizer.json)
  2. `strata_tokenizer` from a sibling Strata checkout, if present
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from benchmark import records

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

p = argparse.ArgumentParser()
p.add_argument("label")
p.add_argument("--long", type=int, default=0, help="Approximate input size, including chat formatting")
p.add_argument("--port", type=int, default=8090)
p.add_argument("--repeat", type=int, default=1)
p.add_argument("--max-tokens", type=int, default=0)
a = p.parse_args()

url = f"http://127.0.0.1:{a.port}"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with client.open(url + "/v1/models", timeout=30) as r:
    models = json.load(r)
model = models["data"][0]["id"]

tasks = [
    "Explain to a new developer how a hash table handles collisions. Use a concrete example and at least 250 words.",
    "Write a complete Python implementation of an LRU cache with type hints, comments, and unit tests.",
    "Write a 350-word original travel story about a railway engineer on a rainy island.",
]
code = "VIOLET-783154"


def load_tokenizer():
    path = Path(os.environ.get("QWEN4_TOKENIZER", ROOT / "tokenizer" / "tokenizer-compat" / "tokenizer.json"))
    if path.exists():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(path))

            class Wrap:
                def encode(self, text):
                    return tok.encode(text, add_special_tokens=False).ids

                def decode(self, ids):
                    return tok.decode(ids, skip_special_tokens=True)

            return Wrap()
        except ImportError:
            pass
    try:
        sys.path.insert(0, str(ROOT.parent / "strata-src" / "terminal" / "tools"))
        from strata_tokenizer import Tokenizer

        return Tokenizer.from_hf(path, pre="qwen4")
    except Exception as exc:  # noqa: BLE001 - report the real reason
        raise SystemExit(
            "measure.py --long needs a tokenizer. Install `tokenizers` and set QWEN4_TOKENIZER to a "
            f"tokenizer.json, or provide strata_tokenizer. Tried {path}: {exc}"
        )


if a.long:
    tok = load_tokenizer()
    intro = (
        f"The archive verification code is {code}. Remember this code for the final question.\n"
        "The following unrelated shipping records are background material.\n"
    )
    end = (
        "\nWhat was the archive verification code at the beginning? Give the exact code first. "
        "Then write a 200-word explanation of how a warehouse can check incoming shipments."
    )
    n = a.long - len(tok.encode(intro + end)) - 48
    ids = tok.encode("".join(records(a.long // 18 + 32)))
    assert 0 < n <= len(ids), (n, len(ids))
    tasks = [intro + tok.decode(ids[:n]) + end]

report = dict(label=a.label, models=models, results=[])
dest = ROOT / "results" / (time.strftime("%Y%m%d-%H%M%S-") + a.label + ".json")
dest.parent.mkdir(exist_ok=True)

for prompt in tasks * a.repeat:
    body = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        max_tokens=a.max_tokens or (128 if a.long else 192),
        stream=True,
        stream_options=dict(include_usage=True),
        chat_template_kwargs=dict(enable_thinking=False),
    )
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    print("Sending", len(prompt), "characters to", model, flush=True)
    start = time.perf_counter()
    first = last = None
    usage = timings = None
    output = ""
    try:
        with client.open(req, timeout=14400) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                usage = event.get("usage") or usage
                timings = event.get("timings") or timings
                for choice in event.get("choices") or []:
                    delta = choice.get("delta", {})
                    text = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if text:
                        last = time.perf_counter()
                        first = first or last
                        output += text
    except urllib.error.HTTPError as exc:
        print(exc.read()[:1000])
        raise
    elapsed = time.perf_counter() - start
    if not usage or not output or last <= first:
        raise RuntimeError((usage, output[:150], timings))
    count = usage["completion_tokens"]
    row = dict(
        usage=usage,
        server_timings=timings,
        first_token_seconds=first - start,
        total_seconds=elapsed,
        streamed_decode_tps=(count - 1) / (last - first),
        end_to_end_output_tps=count / elapsed,
        output=output,
    )
    if a.long:
        row["recall"] = code in output
        row["length_ok"] = abs(usage["prompt_tokens"] - a.long) < 128
    report["results"].append(row)
    report["median_streamed_decode_tps"] = statistics.median(x["streamed_decode_tps"] for x in report["results"])
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(usage, round(first - start, 3), "s to first text,",
          round(row["streamed_decode_tps"], 2), "t/s", repr(output[:95]), flush=True)
    if a.long and not (row["recall"] and row["length_ok"]):
        raise SystemExit("Recall or length check failed")

print("Median streamed decode", round(report["median_streamed_decode_tps"], 2), dest)
