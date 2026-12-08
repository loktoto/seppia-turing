"""Measure one local llama.cpp slot. Requires Python 3.10+ and no packages."""
import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8090"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(URL + path, data=body, headers={"Content-Type": "application/json"})
    with http.open(req, timeout=14400) as r:
        return json.load(r)


def tokens(text, special=False):
    return api("/tokenize", dict(content=text, add_special=False, parse_special=special))["tokens"]


def records(count):
    rng = random.Random(923)
    places = "Alder Brook Cedar Drift Elm Fern Glen Heath Iris Jade Kelp Lake Moss North Oak Pine".split()
    goods = "apples beans carrots dates figs grain lemons melons olives pears rice tea".split()
    for i in range(count):
        yield (f"Shipment {i} from {rng.choice(places)} to {rng.choice(places)} carried "
               f"{rng.randrange(1, 999)} crates of {rng.choice(goods)}. "
               f"The inspection took {rng.randrange(5, 120)} minutes.\n")


def long_prompt(size):
    code = "VIOLET-783154"
    start = (f"The archive verification code is {code}. Remember this code for the final question.\n"
             "The following unrelated shipping records are background material.\n")
    end = ("\nWhat was the archive verification code at the beginning? Give the exact code first. "
           "Then write a 200-word explanation of how a warehouse can check incoming shipments.")
    marker = "INSERT_SHIPPING_RECORDS_HERE"
    template = api("/apply-template", dict(messages=[dict(role="user", content=start + marker + end)],
                                            chat_template_kwargs=dict(enable_thinking=False)))["prompt"]
    before, after = template.split(marker)
    left, right = tokens(before, True), tokens(after, True)
    middle = tokens("".join(records(size // 18 + 32)))
    need = size - len(left) - len(right)
    assert 0 < need <= len(middle)
    return left + middle[:need] + right, code


def measure(path, data):
    start = time.monotonic()
    result = api(path, data)
    elapsed = time.monotonic() - start
    t = result["timings"]
    if "choices" in result:
        msg = result["choices"][0]["message"]
        output = msg.get("content") or msg.get("reasoning_content") or ""
    else:
        output = result["content"]
    if not output.strip() or t["predicted_n"] < 1 or result.get("truncated"):
        raise RuntimeError(f"Invalid completion: {str(result)[:500]}")
    row = dict(seconds=round(elapsed, 3), timings=t, output=output,
               end_to_end_output_tps=round(t["predicted_n"] / elapsed, 2))
    print(f"{t['prompt_n']} input at {t['prompt_per_second']:.2f} t/s, "
          f"{t['predicted_n']} generated at {t['predicted_per_second']:.2f} t/s, "
          f"{elapsed:.2f} s total. {output[:100]!r}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-test", type=int, default=0, metavar="INPUT_TOKENS")
    parser.add_argument("--label", default="test")
    args = parser.parse_args()
    props = api("/props")
    context = props["default_generation_settings"]["n_ctx"]
    assert context == 262144
    report = dict(context=context, settings=json.loads((ROOT / "settings.json").read_text()),
                  build=props.get("build_info"), results=[])
    params = dict(temperature=0, seed=42, cache_prompt=False, stream=False)
    if args.context_test:
        assert 512 <= args.context_test <= context - 128
        prompt, code = long_prompt(args.context_test)
        print(f"Testing recall with {len(prompt)} input tokens", flush=True)
        row = measure("/completion", dict(prompt=prompt, n_predict=128, **params))
        row["recall"] = code in row["output"]
        row["exact_input_count"] = row["timings"]["prompt_n"] == len(prompt)
        report["results"].append(row)
        print("Recall", row["recall"], "Exact input count", row["exact_input_count"])
    else:
        tasks = [
            "Explain to a new developer how a hash table handles collisions. Use a concrete example and at least 250 words.",
            "Write a complete Python implementation of an LRU cache with type hints, comments, and unit tests.",
            "Write a 350-word original travel story about a railway engineer on a rainy island.",
        ]
        for task in tasks:
            report["results"].append(measure("/v1/chat/completions",
                dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=task)],
                     max_tokens=192, chat_template_kwargs=dict(enable_thinking=False), **params)))
        report["median_decode_tps"] = statistics.median(
            row["timings"]["predicted_per_second"] for row in report["results"])
        print(f"Median decode {report['median_decode_tps']:.2f} t/s")
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    path = dest / (time.strftime("%Y%m%d-%H%M%S-") + args.label + ".json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(path)
    if args.context_test and not (row["recall"] and row["exact_input_count"]):
        raise SystemExit("Context test did not pass both checks")


if __name__ == "__main__":
    main()
