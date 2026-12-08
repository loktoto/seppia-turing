"""Start the selected local engine, or stop only the instance started here.

The engine path, model paths, draft directory, and tokenizer are configurable through environment
variables so this file is not tied to one machine. See harness/README.md.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
STATE = ROOT / "active.json"
BASE = "http://127.0.0.1:8090"
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MODELS = Path(os.environ.get("QWEN4_MODELS", REPO.parent / "models" / "qwen" / "Qwen4-IQ4"))
MODEL = Path(os.environ.get("QWEN4_MODEL", MODELS / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))
PLE = Path(os.environ.get("QWEN4_PLE", MODELS / "Qwen4-35B-A3B-engram-Q8_0.gguf"))
DRAFT = Path(os.environ.get("QWEN4_DRAFT", REPO / "draft"))
SEPPIA_EXE = Path(os.environ.get("SEPPIA_EXE", REPO / "build" / "sm75" / "seppia.exe"))
TOKENIZER = Path(os.environ.get("QWEN4_TOKENIZER", REPO / "tokenizer" / "tokenizer-compat" / "tokenizer.json"))

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["start", "stop", "status"])
parser.add_argument("--open", action="store_true")
parser.add_argument("--profile", default="profile.json")
opts = parser.parse_args()
cfg = json.loads((ROOT / opts.profile).read_text())
env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")


def running():
    if not STATE.exists():
        return None
    state = json.loads(STATE.read_text())
    try:
        proc = psutil.Process(state["pid"])
        if abs(proc.create_time() - state["created"]) < 0.01 and proc.exe().lower() == state["exe"].lower():
            return proc
    except psutil.NoSuchProcess:
        pass
    return None


def cuda_path():
    """Put CUDA bin directories in front of PATH if CUDA_PATH is set."""
    cuda = os.environ.get("CUDA_PATH")
    if not cuda:
        return env.get("PATH", "")
    return os.pathsep.join([str(Path(cuda) / "bin"), str(Path(cuda) / "bin" / "x64"), env.get("PATH", "")])


def seppia_command():
    env["PATH"] = cuda_path()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.get("device", 0))
    env.update(cfg.get("env", {}))
    cmd = [
        str(SEPPIA_EXE), "serve", str(MODEL),
        "--ple-path", str(PLE),
        "--drafter", cfg.get("drafter", "hybrid"),
        "--drafter-path", str(DRAFT),
        "--quant", cfg.get("quant", "kv=seal2,draft=int4"),
        "--no-vision",
        "--embed-host", cfg.get("embed_host", "on"),
        "--kv-host-budget", cfg.get("kv_host_budget", "off"),
        "--prefill-chunk", str(cfg.get("prefill", 1024)),
        "--ctx", str(cfg.get("ctx", 262144)),
        "--vram-budget", str(cfg.get("vram_budget", "20gb")),
        "--qcache-dir", str(ROOT / "seppia-qcache"),
        "--host", "127.0.0.1", "--port", "8090",
        "--model-id", cfg.get("model_id", "qwen4-35b-a3b-ud-iq4_xs"),
    ]
    if cfg.get("moe_host_mb") is not None:
        cmd += ["--moe-host-mb", str(cfg["moe_host_mb"])]
    if cfg.get("min_confidence") is not None:
        cmd += ["--min-confidence", str(cfg["min_confidence"])]
    if cfg.get("no_cuda_graphs"):
        cmd += ["--no-cuda-graphs"]
    return cmd + cfg.get("extra", [])


def strata_command():
    data = ROOT / "data"
    trunk = data / "trunk.gguf"
    args = [
        "--pack", str(data / "pack"), "--native", str(trunk), "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(PLE), "--expert-profile", str(data / "expert-profile.bin"),
        "--expert-cache", "auto", "--prefill", str(cfg["prefill"]), "--vram-reserve-mib", str(cfg["reserve"]),
        "--kv", cfg["kv"], "--spec", str(cfg.get("spec", 2)), "--max-context", "262144",
        "--kv-resident", str(cfg["resident"]), "--ple-io", cfg.get("io", "mmap"),
    ] + cfg.get("extra", [])
    senv = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0", STRATA_PLE_BATCH="1", PATH=cuda_path())
    senv.update(cfg.get("env", {}))
    config = dict(
        exe=str(Path(os.environ.get("STRATA_EXE", REPO / "sm75" / "strata.exe"))),
        cwd=str(Path(os.environ.get("STRATA_TERMINAL", REPO / "strata-src" / "terminal"))),
        args=args, tokenizer=str(data / "pack" / "tokenizer"),
        model_name="qwen4-35b-a3b-ud-iq4_xs", arch="qwen4exp_q4_lite", drafting="off",
        effort="off", thinking="off", parallel=1, gpu=[0], backend="cuda",
        log=str(ROOT / "strata-engine.log"), env=senv,
        qwen4_mtp=str(data / "mtp"), qwen4_mtp_mode="on" if cfg.get("draft") else "off",
        qwen4_mtp_spec=cfg.get("draft", 0), raw_extra=cfg.get("raw_extra", []),
    )
    (ROOT / "strata.json").write_text(json.dumps(config, indent=2))
    return [sys.executable, "-B", str(Path(config["cwd"]) / "serve" / "server.py"),
            "--engine", "strata", "--config", str(ROOT / "strata.json"),
            "--host", "127.0.0.1", "--port", "8090", "--offline"]


def ninfer_command():
    exe = next((REPO / "ninfer-bin").rglob("ninfer-serve.exe"))
    cmd = [
        str(exe), str(ROOT / "data" / cfg.get("file", "qwen4-dflash2.ninfer")),
        "--ngram-table", str(ROOT / "data" / "table.ninfer"),
        "--model-id", "qwen4-35b-a3b", "--host", "127.0.0.1", "--port", "8090",
        "--max-context", "262144", "--max-concurrency", "1", "--no-thinking",
        "--kv-dtype", cfg["kv"], "--kv-resident", str(cfg["resident"]),
        "--prefill-chunk", str(cfg["prefill"]),
        "--ngram-residency", cfg.get("ngram_residency", "disk"),
    ]
    if cfg.get("spec"):
        cmd += ["--spec", cfg["spec"]]
    if cfg.get("draft") is not None:
        cmd += ["--draft-tokens", str(cfg["draft"])]
    if cfg.get("floor") is not None:
        cmd += ["--draft-min-p", str(cfg["floor"])]
    return cmd + cfg.get("extra", [])


def command():
    engine = cfg["engine"]
    if engine == "seppia":
        return seppia_command()
    if engine == "strata":
        return strata_command()
    return ninfer_command()


proc = running()
if opts.action == "stop":
    if proc:
        children = proc.children(recursive=True)
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
        psutil.wait_procs(children + [proc], timeout=10)
        print("Stopped local Qwen4.")
    else:
        print("No managed Qwen4 server is running.")
    sys.exit()

if not proc:
    if opts.action == "status":
        sys.exit("Server is stopped.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8090))
    cmd = command()
    log = ROOT / (cfg["engine"] + ".log")
    with log.open("wb") as out:
        child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    proc = psutil.Process(child.pid)
    STATE.write_text(json.dumps(dict(pid=proc.pid, created=proc.create_time(), exe=proc.exe(),
                                     profile=cfg, command=cmd), indent=2))
    print("Loading Qwen4. Startup log is", log, flush=True)

for _ in range(600):
    if not proc.is_running():
        sys.exit("The server exited. Check the engine log in " + str(ROOT))
    try:
        with CLIENT.open(BASE + "/v1/models", timeout=3) as r:
            models = json.load(r)["data"]
        if models:
            break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(1)
else:
    sys.exit("The local API did not become ready. Check the engine log.")

print(models[0]["id"], BASE)
if opts.open:
    webbrowser.open(BASE)
