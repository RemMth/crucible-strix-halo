#!/usr/bin/env python3
"""PIA2 A/B speed and quality bench for SlimWise decode-only MoE expert skip.

Starts one `crucible serve` at a time on port 8089. Does not touch mistral.service.

  python3 tools/bench_slimwise_decode.py --checkpoint /path/to/NemoChonk \\
      --repo-root . --out slimwise.json
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8089
NATIVE_TOP_K = 10  # NemoChonk schema.h kTop
SPEED_PROMPT = "Write a compact Python function that returns the nth Fibonacci number."
PREFILL_SEED = "The history of computing spans vacuum tubes, transistors, integrated circuits, and warehouse-scale accelerators. "


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo-root", required=True)
    p.add_argument("--plugin-dir", default=None)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args()


def http_json(method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_ready(proc, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during startup ({proc.returncode})")
        try:
            http_json("GET", "/v1/models", timeout=2)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionRefusedError, socket.timeout):
            time.sleep(0.25)
    raise TimeoutError("server startup exceeded 900 seconds")


def port_busy():
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((HOST, PORT)) == 0


def build(repo: Path):
    subprocess.check_call(["make", "-C", str(repo), "crucible"])
    subprocess.check_call(["make", "-C", str(repo), "build/lib/libcrucible_nemochonk.so"])


def serve_cmd(repo: Path, checkpoint: Path, plugin_dir: Path, extra):
    binary = repo / "build" / "crucible"
    if not binary.is_file():
        binary = repo / "crucible"
    cmd = [
        str(binary), "serve", str(checkpoint),
        "--host", HOST, "--port", str(PORT),
        "--streams", "8", "--ctx", "16384",
        "--no-vision", "--no-update-check",
        *extra,
    ]
    env = os.environ.copy()
    env["CRUCIBLE_PLUGIN_DIR"] = str(plugin_dir)
    return cmd, env


def start_server(repo, checkpoint, plugin_dir, extra):
    if port_busy():
        raise RuntimeError(f"port {PORT} is already in use")
    cmd, env = serve_cmd(repo, checkpoint, plugin_dir, extra)
    log = open(os.devnull, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        wait_ready(proc)
    except Exception:
        stop_server(proc)
        log.close()
        raise
    return proc, log


def stop_server(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def complete(prompt, max_tokens, temperature, spec=None):
    body = {
        "model": "crucible",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 42,
        "stream": False,
    }
    if spec is not None:
        body["spec"] = spec
    t0 = time.perf_counter()
    reply = http_json("POST", "/v1/chat/completions", body)
    elapsed = time.perf_counter() - t0
    choice = reply["choices"][0]
    text = choice["message"].get("content") or ""
    usage = reply.get("usage") or {}
    n = int(usage.get("completion_tokens") or 0)
    timings = reply.get("timings") or {}
    predicted_ms = timings.get("predicted_ms")
    prompt_n = int(usage.get("prompt_tokens") or 0)
    prompt_ms = timings.get("prompt_ms")
    decode_tok_s = None
    if predicted_ms and n > 1:
        decode_tok_s = 1000.0 * (n - 1) / float(predicted_ms)
    elif elapsed > 0 and n > 1:
        decode_tok_s = (n - 1) / elapsed
    prefill_tok_s = None
    if prompt_ms and prompt_n:
        prefill_tok_s = 1000.0 * prompt_n / float(prompt_ms)
    return {
        "text": text,
        "completion_tokens": n,
        "prompt_tokens": prompt_n,
        "elapsed_s": elapsed,
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "finish_reason": choice.get("finish_reason"),
    }


def concurrent_tok_s(n, prompt, max_tokens, temperature):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(lambda _: complete(prompt, max_tokens, temperature), range(n)))
    elapsed = time.perf_counter() - t0
    tokens = sum(r["completion_tokens"] for r in rows)
    return (tokens / elapsed) if elapsed > 0 else 0.0, rows


def prefill_prompt(target_tokens=8192):
    # ~4 chars/token is conservative; the server reports the true prompt length.
    reps = max(1, (target_tokens * 4) // len(PREFILL_SEED))
    return (PREFILL_SEED * reps) + "\nSummarize the passage in one sentence."


QUALITY_TASKS = [
    {
        "name": "math",
        "prompt": "What is 17 * 19? Reply with only the integer.",
        "check": lambda t: "323" in t.replace(",", ""),
    },
    {
        "name": "python_fix",
        "prompt": "Fix this Python so it returns the sum of a list:\n\ndef total(xs)\n    return sum(xs)\n\nReply with only the corrected function.",
        "check": lambda t: "def total" in t and "return sum(xs)" in t and "def total(xs):" in t.replace(" ", ""),
    },
    {
        "name": "json",
        "prompt": 'Return only a JSON object with keys "ok" (boolean true) and "n" (integer 3). No markdown.',
        "check": lambda t: _json_ok(t),
    },
    {
        "name": "logic",
        "prompt": "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Reply yes or no only.",
        "check": lambda t: t.strip().lower().startswith("yes"),
    },
    {
        "name": "french_summary",
        "prompt": "Résume en une phrase: Les abeilles pollinisent les fleurs et produisent du miel. Réponds uniquement en français.",
        "check": lambda t: any(w in t.lower() for w in ("abeille", "miel", "pollinis")),
    },
    {
        "name": "extraction",
        "prompt": "Extract the email only: Contact Marie at marie.curie@example.com before Friday.",
        "check": lambda t: "marie.curie@example.com" in t.lower(),
    },
]


def _json_ok(text):
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[-1]
    try:
        obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except Exception:
        return False
    return obj.get("ok") is True and obj.get("n") == 3


def run_quality():
    results = []
    passed = 0
    for task in QUALITY_TASKS:
        row = complete(task["prompt"], 128, 0.0, spec=0)
        ok = bool(task["check"](row["text"]))
        passed += int(ok)
        results.append({"name": task["name"], "pass": ok, "text": row["text"]})
    return passed, results


def measure_speed():
    complete(SPEED_PROMPT, 16, 0.0, spec=0)  # warmup
    solo_t0 = complete(SPEED_PROMPT, 128, 0.0)
    solo_normal = complete(SPEED_PROMPT, 128, 0.7)
    c4, _ = concurrent_tok_s(4, SPEED_PROMPT, 64, 0.0)
    c8, _ = concurrent_tok_s(8, SPEED_PROMPT, 64, 0.0)
    prefill = complete(prefill_prompt(), 8, 0.0, spec=0)
    return {
        "solo_t0": solo_t0["decode_tok_s"],
        "solo_normal_t": solo_normal["decode_tok_s"],
        "c4_agg": c4,
        "c8_agg": c8,
        "prefill_8k": prefill["prefill_tok_s"],
        "prefill_prompt_tokens": prefill["prompt_tokens"],
        "solo_t0_text": solo_t0["text"],
    }


def configs():
    k = NATIVE_TOP_K
    return [
        ("baseline_off", ["--decode-expert-top-k", "0", "--decode-expert-min-weight", "0"]),
        (f"top_k_{k-1}", ["--decode-expert-top-k", str(k - 1), "--decode-expert-min-weight", "0"]),
        (f"top_k_{round(2 * k / 3)}", ["--decode-expert-top-k", str(round(2 * k / 3)), "--decode-expert-min-weight", "0"]),
        ("min_weight_0.25", ["--decode-expert-top-k", "0", "--decode-expert-min-weight", "0.25", "--decode-expert-min-k", "2"]),
        ("min_weight_0.40", ["--decode-expert-top-k", "0", "--decode-expert-min-weight", "0.40", "--decode-expert-min-k", "2"]),
    ]


def pct(new, base):
    if not base:
        return None
    return 100.0 * (new - base) / base


def main():
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    plugin_dir = Path(args.plugin_dir).resolve() if args.plugin_dir else repo / "build" / "lib"
    if not args.skip_build:
        build(repo)
    report = {"native_top_k": NATIVE_TOP_K, "port": PORT, "configs": {}}
    baseline_text = None
    baseline_quality = None
    for name, extra in configs():
        print(f"== {name} {' '.join(extra)}", flush=True)
        proc, log = start_server(repo, checkpoint, plugin_dir, extra)
        try:
            speed = measure_speed()
            q_score, q_rows = run_quality()
            exact = None
            if name == "baseline_off":
                baseline_text = speed["solo_t0_text"]
                again = complete(SPEED_PROMPT, 128, 0.0)
                exact = again["text"] == baseline_text
                baseline_quality = [r["text"] for r in q_rows]
            else:
                exact = None
            report["configs"][name] = {
                "flags": extra,
                "speed": {k: speed[k] for k in ("solo_t0", "solo_normal_t", "c4_agg", "c8_agg", "prefill_8k", "prefill_prompt_tokens")},
                "quality_score": q_score,
                "quality": q_rows,
                "baseline_self_exact": exact,
            }
        finally:
            stop_server(proc)
            log.close()
    base = report["configs"]["baseline_off"]
    print()
    print(f"{'config':<18} {'solo_t0':>8} {'spd%':>7} {'c4':>8} {'c8':>8} {'prefill':>8} {'pf%':>7} {'qual':>6} {'exact':>6}")
    for name, row in report["configs"].items():
        sp = row["speed"]
        print(
            f"{name:<18} {sp['solo_t0'] or 0:8.2f} {pct(sp['solo_t0'] or 0, base['speed']['solo_t0'] or 0) or 0:7.1f} "
            f"{sp['c4_agg'] or 0:8.2f} {sp['c8_agg'] or 0:8.2f} {sp['prefill_8k'] or 0:8.2f} "
            f"{pct(sp['prefill_8k'] or 0, base['speed']['prefill_8k'] or 0) or 0:7.1f} "
            f"{row['quality_score']}/6 "
            f"{'' if row['baseline_self_exact'] is None else str(row['baseline_self_exact']):>6}"
        )
        if baseline_quality is not None and name != "baseline_off":
            row["quality_matches_baseline"] = [r["text"] for r in row["quality"]] == baseline_quality
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
