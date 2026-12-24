#!/usr/bin/env python3
"""PIA2 A/B benchmark for the Rust TTFT optimizations.

Self-contained (stdlib only). Default port 8089. Never touches mistral.service.

Same-binary A/B (omit --baseline-root): start --opt-root twice, flags ON then OFF.
Two-tree A/B: --baseline-root vs --opt-root.

  python3 tools/bench_ttft_opt.py --checkpoint /path/to/ckpt --opt-root . \\
      --plugin-dir /home/pia/crucible-v0.57-adapt/build/lib --skip-build --out report.json
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = 8089
HOST = "127.0.0.1"
READY_SECONDS = 300
REQUEST_SECONDS = 300

OPT_ON = [
    "--short-first-tokens", "2048",
    "--short-first-max-wait-ms", "5000",
    "--prefix-evict-policy", "app",
    "--async-prep", "1",
]
OPT_OFF = [
    "--short-first-tokens", "0",
    "--short-first-max-wait-ms", "5000",
    "--prefix-evict-policy", "lru",
    "--async-prep", "0",
]


def die(message, code=2):
    print(message, file=sys.stderr)
    raise SystemExit(code)


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def find_binary(root: Path) -> Path:
    candidates = [
        root / "rust" / "target" / "release" / "crucible",
        root / "build" / "crucible",
        root / "crucible",
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    die(f"no crucible binary under {root}")


def find_plugin_dir(explicit, baseline_root, opt_root):
    if explicit:
        return Path(explicit)
    for root in (opt_root, baseline_root):
        if not root:
            continue
        for rel in ("build/lib", "build", "lib"):
            folder = Path(root) / rel
            if folder.is_dir() and any(folder.glob("libcrucible_*.so")):
                return folder
    return None


def build_rust(root: Path):
    cmd = ["cargo", "build", "--release", "-p", "crucible-server", "--bin", "crucible"]
    print("+", " ".join(cmd), f"(cwd={root / 'rust'})")
    subprocess.check_call(cmd, cwd=str(root / "rust"))


def port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((HOST, port)) == 0


def wait_ready(base, proc, timeout=READY_SECONDS):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            die(f"server exited before ready (code {proc.returncode})")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(0.4)
    die("server did not become ready")


def stop_proc(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def start_server(binary, checkpoint, flags, plugin_dir, log_path, extra):
    if port_open(PORT):
        die(f"port {PORT} is already in use; refuse to start")
    env = os.environ.copy()
    if plugin_dir:
        env["CRUCIBLE_PLUGIN_DIR"] = str(plugin_dir)
    cmd = [
        str(binary), "serve", str(checkpoint),
        "--host", HOST, "--port", str(PORT),
        "--no-update-check",
        *flags, *extra,
    ]
    print("+", " ".join(cmd))
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    wait_ready(f"http://{HOST}:{PORT}", proc)
    return proc, log


def post_chat(messages, max_tokens=8, temperature=0.0, stream=True):
    body = {
        "model": "crucible",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
        "return_token_ids": True,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first = None
    text = []
    token_ids = []
    finish = None
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_SECONDS) as response:
            if not stream:
                payload = json.load(response)
                elapsed = (time.perf_counter() - started) * 1000.0
                choice = (payload.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                return {
                    "ok": True,
                    "ttft_ms": elapsed,
                    "text": message.get("content") or "",
                    "token_ids": choice.get("token_ids") or [],
                    "finish": choice.get("finish_reason"),
                    "usage": payload.get("usage") or {},
                }
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    event = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                choice = (event.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                ids = delta.get("token_ids") or choice.get("token_ids") or []
                piece = delta.get("content") or ""
                if first is None and (piece or ids):
                    first = time.perf_counter()
                if piece:
                    text.append(piece)
                if ids:
                    token_ids.extend(ids)
                if choice.get("finish_reason"):
                    finish = choice.get("finish_reason")
                if event.get("usage"):
                    usage = event["usage"]
    except Exception as error:
        return {"ok": False, "error": str(error), "ttft_ms": None, "text": "", "token_ids": [], "usage": {}}
    ttft = ((first or time.perf_counter()) - started) * 1000.0
    return {
        "ok": True,
        "ttft_ms": ttft,
        "text": "".join(text),
        "token_ids": token_ids,
        "finish": finish,
        "usage": usage,
    }


def filler(n_tokens, tag):
    # ~1 token per short word; the server tokenizer decides the real count.
    return (f"{tag} " + "alpha ") * max(1, n_tokens)


def exactness_case():
    messages = [
        {"role": "system", "content": "Answer with a single short sentence."},
        {"role": "user", "content": "Name the capital of France."},
    ]
    return post_chat(messages, max_tokens=16, temperature=0.0, stream=False)


def run_short_behind_long(quick):
    long_tokens = 4096 if quick else 32768
    short_tokens = 200 if quick else 350
    n_short = 3 if quick else 5
    results = {"long": None, "shorts": []}

    def fire_long():
        results["long"] = post_chat(
            [{"role": "user", "content": filler(long_tokens, "LONG")}],
            max_tokens=4,
        )

    thread = threading.Thread(target=fire_long)
    thread.start()
    time.sleep(0.15)
    shorts = []

    def fire_short(i):
        shorts.append((i, post_chat(
            [{"role": "user", "content": filler(short_tokens, f"SHORT{i}")}],
            max_tokens=4,
        )))

    workers = [threading.Thread(target=fire_short, args=(i,)) for i in range(n_short)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    thread.join()
    short_ttft = [row[1]["ttft_ms"] for row in shorts if row[1].get("ok") and row[1].get("ttft_ms") is not None]
    long_ttft = results["long"]["ttft_ms"] if results["long"] and results["long"].get("ok") else None
    return {
        "short_p50_ms": percentile(short_ttft, 50),
        "short_p95_ms": percentile(short_ttft, 95),
        "long_ttft_ms": long_ttft,
        "short_ok": len(short_ttft),
        "raw_shorts": [row[1] for row in sorted(shorts)],
        "raw_long": results["long"],
    }


def run_prefix_evict_revisit(quick):
    sessions = 3 if quick else 4
    long_tokens = 2048 if quick else 8192
    burst = 4 if quick else 8
    prefixes = []
    hits = 0
    total = 0
    revisit = []
    for i in range(sessions):
        prefix = filler(long_tokens, f"SESSION{i}")
        prefixes.append(prefix)
        first = post_chat([{"role": "user", "content": prefix}], max_tokens=4)
        total += 1
        if (first.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens"):
            hits += 1
        # edited suffix / tool-call burst from other agents
        for j in range(burst):
            post_chat(
                [{"role": "user", "content": filler(180, f"TOOL{i}-{j}")}],
                max_tokens=2,
            )
        edited = prefix + " edited-branch " + filler(64, f"EDIT{i}")
        post_chat([{"role": "user", "content": edited}], max_tokens=2)
        back = post_chat([{"role": "user", "content": prefix + " revisit"}], max_tokens=4)
        total += 1
        cached = ((back.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if cached:
            hits += 1
        if back.get("ok") and back.get("ttft_ms") is not None:
            revisit.append(back["ttft_ms"])
    return {
        "revisit_p50_ms": percentile(revisit, 50),
        "revisit_p95_ms": percentile(revisit, 95),
        "prefix_hit_ratio": (hits / total) if total else 0.0,
        "revisits": len(revisit),
    }


def run_burst_turns(quick):
    n = 4 if quick else 8
    prompt = filler(800 if quick else 1500, "BURST")
    rows = []

    def fire(i):
        rows.append(post_chat(
            [
                {"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": prompt + f" turn {i}"},
            ],
            max_tokens=8,
        ))

    # back-to-back
    serial = [post_chat([{"role": "user", "content": prompt + f" serial {i}"}], max_tokens=4) for i in range(2 if quick else 4)]
    workers = [threading.Thread(target=fire, args=(i,)) for i in range(n)]
    started = time.perf_counter()
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    wall_ms = (time.perf_counter() - started) * 1000.0
    ttfts = [row["ttft_ms"] for row in rows + serial if row.get("ok") and row.get("ttft_ms") is not None]
    return {
        "p50_ms": percentile(ttfts, 50),
        "p95_ms": percentile(ttfts, 95),
        "burst_wall_ms": wall_ms,
        "ok": len(ttfts),
    }


def run_suite(quick):
    exact = exactness_case()
    short = run_short_behind_long(quick)
    evict = run_prefix_evict_revisit(quick)
    burst = run_burst_turns(quick)
    return {"exactness": exact, "short_behind_long": short, "prefix_evict_revisit": evict, "burst_turns": burst}


def delta_pct(base, opt):
    if base in (None, 0) or opt is None:
        return None
    return 100.0 * (opt - base) / base


def fmt(value):
    return "-" if value is None else f"{value:.1f}"


def print_table(baseline, optimized):
    rows = [
        ("short_behind_long p50", baseline["short_behind_long"]["short_p50_ms"], optimized["short_behind_long"]["short_p50_ms"],
         baseline["short_behind_long"]["short_p95_ms"], optimized["short_behind_long"]["short_p95_ms"]),
        ("short_behind_long long", baseline["short_behind_long"]["long_ttft_ms"], optimized["short_behind_long"]["long_ttft_ms"],
         baseline["short_behind_long"]["long_ttft_ms"], optimized["short_behind_long"]["long_ttft_ms"]),
        ("prefix_evict_revisit", baseline["prefix_evict_revisit"]["revisit_p50_ms"], optimized["prefix_evict_revisit"]["revisit_p50_ms"],
         baseline["prefix_evict_revisit"]["revisit_p95_ms"], optimized["prefix_evict_revisit"]["revisit_p95_ms"]),
        ("burst_turns", baseline["burst_turns"]["p50_ms"], optimized["burst_turns"]["p50_ms"],
         baseline["burst_turns"]["p95_ms"], optimized["burst_turns"]["p95_ms"]),
    ]
    print()
    print(f"{'case':<28} {'base TTFT':>10} {'opt TTFT':>10} {'base p95':>10} {'opt p95':>10} {'delta %':>9}")
    for name, b50, o50, b95, o95 in rows:
        print(f"{name:<28} {fmt(b50):>10} {fmt(o50):>10} {fmt(b95):>10} {fmt(o95):>10} {fmt(delta_pct(b50, o50)):>9}")
    print()
    be, oe = baseline["exactness"], optimized["exactness"]
    same_text = be.get("text") == oe.get("text")
    same_ids = (be.get("token_ids") or []) == (oe.get("token_ids") or [])
    print(f"exactness T=0: text_match={same_text} token_ids_match={same_ids or (not be.get('token_ids') and not oe.get('token_ids'))}")
    print(f"prefix hit ratio baseline={baseline['prefix_evict_revisit']['prefix_hit_ratio']:.3f} "
          f"optimized={optimized['prefix_evict_revisit']['prefix_hit_ratio']:.3f}")


def serve_and_run(binary, checkpoint, flags, plugin_dir, extra, log_path, quick):
    proc, log = start_server(binary, checkpoint, flags, plugin_dir, log_path, extra)
    try:
        return run_suite(quick)
    finally:
        stop_proc(proc)
        log.close()
        # Give the listener a moment to release 8089 before the next start.
        for _ in range(25):
            if not port_open(PORT):
                break
            time.sleep(0.2)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--opt-root", required=True)
    parser.add_argument("--baseline-root")
    parser.add_argument("--plugin-dir")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default="bench_ttft_opt.json")
    parser.add_argument("--server-arg", action="append", default=[], help="extra serve flag, repeatable")
    return parser.parse_args()


def main():
    args = parse_args()
    opt_root = Path(args.opt_root).resolve()
    baseline_root = Path(args.baseline_root).resolve() if args.baseline_root else None
    plugin_dir = find_plugin_dir(args.plugin_dir, baseline_root, opt_root)
    if plugin_dir:
        print(f"plugin dir: {plugin_dir}")
    if not args.skip_build:
        build_rust(opt_root)
        if baseline_root and baseline_root != opt_root:
            build_rust(baseline_root)
    opt_bin = find_binary(opt_root)
    extra = args.server_arg
    log_dir = Path(args.out).resolve().parent
    if baseline_root:
        base_bin = find_binary(baseline_root)
        print("=== baseline ===")
        baseline = serve_and_run(base_bin, args.checkpoint, [], plugin_dir, extra, log_dir / "bench_ttft_baseline.log", args.quick)
        print("=== optimized ===")
        optimized = serve_and_run(opt_bin, args.checkpoint, OPT_ON, plugin_dir, extra, log_dir / "bench_ttft_opt.log", args.quick)
        mode = "two-tree"
    else:
        print("=== optimized flags ON ===")
        optimized = serve_and_run(opt_bin, args.checkpoint, OPT_ON, plugin_dir, extra, log_dir / "bench_ttft_opt_on.log", args.quick)
        print("=== optimized flags OFF (same binary) ===")
        baseline = serve_and_run(opt_bin, args.checkpoint, OPT_OFF, plugin_dir, extra, log_dir / "bench_ttft_opt_off.log", args.quick)
        mode = "same-binary"
    print_table(baseline, optimized)
    report = {
        "mode": mode,
        "port": PORT,
        "checkpoint": args.checkpoint,
        "opt_root": str(opt_root),
        "baseline_root": str(baseline_root) if baseline_root else None,
        "plugin_dir": str(plugin_dir) if plugin_dir else None,
        "quick": args.quick,
        "baseline": baseline,
        "optimized": optimized,
        "exactness_match": baseline["exactness"].get("text") == optimized["exactness"].get("text"),
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    if not report["exactness_match"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
