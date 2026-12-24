#!/usr/bin/env python3
"""PIA2 A/B decode bench and T=0 exactness check for NemoChonk Nano.

Does not touch a running mistral.service. Uses port 8089 by default.

Build on PIA2 (Ubuntu 24.04, ROCm 10.2):

  cmake -S . -B build/cmake-nemo -G Ninja \\
    -DROCM_PATH=/opt/rocm/core-10.2 \\
    -DGPU_ARCH=gfx1151 \\
    -DHIPCC=/opt/rocm/core-10.2/bin/hipcc
  cmake --build build/cmake-nemo --target crucible_plugin_nemochonk -j
  cargo build --manifest-path rust/Cargo.toml --release -p crucible-server --bin crucible
  cp rust/target/release/crucible build/crucible

  # Optional stock baseline from upstream main in a second worktree:
  git fetch https://github.com/jaedync/crucible-strix-halo.git main
  git worktree add /tmp/crucible-main FETCH_HEAD
  # repeat the same build in /tmp/crucible-main

Run:

  python3 tools/bench_decode_opt.py --checkpoint "$CHECKPOINT" \\
    --opt-root . --baseline-root /tmp/crucible-main

  python3 tools/bench_decode_opt.py --checkpoint "$CHECKPOINT" --quick
  python3 tools/bench_decode_opt.py --checkpoint "$CHECKPOINT" --skip-long

Exactness compares T=0 token IDs. A mismatch exits 1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HOST = "127.0.0.1"
ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="NemoChonk Nano checkpoint directory")
    p.add_argument("--opt-root", default=str(ROOT), help="optimized tree (this branch)")
    p.add_argument("--baseline-root", default="", help="stock main tree; omit to A/B flags on --opt-root")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--quick", action="store_true", help="short exactness + solo only")
    p.add_argument("--skip-long", action="store_true", help="skip 64K and 150K decode")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", default="", help="optional JSON report path")
    return p.parse_args()


def run(cmd, cwd, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_tree(root: Path):
    env = os.environ.copy()
    run(
        [
            "cmake", "-S", ".", "-B", "build/cmake-nemo", "-G", "Ninja",
            "-DROCM_PATH=/opt/rocm/core-10.2",
            "-DGPU_ARCH=gfx1151",
            "-DHIPCC=/opt/rocm/core-10.2/bin/hipcc",
        ],
        root,
        env,
    )
    run(["cmake", "--build", "build/cmake-nemo", "--target", "crucible_plugin_nemochonk", "-j"], root, env)
    run(
        ["cargo", "build", "--manifest-path", "rust/Cargo.toml", "--release", "-p", "crucible-server", "--bin", "crucible"],
        root,
        env,
    )
    built = root / "rust/target/release/crucible"
    dest = root / "build/crucible"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(built.read_bytes())
    dest.chmod(0o755)


def server_bin(root: Path) -> Path:
    for candidate in (root / "build/crucible", root / "rust/target/release/crucible"):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"no crucible binary under {root}")


def plugin_dir(root: Path) -> Path:
    for candidate in (root / "build/cmake-nemo/lib", root / "build/lib"):
        so = candidate / "libcrucible_nemochonk.so"
        if so.is_file():
            return candidate
    raise SystemExit(f"no libcrucible_nemochonk.so under {root}")


def http(port, body=None, timeout=600):
    with closing(HTTPConnection(HOST, port, timeout=timeout)) as conn:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {payload[:400]!r}")
        return json.loads(payload)


def wait_ready(proc, port, model, log_path):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = Path(log_path).read_text(errors="replace")[-2000:]
            raise RuntimeError(f"server exited {proc.returncode}\n{tail}")
        try:
            models = http(port, timeout=5)["data"]
            if any(item["id"] == model for item in models):
                return
        except (ConnectionRefusedError, TimeoutError, OSError, RuntimeError, KeyError):
            time.sleep(0.3)
    raise TimeoutError("server startup exceeded 900 seconds")


@contextmanager
def serve(root: Path, checkpoint: Path, port: int, streams: int, ctx: int, lookup: int, extra):
    binary = server_bin(root)
    model = f"nano-decode-opt-{port}"
    command = [
        str(binary), "serve", str(checkpoint),
        "--host", HOST, "--port", str(port), "--model-name", model,
        "--no-vision", "--streams", str(streams), "--ctx", str(ctx),
        "--lookup", str(lookup), "--offline", "--no-update-check",
        *extra,
    ]
    env = os.environ.copy()
    env["CRUCIBLE_PLUGIN_DIR"] = str(plugin_dir(root))
    env["CRUCIBLE_SPEC_STATS"] = "1"
    log_path = root / f"bench_decode_opt_{port}.log"
    log = open(log_path, "w")
    print("serve:", " ".join(command), flush=True)
    proc = subprocess.Popen(command, stdout=log, stderr=log, env=env)
    try:
        wait_ready(proc, port, model, log_path)
        yield model
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()


def chat(port, model, prompt, max_tokens, temperature, spec=5, seed=42):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1,
        "top_k": 0,
        "min_p": 0,
        "seed": seed,
        "spec": spec,
        "stream": False,
        "return_token_ids": True,
        "cache_control": "bypass",
        "reasoning_effort": "low",
    }
    t0 = time.perf_counter()
    data = http(port, body)
    wall = time.perf_counter() - t0
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    ids = choice.get("token_ids") or []
    text = choice.get("message", {}).get("content") or ""
    timings = data.get("timings") or {}
    decode_s = float(timings.get("decode_seconds") or timings.get("predicted_ms", 0) / 1000.0 or 0)
    ttft = float(timings.get("prompt_ms", 0) or 0) / 1000.0
    if ttft <= 0:
        ttft = wall
    gen = int(usage.get("completion_tokens") or len(ids) or 0)
    tok_s = (gen / decode_s) if decode_s > 0 else (gen / wall if wall > 0 else 0)
    proposed = float(timings.get("draft_proposed") or 0)
    accepted = float(timings.get("draft_accepted") or 0)
    steps = float(timings.get("draft_steps") or timings.get("spec_rounds") or 0)
    tok_pass = (gen / steps) if steps > 0 else 1.0
    return {
        "ids": ids,
        "text": text,
        "gen": gen,
        "wall": wall,
        "ttft": ttft,
        "tok_s": tok_s,
        "tok_pass": tok_pass,
        "proposed": proposed,
        "accepted": accepted,
        "decode_s": decode_s or wall,
    }


def filler(n_tokens: int) -> str:
    # Tekken pieces are short; repeat a stable word so the prompt is long without a tokenizer.
    return ("alpha " * n_tokens).strip()


COPY_PROMPT = (
    "Repeat the following block exactly 12 times, with no extra commentary:\n"
    "BEGIN_BLOCK\n"
    "job=archive_monthly_summary status=ok rows=128 checksum=9f3a\n"
    "END_BLOCK\n"
)

SHORT_PROMPT = "Write eight short sentences about a glassblower. No lists."
EXACT_PROMPTS = [
    ("short", "Name three prime numbers and stop.", 32),
    ("code", "Write a Python function that returns the nth Fibonacci number. Keep it short.", 64),
]


def summarize(rows):
    if not rows:
        return {"tok_s": 0, "tok_pass": 0, "ttft": 0, "gen": 0}
    gen = sum(r["gen"] for r in rows)
    wall = max(r["wall"] for r in rows)
    decode = max(r["decode_s"] for r in rows)
    return {
        "tok_s": gen / decode if decode else 0,
        "tok_pass": sum(r["tok_pass"] for r in rows) / len(rows),
        "ttft": sum(r["ttft"] for r in rows) / len(rows),
        "gen": gen,
        "wall": wall,
    }


def run_suite(label, root, checkpoint, port, args, optimized: bool, stock: bool = False):
    extra = []
    if not stock:
        if optimized:
            extra += ["--mtp-attn-window", "8192", "--mtp-adapt", "1", "--lookup-shared", "1"]
        else:
            extra += ["--mtp-attn-window", "0", "--mtp-adapt", "0", "--lookup-shared", "0"]
    report = {"label": label, "cases": {}}

    print(f"\n=== {label}: exactness T=0 ===", flush=True)
    exact = {}
    with serve(root, checkpoint, port, 1, 8192, 0, extra) as model:
        for name, prompt, n in EXACT_PROMPTS:
            exact[name] = chat(port, model, prompt, n, 0.0)
        long_prompt = filler(2048)
        exact["long2k"] = chat(port, model, long_prompt, 32, 0.0)
    report["exact"] = {k: v["ids"] for k, v in exact.items()}

    if args.quick:
        with serve(root, checkpoint, port, 1, 8192, 0, extra) as model:
            report["cases"]["solo_t0"] = summarize([chat(port, model, SHORT_PROMPT, args.max_tokens, 0.0)])
            report["cases"]["solo_t"] = summarize([chat(port, model, SHORT_PROMPT, args.max_tokens, 0.7)])
        return report

    print(f"=== {label}: solo ===", flush=True)
    with serve(root, checkpoint, port, 1, 8192, 0, extra) as model:
        report["cases"]["solo_t0"] = summarize([chat(port, model, SHORT_PROMPT, args.max_tokens, 0.0)])
        report["cases"]["solo_t"] = summarize([chat(port, model, SHORT_PROMPT, args.max_tokens, 0.7)])

    print(f"=== {label}: copy/lookup ===", flush=True)
    with serve(root, checkpoint, port, 1, 8192, 7, extra) as model:
        report["cases"]["copy_lookup"] = summarize([chat(port, model, COPY_PROMPT, max(args.max_tokens, 192), 0.0)])

    for streams in (4, 8):
        print(f"=== {label}: C={streams} ===", flush=True)
        with serve(root, checkpoint, port, streams, max(8192, 262144 // streams), 0, extra) as model:
            def one(i):
                return chat(port, model, SHORT_PROMPT + f" Stream {i}.", args.max_tokens, 0.0, seed=42 + i)
            t0 = time.perf_counter()
            rows = []
            with ThreadPoolExecutor(max_workers=streams) as pool:
                futs = [pool.submit(one, i) for i in range(streams)]
                for fut in as_completed(futs):
                    rows.append(fut.result())
            wall = time.perf_counter() - t0
            gen = sum(r["gen"] for r in rows)
            report["cases"][f"c{streams}"] = {
                "tok_s": gen / wall if wall else 0,
                "tok_pass": sum(r["tok_pass"] for r in rows) / len(rows),
                "ttft": sum(r["ttft"] for r in rows) / len(rows),
                "gen": gen,
                "wall": wall,
            }

    if not args.skip_long:
        for name, n_ctx, decode_n in (("long64k", 65536, 64), ("long150k", 150000, 64)):
            print(f"=== {label}: {name} ===", flush=True)
            ctx = n_ctx + decode_n + 256
            with serve(root, checkpoint, port, 1, ctx, 0, extra) as model:
                report["cases"][name] = summarize([chat(port, model, filler(n_ctx), decode_n, 0.0)])
    return report


def check_exact(base, opt):
    mismatches = []
    for key, ids in base["exact"].items():
        other = opt["exact"].get(key)
        if ids != other:
            mismatches.append(key)
            print(f"EXACTNESS FAIL {key}: baseline {len(ids)} ids vs opt {0 if other is None else len(other)}")
            if ids and other:
                for i, (a, b) in enumerate(zip(ids, other)):
                    if a != b:
                        print(f"  first diff at {i}: {a} vs {b}")
                        break
        else:
            print(f"exactness {key}: {len(ids)} tokens match")
    return mismatches


def delta(a, b):
    if not a:
        return 0.0
    return 100.0 * (b - a) / a


def print_table(base, opt):
    keys = []
    for report in (base, opt):
        for key in report["cases"]:
            if key not in keys:
                keys.append(key)
    print("\ncase            base tok/s   opt tok/s   delta%   base tok/pass  opt tok/pass  base TTFT  opt TTFT")
    for key in keys:
        b = base["cases"].get(key, {})
        o = opt["cases"].get(key, {})
        print(
            f"{key:<14} {b.get('tok_s', 0):10.2f} {o.get('tok_s', 0):11.2f} {delta(b.get('tok_s', 0), o.get('tok_s', 0)):7.1f} "
            f"{b.get('tok_pass', 0):13.2f} {o.get('tok_pass', 0):13.2f} {b.get('ttft', 0):9.3f} {o.get('ttft', 0):8.3f}"
        )


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    opt_root = Path(args.opt_root).resolve()
    base_root = Path(args.baseline_root).resolve() if args.baseline_root else opt_root
    if not args.skip_build:
        if args.baseline_root:
            build_tree(base_root)
        build_tree(opt_root)
    port = args.port
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise SystemExit(f"port {port} is busy: {exc}") from exc

    stock = bool(args.baseline_root)
    base = run_suite("baseline", base_root, checkpoint, port, args, optimized=False, stock=stock)
    opt = run_suite("optimized", opt_root, checkpoint, port, args, optimized=True, stock=False)
    mismatches = check_exact(base, opt)
    print_table(base, opt)
    report = {"baseline": base, "optimized": opt, "exactness_mismatches": mismatches}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print("wrote", args.out)
    if mismatches:
        print("exactness failed:", ", ".join(mismatches))
        return 1
    print("exactness passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
