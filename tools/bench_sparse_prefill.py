#!/usr/bin/env python3
"""PIA2 A/B benchmark for opt-in NemoChonk block-sparse DSA prefill.

Runs one crucible binary on port 8089. Never touches mistral.service.

  python3 tools/bench_sparse_prefill.py --checkpoint CKPT --repo-root . --out sparse.json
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
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8089
ARMS = (
    ("dense_off", ["--sparse-prefill-min-ctx", "0"]),
    ("sparse_25pct", ["--sparse-prefill-min-ctx", "32768", "--sparse-prefill-keep-ratio", "0.25"]),
    ("sparse_15pct", ["--sparse-prefill-min-ctx", "32768", "--sparse-prefill-keep-ratio", "0.15"]),
)
LENGTHS = (65536, 150000, 375000)
NEEDLE_DEPTHS = (0.20, 0.50, 0.80)
NEEDLE = "CRUCIBLE-NEEDLE-7F3A"
SHORT_PROMPT = "Reply with the single word PONG and nothing else."


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--repo-root", required=True, type=Path)
    p.add_argument("--plugin-dir", type=Path, default=None)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--server", type=Path, default=None)
    p.add_argument("--ctx", type=int, default=409600)
    return p.parse_args()


def run(cmd, cwd, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build(repo: Path, plugin_dir: Path):
    build_dir = repo / "build"
    run(
        [
            "cmake",
            "-S",
            str(repo),
            "-B",
            str(build_dir),
            "-DGPU_ARCH=gfx1151",
            "-DROCM_PATH=/opt/rocm",
        ],
        repo,
    )
    run(["cmake", "--build", str(build_dir), "--target", "crucible_plugin_nemochonk", "-j"], repo)
    env = os.environ.copy()
    env["PATH"] = env.get("PATH", "")
    run(
        ["cargo", "build", "--release", "-p", "crucible-server", "--bin", "crucible", "--manifest-path", "rust/Cargo.toml"],
        repo,
        env,
    )
    built = build_dir / "lib" / "libcrucible_nemochonk.so"
    if built.is_file() and plugin_dir != built.parent:
        plugin_dir.mkdir(parents=True, exist_ok=True)
        target = plugin_dir / "libcrucible_nemochonk.so"
        if built.resolve() != target.resolve():
            target.write_bytes(built.read_bytes())


def wait_port_free(port: int):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise SystemExit(f"port {port} is busy: {exc}") from exc


def http(path, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_ready(proc, model, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during startup ({proc.returncode})")
        try:
            models = http("/v1/models", timeout=5)["data"]
            if any(item.get("id") == model for item in models):
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError):
            time.sleep(0.5)
    raise TimeoutError("server startup exceeded the wait budget")


def start_server(server: Path, checkpoint: Path, plugin_dir: Path, extra, ctx: int, log_path: Path):
    wait_port_free(PORT)
    model = "sparse-prefill-bench"
    cmd = [
        str(server),
        "serve",
        str(checkpoint),
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--model-name",
        model,
        "--no-vision",
        "--streams",
        "1",
        "--ctx",
        str(ctx),
        "--max-body-mib",
        "64",
        "--offline",
        *extra,
    ]
    env = os.environ.copy()
    env["CRUCIBLE_PLUGIN_DIR"] = str(plugin_dir)
    env["CRUCIBLE_EXACT"] = "0"
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(proc, model)
    except Exception:
        stop_server(proc)
        log.close()
        raise
    return proc, model, log


def stop_server(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def chat(model, prompt, max_tokens=32):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "spec": 0,
        "stream": False,
        "cache_control": "bypass",
    }
    t0 = time.perf_counter()
    reply = http("/v1/chat/completions", body, timeout=3600)
    wall = time.perf_counter() - t0
    usage = reply.get("usage") or {}
    timings = reply.get("timings") or {}
    choice = (reply.get("choices") or [{}])[0]
    text = ((choice.get("message") or {}).get("content")) or ""
    prompt_n = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    prompt_ms = float(timings.get("prompt_ms") or (wall * 1000.0))
    tok_s = (1000.0 * prompt_n / prompt_ms) if prompt_ms > 0 else 0.0
    token_ids = choice.get("token_ids")
    return {
        "text": text,
        "prompt_tokens": prompt_n,
        "prompt_ms": prompt_ms,
        "wall_s": wall,
        "tok_s": tok_s,
        "token_ids": token_ids,
        "finish": choice.get("finish_reason"),
    }


def filler_words(n_words: int) -> str:
    return " ".join(f"hay{i % 97}" for i in range(n_words))


def make_length_prompt(target_tokens: int) -> str:
    # Tekken averages a few characters per token; start long and the server reports the true count.
    words = max(1024, int(target_tokens * 0.75))
    return (
        "Read the following archive and answer with OK.\n"
        + filler_words(words)
        + "\nReply with OK."
    )


def make_niah_prompt(target_tokens: int, depth: float) -> str:
    words = max(1024, int(target_tokens * 0.75))
    hay = [f"hay{i % 97}" for i in range(words)]
    at = min(words - 1, max(0, int(words * depth)))
    hay.insert(at, f"The secret passcode is {NEEDLE}. Remember it.")
    return (
        "Find the secret passcode hidden in the archive. Reply with the passcode only.\n"
        + " ".join(hay)
        + "\nWhat is the secret passcode?"
    )


def print_table(rows):
    headers = ("arm", "target", "prompt_n", "prefill_s", "tok/s", "niah20", "niah50", "niah80", "short_eq")
    print(" | ".join(f"{h:>10}" for h in headers))
    print("-" * 110)
    for row in rows:
        niah = row.get("niah") or {}
        vals = (
            row["arm"],
            str(row["target_tokens"]),
            str(row.get("prompt_tokens", "")),
            f"{row.get('prefill_s', 0):.3f}",
            f"{row.get('tok_s', 0):.1f}",
            niah.get("0.2", ""),
            niah.get("0.5", ""),
            niah.get("0.8", ""),
            row.get("short_exact", ""),
        )
        print(" | ".join(f"{v:>10}" for v in vals))


def main():
    args = parse_args()
    repo = args.repo_root.resolve()
    checkpoint = args.checkpoint.resolve()
    plugin_dir = (args.plugin_dir or (repo / "build" / "lib")).resolve()
    server = (args.server or (repo / "build" / "crucible")).resolve()
    if not args.skip_build:
        build(repo, plugin_dir)
    if not server.is_file():
        alt = repo / "rust" / "target" / "release" / "crucible"
        if alt.is_file():
            server = alt
    if not server.is_file():
        raise SystemExit(f"missing server binary: {server}")
    if not (plugin_dir / "libcrucible_nemochonk.so").is_file():
        raise SystemExit(f"missing plugin in {plugin_dir}")

    report = {
        "port": PORT,
        "checkpoint": str(checkpoint),
        "plugin_dir": str(plugin_dir),
        "arms": [],
        "short_dense_ids": None,
        "short_dense_text": None,
    }
    table = []
    dense_short = None

    for arm, flags in ARMS:
        log_path = repo / "build" / f"bench_sparse_{arm}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        proc, model, log = start_server(server, checkpoint, plugin_dir, flags, args.ctx, log_path)
        arm_row = {"name": arm, "flags": flags, "short": None, "lengths": []}
        try:
            short = chat(model, SHORT_PROMPT, max_tokens=8)
            arm_row["short"] = {k: short[k] for k in ("text", "prompt_tokens", "token_ids", "finish")}
            if arm == "dense_off":
                dense_short = short
                report["short_dense_ids"] = short.get("token_ids")
                report["short_dense_text"] = short.get("text")
            short_eq = True
            if dense_short is not None:
                if short.get("token_ids") is not None and dense_short.get("token_ids") is not None:
                    short_eq = short["token_ids"] == dense_short["token_ids"]
                else:
                    short_eq = short["text"] == dense_short["text"]
            for target in LENGTHS:
                prefill = chat(model, make_length_prompt(target), max_tokens=4)
                niah = {}
                for depth in NEEDLE_DEPTHS:
                    hit = chat(model, make_niah_prompt(target, depth), max_tokens=16)
                    niah[str(depth)] = NEEDLE in (hit.get("text") or "")
                length_row = {
                    "target_tokens": target,
                    "prompt_tokens": prefill["prompt_tokens"],
                    "prefill_s": prefill["prompt_ms"] / 1000.0,
                    "tok_s": prefill["tok_s"],
                    "niah": niah,
                    "short_exact": short_eq,
                }
                arm_row["lengths"].append(length_row)
                table.append({"arm": arm, **length_row})
        finally:
            stop_server(proc)
            log.close()
        report["arms"].append(arm_row)

    print_table(table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
