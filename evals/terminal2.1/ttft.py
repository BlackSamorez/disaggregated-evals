#!/usr/bin/env python3
"""Measure localhost time to the first token-bearing SSE event on Linux."""

import argparse
import csv
import json
import math
import os
import shlex
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from statistics import median

CASES = ("base", "nvfp4", "q4", "q6", "dedicated")


def read_bytes(pid):
    with open(f"/proc/{pid}/io") as io:
        return int(dict(line.split(":") for line in io)["read_bytes"])


def measure(url, pid, prompt):
    body = json.dumps(
        dict(
            prompt=prompt,
            temperature=0,
            n_predict=2,
            seed=123,
            cache_prompt=False,
            stream=True,
            return_tokens=True,
        )
    ).encode()
    arrival, ids = [], []
    times = None
    before = read_bytes(pid)
    start = time.perf_counter_ns()
    with urllib.request.urlopen(url + "/completion", body, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            chunk = json.loads(line[6:])
            if chunk.get("tokens"):
                arrival.append((time.perf_counter_ns() - start) / 1e6)
                ids.extend(chunk["tokens"])
            if chunk.get("stop"):
                times = chunk["timings"]
    if not arrival or not times or times["prompt_n"] != len(prompt) or times.get("cache_n"):
        raise RuntimeError(f"Incomplete or cached request with {len(prompt)} tokens, got {ids} and {times}")
    return dict(
        n=len(prompt),
        ttft_ms=arrival[0],
        ids=ids,
        prompt_ms=times["prompt_ms"],
        read_bytes=read_bytes(pid) - before,
        second_ms=arrival[1] if len(arrival) > 1 else None,
    )


def sweep(args, case):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = "http://127.0.0.1:" + port
    cmd = [
        str(args.server.resolve()),
        "-m",
        str(args.decoder),
        "-sm",
        "none",
        "-ngl",
        "all",
        "-np",
        "1",
        "-c",
        "16896",
        "-b",
        "8192",
        "-ub",
        "8192",
        "-fa",
        "on",
        "-ctxcp",
        "0",
        "-cram",
        "0",
        "--fit",
        "on",
        "--no-warmup",
        "-t",
        "6",
        "-tb",
        "6",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "-lv",
        "4",
    ]
    if case != "base":
        cmd += ["--prefiller", str({"q4": args.q4, "q6": args.q6}.get(case, args.prefiller))]
        if case != "dedicated":
            cmd += ["--prefiller-carve-out"]
    env = os.environ.copy()
    env.pop("LLAMA_ARG_PREFILLER", None)
    env.pop("LLAMA_ARG_PREFILLER_CARVE_OUT", None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(args.server.resolve().parent), env.get("LD_LIBRARY_PATH")])
    )
    with (args.out / f"{case}.jsonl").open("x") as out, (args.out / f"{case}.log").open("x") as log:
        print(shlex.join(cmd), file=log, flush=True)
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. See {log.name}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as health:
                        if health.status == 200:
                            break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("Server startup")
            sentence = "The bridge over the river was painted blue. The road follows the river through a green valley. "
            body = json.dumps({"content": sentence * 1100, "add_special": True}).encode()
            with urllib.request.urlopen(url + "/tokenize", body, timeout=30) as response:
                tokens = json.load(response)["tokens"]
            if len(tokens) < max(args.lengths):
                raise ValueError("Insufficient tokens for requested prompt length")
            for n in args.lengths:
                for phase, i in trials(args.repeats):
                    result = measure(url, proc.pid, tokens[:n])
                    result.update(mode="base" if case == "base" else "ram", phase=phase, index=i)
                    print(json.dumps(result), file=out, flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def trials(repeats):
    yield "warmup", 0
    for i in range(repeats):
        yield "warm", i


def summarize(args):
    values = {n: [] for n in args.lengths}
    nvfp4_ids = {}
    for case in CASES:
        path = args.out / f"{case}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        expected = [(n, phase, i) for n in args.lengths for phase, i in trials(args.repeats)]
        if [(r["n"], r["phase"], r["index"]) for r in rows] != expected:
            raise ValueError(f"Unexpected trial sequence in {path}")
        for row in rows:
            n = row["n"]
            if row["mode"] != ("base" if case == "base" else "ram") or len(row["ids"]) != 2:
                raise ValueError(f"Invalid mode or token count in {path} at {n}")
            if not math.isfinite(row["ttft_ms"]) or row["ttft_ms"] <= 0:
                raise ValueError(f"Invalid TTFT in {path} at {n}")
            if case in ("nvfp4", "dedicated") and nvfp4_ids.setdefault(n, row["ids"]) != row["ids"]:
                raise ValueError(f"NVFP4 token mismatch at {n}")
        for n in args.lengths:
            times = [r["ttft_ms"] for r in rows if r["n"] == n and r["phase"] == "warm"]
            values[n].append(f"{median(times):.2f}")
    with (args.out / "medians.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "prompt_tokens",
                "decoder_ms",
                "nvfp4_carve_ms",
                "q4_carve_ms",
                "q6_carve_ms",
                "nvfp4_dedicated_ms",
            ]
        )
        for n, times in values.items():
            writer.writerow([n, *times])
    print(out.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize", action="store_true", help="only validate and summarize existing JSONL")
    parser.add_argument("--server", type=Path)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--prefiller", type=Path, help="trained NVFP4 GGUF")
    parser.add_argument("--q4", type=Path)
    parser.add_argument("--q6", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2**i for i in range(9, 15)])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if (
        len(set(args.lengths)) != len(args.lengths)
        or not all(512 <= n <= 16894 for n in args.lengths)
        or args.repeats < 1
    ):
        parser.error("Use distinct lengths from 512 to 16894 tokens and at least one repetition")
    if not args.summarize:
        for key in ("server", "decoder", "prefiller", "q4", "q6"):
            if not getattr(args, key) or not getattr(args, key).is_file():
                parser.error(f"--{key} requires a file")
        args.out.mkdir(parents=True, exist_ok=True)
        for case in CASES:
            sweep(args, case)
    summarize(args)


if __name__ == "__main__":
    main()
