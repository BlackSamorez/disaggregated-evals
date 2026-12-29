#!/usr/bin/env python3
"""Measure synthetic three-turn throughput and prompt reuse on one GPU."""

import argparse
import json
import os
import shlex
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path

from run import server_command


def request(url, body=None):
    path = "/health" if body is None else "/completion"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2 if body is None else 360) as response:
        return json.load(response)


@contextmanager
def serve(args, name, slots=1):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = server_command(args, args.mode, port)
    cmd[cmd.index("-np") + 1] = str(slots)
    cmd[cmd.index("-c") + 1] = str(args.ctx * slots)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(args.server.parent), env.get("LD_LIBRARY_PATH")])
    )
    path = args.out / f"{args.mode}-{name}.log"
    with path.open("w") as log:
        print(shlex.join(cmd), file=log, flush=True)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 240
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if request(url).get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Server failed to start. See {path}")
            request(url, dict(prompt=[34, 58, 77] * 130, n_predict=8, temperature=0))
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def conversation(url, first_token):
    prompt = [first_token] + [41, 279, 614, 1222, 318, 555, 1795, 13] * 256
    turns = []
    for turn in range(3):
        start = time.monotonic()
        reply = request(
            url,
            dict(
                prompt=prompt,
                cache_prompt=True,
                n_predict=256,
                temperature=0,
                ignore_eos=True,
                return_tokens=True,
            ),
        )
        elapsed = time.monotonic() - start
        timings = reply["timings"]
        if len(reply["tokens"]) != 256 or (turn == 0 and timings["prompt_n"] != len(prompt)):
            raise RuntimeError(f"Unexpected output length or initial prompt reuse. Timings {timings}")
        turns.append(
            [
                round(elapsed, 4),
                timings["prompt_n"],
                timings.get("cache_n", 0),
                round(timings["predicted_per_second"], 2),
            ]
        )
        prompt += reply["tokens"] + [55, 30, 1181, 229, 13] * 40
    return turns


def benchmark(args, output):
    series = count()

    def measure(urls, clients, config):
        for _ in range(2):
            # Use a fresh prefix for every conversation, including repeats on the same slot.
            first = 1000 + next(series)
            with ThreadPoolExecutor(clients) as pool:
                start = time.monotonic()
                futures = [
                    pool.submit(conversation, urls[i % len(urls)], first + 17 * i) for i in range(clients)
                ]
                requests = [f.result() for f in futures]
                seconds = time.monotonic() - start
            row = dict(
                gpu=args.gpu,
                paired=args.mode == "ram",
                config=config,
                clients=clients,
                requests=requests,
                seconds=seconds,
                tps=768 * clients / seconds,
            )
            print(json.dumps(row), file=output, flush=True)

    if args.mode == "decoder":
        for slots in (2, 4):
            with serve(args, f"continuous-{slots}", slots) as url:
                measure([url], slots, "continuous")

    with ExitStack() as stack:
        urls = []
        for i in range(4):
            urls.append(stack.enter_context(serve(args, f"replica-{i}")))
            if len(urls) in (1, 2, 4):
                measure(urls, len(urls), "independent")
            if len(urls) == 1:
                measure(urls, 2, "queued")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--prefiller", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--mode", choices=["decoder", "ram"], required=True)
    parser.add_argument("--ram-ctxcp", type=int, help="Override --ctx-checkpoints for the RAM server only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "ram" and not args.prefiller:
        parser.error("--mode ram requires --prefiller")
    args.server = args.server.resolve(strict=True)
    args.ctx, args.max_output, args.carve_out = 16384, 32768, True
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{args.mode}.jsonl").open("x") as output:
        benchmark(args, output)


if __name__ == "__main__":
    main()
