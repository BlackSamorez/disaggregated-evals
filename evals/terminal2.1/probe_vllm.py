"""Measure throughput and per-request latency at typical early-turn prompt lengths."""

import asyncio
import json
from statistics import median
import time
import urllib.request

from run import MODEL


def request(port, route, index):
    # The pilot's median prompt was about 3,700 tokens. Keep scored prompts private.
    body = dict(
        model=MODEL,
        messages=[{"role": "user", "content": f"Job {index}. Count these words.\n" + " data" * 3600}],
        max_tokens=256,
        ignore_eos=True,
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req) as response:
        usage = json.load(response)["usage"]
    if usage["completion_tokens"] != 256:
        raise ValueError(f"Unexpected probe length {usage}")
    return usage["prompt_tokens"], time.monotonic() - start


async def measure(port, route):
    rows = []
    for clients in (4, 6, 8, 8, 6, 4):
        start = time.monotonic()
        replies = await asyncio.gather(*(asyncio.to_thread(request, port, route, i) for i in range(clients)))
        elapsed = time.monotonic() - start
        row = dict(
            clients=clients,
            prompt_tokens=sum(t for t, _ in replies),
            output_tokens=clients * 256,
            output_per_s=clients * 256 / elapsed,
            median_s=median(t for _, t in replies),
            slowest_s=max(t for _, t in replies),
        )
        rows.append(row)
        print(route, row, flush=True)
    return rows


def select(results):
    """Use the smallest batch within 90% of peak combined throughput."""
    rates = {}
    for clients in (4, 6, 8):
        averages = [
            median(r["output_per_s"] for r in results[route] if r["clients"] == clients)
            for route in ("decoder", "nixl")
        ]
        rates[clients] = 2 / sum(1 / rate for rate in averages)
    return min(c for c, rate in rates.items() if rate >= max(rates.values()) * 0.90)
