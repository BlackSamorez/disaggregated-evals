"""Match the historical xhigh control to finished GSQ llama.cpp trials."""

import csv
import hashlib
import json
import math
import statistics
import tomllib
from collections import Counter
from pathlib import Path

import report

base = Path.home() / "llm-refill/evals/terminal2.1"
tag = "qwen38-27b-unsloth-iq2-xxs-odp-xhigh-128k-8h-c8"
target = Path.home() / "odp-tb21-gsq-iq2-xs-refresh"
here = Path(__file__).resolve().parent
raw = {p.parent.name: p for p in (base / ".cache/full" / tag / "jobs").glob("bf16*/*/result.json")}
hist = {
    r["task"]: r
    for r in csv.DictReader((base / "results" / tag / "tasks.csv").open())
    if r["configuration"] == "bf16-baseline"
}
current = report.load(target)
names = sorted(current["decoder"])
assert set(names) == set(current["ram"]) == set((here / "tasks-refresh.txt").read_text().splitlines())
print("Source", tag, "full BF16", sum(x["status"] == "passed" for x in hist.values()), len(hist))
durations = {}
limits = {}
control = {}
for t in names:
    h = hist[t]
    p = raw[h["attempt"]]
    result = json.loads(p.read_bytes())
    assert any(
        hashlib.sha256(json.dumps(result, sort_keys=True, ensure_ascii=asc).encode()).hexdigest()
        == h["result_sha256"]
        for asc in (True, False)
    ), t
    assert result["task_name"].split("/")[-1] == t
    assert result["config"]["agent"]["override_timeout_sec"] == 28800
    assert result["config"]["timeout_multiplier"] == 1
    assert result["task_checksum"] and result["task_checksum"] == current["decoder"][t]["checksum"]
    assert abs(report.seconds(result["agent_execution"]) - float(h["agent_duration_s"])) < 0.001
    assert ((result.get("exception_info") or {}).get("exception_type") or "") == h["exception_type"]
    assert ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward") == (
        float(h["reward"]) if h["reward"] else None
    )
    durations[t] = float(h["agent_duration_s"])
    limits[t] = tomllib.loads((base / ".cache/tasks/terminal-bench-2-1" / t / "task.toml").read_text())[
        "agent"
    ]["timeout_sec"]
    control[t] = dict(
        reward=float(h["reward"]) if h["reward"] else None,
        agent_s=durations[t],
        error=h["exception_type"],
        checksum=result["task_checksum"],
    )
for p in (target / "jobs").glob("*/*/result.json"):
    x = json.loads(p.read_bytes())
    if not x.get("finished_at"):
        continue
    t = x["task_name"].split("/")[-1]
    assert x["task_checksum"] == control[t]["checksum"]
    c = x["config"]
    assert c["timeout_multiplier"] == 1 and c.get("agent_timeout_multiplier") in (None, 1)
    assert c["agent"].get("override_timeout_sec") is None and c["agent"].get("max_timeout_sec") is None
    if (x.get("exception_info") or {}).get("exception_type") == "AgentTimeoutError":
        assert str(limits[t]) in x["exception_info"]["exception_message"], t
allrows = {"bf16": control, **current}


def finished(mode):
    return [t for t in names if "reward" in allrows[mode][t]]


def timeout(row):
    return row.get("error") == "AgentTimeoutError"


def summary(tasks):
    print(
        "Denominator",
        len(tasks),
        "limits",
        Counter(limits[t] for t in tasks),
        "median",
        statistics.median(limits[t] for t in tasks),
    )
    for mode, table in allrows.items():
        rows = [table[t] for t in tasks if "reward" in table[t]]
        print(
            mode,
            len(rows),
            "passed",
            sum(r["reward"] == 1 for r in rows),
            "scored",
            sum(r["reward"] in (0, 1) for r in rows),
            "timeout",
            sum(map(timeout, rows)),
            "timeout and pass",
            sum(timeout(r) and r["reward"] == 1 for r in rows),
            "errors",
            Counter(r.get("error") or "ok" for r in rows),
        )
    print(
        "BF16 longer than default",
        sum(durations[t] > limits[t] for t in tasks),
        "of which passed",
        sum(durations[t] > limits[t] and control[t]["reward"] == 1 for t in tasks),
    )


def paired(a, b):
    pairs = Counter(zip(a, b))
    n = pairs[True, False] + pairs[False, True]
    k = min(pairs[True, False], pairs[False, True])
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    print("D versus RAM", pairs, "p", round(p, 6))


shared = [t for t in names if t in finished("decoder") and t in finished("ram")]
summary(names)
summary(shared)
paired([timeout(current["decoder"][t]) for t in shared], [timeout(current["ram"][t]) for t in shared])
both = [t for t in shared if all(current[k][t]["reward"] in (0, 1) for k in current)]
print(
    "Jointly scored", len(both), [sum(current[m][t]["reward"] == 1 for t in both) for m in ["decoder", "ram"]]
)
paired([timeout(current["decoder"][t]) for t in both], [timeout(current["ram"][t]) for t in both])
with (target / "bf16-comparison.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["task", "task_checksum", "llama_timeout_s", "bf16_timeout_s", "bf16_past_llama_limit"]
        + [m + "_" + k for m in allrows for k in ("finished", "reward", "exception", "agent_s")]
    )
    for t in names:
        vals = [t, control[t]["checksum"], limits[t], 28800, int(durations[t] > limits[t])]
        for table in allrows.values():
            r = table[t]
            vals.extend([int("reward" in r), r.get("reward"), r.get("error"), r.get("agent_s")])
        w.writerow(vals)
