"""Compare stock Harbor trial results against the tasks in one or more run plans."""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median


def seconds(phase):
    if phase and phase.get("started_at") and phase.get("finished_at"):
        start = datetime.fromisoformat(phase["started_at"])
        return (datetime.fromisoformat(phase["finished_at"]) - start).total_seconds()
    return None


def load(root):
    modes = defaultdict(dict)
    for job in json.loads((root / "plan.json").read_text())["jobs"]:
        rows = modes[job["mode"]]
        for task in job["tasks"]:
            if task in rows:
                raise ValueError(f"duplicate planned task {job['mode']}/{task}")
            rows[task] = {}
        for path in (root / "jobs" / job["name"]).glob("*/result.json"):
            trial = json.loads(path.read_text())
            task = trial["task_name"].removeprefix("terminal-bench/")
            if task not in job["tasks"] or rows[task]:
                raise ValueError(f"unexpected or duplicate trial at {path}")
            if not trial.get("finished_at"):
                rows[task] = {"unfinished": True}
                continue
            verifier = trial.get("verifier_result") or {}
            agent = trial.get("agent_result") or {}
            rows[task] = {
                "checksum": trial.get("task_checksum"),
                "reward": (verifier.get("rewards") or {}).get("reward"),
                "error": (trial.get("exception_info") or {}).get("exception_type"),
                "agent_s": seconds(trial.get("agent_execution")),
                "trial_s": seconds(trial),
                "input": agent.get("n_input_tokens"),
                "cached": agent.get("n_cache_tokens"),
                "output": agent.get("n_output_tokens"),
            }
    return modes


def show_tasks(label, tasks):
    if tasks:
        print(f"  {label} ({len(tasks)})  {', '.join(sorted(tasks))}")


def report(mode, rows):
    issues = defaultdict(list)
    passed = failed = 0
    for name, row in rows.items():
        if not row:
            issues["missing"].append(name)
        elif row.get("unfinished"):
            issues["unfinished"].append(name)
        elif row["reward"] == 1:
            passed += 1
        elif row["reward"] == 0:
            failed += 1
        else:
            issues["unscored"].append(name)
        # Harbor can still verify a task after an agent timeout.
        if row.get("error"):
            issues[row["error"]].append(name)

    print(
        f"{mode}  {passed}/{len(rows)} passed out of all planned trials, {failed} scored zero, {passed + failed} scored"
    )
    for label, tasks in sorted(issues.items()):
        show_tasks(label, tasks)
    for key in ("agent_s", "trial_s", "input", "cached", "output"):
        values = [r[key] for r in rows.values() if r.get(key) is not None]
        if values:
            print(f"  {key}  median {median(values):g}, sum {sum(values):g}, n={len(values)}")


def compare(decoder, other, label="RAM"):
    tasks = set(decoder) | set(other)
    both = {t for t in decoder.keys() & other.keys() if "reward" in decoder[t] and "reward" in other[t]}
    matched = {t for t in both if decoder[t]["checksum"] == other[t]["checksum"]}
    paired = [t for t in matched if decoder[t].get("reward") in (0, 1) and other[t].get("reward") in (0, 1)]
    wins = [t for t in paired if other[t]["reward"] > decoder[t]["reward"]]
    losses = [t for t in paired if other[t]["reward"] < decoder[t]["reward"]]
    ties = len(paired) - len(wins) - len(losses)
    print(
        f"Scored pairs  {len(paired)}/{len(tasks)}, {label} wins {len(wins)}, losses {len(losses)}, ties {ties}"
    )
    if paired:
        for mode, rows in (("decoder", decoder), (label.lower(), other)):
            print(
                f"  {mode}  {sum(rows[t]['reward'] == 1 for t in paired)}/{len(paired)} passed on scored pairs"
            )
    show_tasks(f"{label} wins", wins)
    show_tasks(f"{label} losses", losses)
    show_tasks("unpaired", tasks.difference(paired))
    show_tasks("task checksum mismatch", both - matched)
    timed = [
        t for t in matched if decoder[t].get("agent_s") is not None and other[t].get("agent_s") is not None
    ]
    if timed:
        delta = [other[t]["agent_s"] - decoder[t]["agent_s"] for t in timed]
        print(f"Median paired agent seconds ({label} - decoder)  {median(delta):+.2f}, n={len(timed)}")


def merge(roots):
    combined = defaultdict(dict)
    for root in roots:
        for mode, rows in load(root).items():
            if combined[mode].keys() & rows.keys():
                raise ValueError(f"Duplicate {mode} tasks in {root}")
            combined[mode].update(rows)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="+")
    args = parser.parse_args()
    modes = merge(args.out)
    print("Token totals include cached tokens in input. Timings and usage include failures when recorded.")
    for mode, rows in modes.items():
        report(mode, rows)
    if "decoder" in modes and "ram" in modes:
        compare(modes["decoder"], modes["ram"])
    if "decoder" in modes and "nixl" in modes:
        compare(modes["decoder"], modes["nixl"], "NIXL")


if __name__ == "__main__":
    main()
