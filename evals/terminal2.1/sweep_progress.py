"""Summarize only aggregate Harbor results for the four training-matched pairs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import report
from sweep_vllm import TAGS


def table(root):
    probe = root / TAGS[0] / "probe/eval/probe.json"
    lines = ["## Terminal-Bench 2.1 with vLLM and NIXL", ""]
    lines.append(
        "The [78-task subset](evals/terminal2.1/tasks-refresh.txt) has one attempt per task and configuration. Each pair uses the step-200 prefiller. The [eight-GPU sweep](evals/terminal2.1/#eight-gpu-terminal-bench-sweep) evaluates the same tasks on both arms."
    )
    lines.append("")
    if probe.is_file():
        plan = next(root.glob("*/*/eval/plan.json"), None)
        if plan:
            parallel = json.loads(plan.read_text())["parallel"]
            lines.append(
                f"Up to {parallel} concurrent trials per decoder. Finished includes unscored attempts. Timeouts may also have a verifier score. Paired wins and losses count tasks with matching checksums and two scores."
            )
        else:
            lines.append("Throughput calibration complete. Starting the model servers.")
    elif (root / TAGS[0] / "probe").exists():
        lines.append("Measuring throughput before starting the scored tasks.")
    else:
        lines.append("Queued after training.")
    lines += [
        "",
        "| Qwen3.8-27B | Finished | Scored | Passed | Timeouts | Paired wins | Paired losses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    total = 0
    for tag in TAGS:
        path = root / tag
        roots = [path / x / "eval" for x in ("decoder0", "decoder1", "nixl")]
        modes = report.merge([d for d in roots if (d / "plan.json").is_file()])
        scores = {}
        for mode, label in (("decoder", tag), ("nixl", f"{tag} + NVFP4")):
            scored = {}
            timeouts = finished = 0
            for task, row in modes[mode].items():
                if not row or row.get("unfinished"):
                    continue
                finished += 1
                timeouts += "Timeout" in (row["error"] or "")
                if row["reward"] in (0, 1):
                    scored[(task, row["checksum"])] = row["reward"]
            total += finished
            wins = losses = "-"
            scores[mode] = scored
            if mode == "nixl":
                control = scores["decoder"]
                both = {k for k in scored.keys() & control.keys() if k[1]}
                if both:
                    wins = sum(scored[k] > control[k] for k in both)
                    losses = sum(scored[k] < control[k] for k in both)
            passed = sum(v == 1 for v in scored.values()) if scored else "-"
            lines.append(
                f"| {label} | {finished}/78 | {len(scored)} | {passed} | {timeouts if finished else '-'} | {wins} | {losses} |"
            )
    if total:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines.insert(2, f"**{total}/624 trials finished** as of {now}.")
        lines.insert(3, "")
    return "\n".join(lines)


def update(path, root):
    start, end = "<!-- tb21:start -->", "<!-- tb21:end -->"
    text = path.read_text()
    if start not in text and end not in text:
        anchor = "<!-- pagoda:end -->"
        if text.count(anchor) != 1:
            raise ValueError("Missing Pagoda section")
        text = text.replace(anchor, f"{anchor}\n\n{start}\n{end}")
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError("Invalid Terminal-Bench section")
    path.write_text(text.split(start)[0] + start + "\n" + table(root) + "\n" + end + text.split(end)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sweep", type=Path)
    p.add_argument("--readme", type=Path)
    args = p.parse_args()
    if args.readme:
        update(args.readme, args.sweep)
    else:
        print(table(args.sweep))
