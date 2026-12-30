"""Read Pagoda progress without polling the model server."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from arms import EFFORTS, GROUPS, LABELS
from report import lines, tool_seconds

START = "<!-- pagoda:start -->"
END = "<!-- pagoda:end -->"
DONE = {"finished", "budget_exhausted"}


def snapshot(run, budget, now):
    turns = list(lines(run / "turns.jsonl"))
    events = list(lines(run / "events.jsonl"))
    last = turns[-1] if turns else {}
    used = last.get("used", 0)
    turn = last.get("turn", 0)
    started = next(
        (e["timestamp"] for e in events if e["event"] == "agent_start"), None
    )
    elapsed = now - started if started else None
    status = "pending"
    result = run / "result.json"
    if result.exists():
        data = json.loads(result.read_text())
        if (
            data["status"] not in DONE
            or data["calls"] != turn
            or data["context_used"] != used
        ):
            raise ValueError(f"{run.name}: inconsistent result and turns")
        status, elapsed = data["status"], data["task_s"]
    elif (run / "failure.txt").exists():
        status, elapsed = "failed", None
    elif events:
        status = "running" if started else "loading"
        request = next((e for e in reversed(events) if e["event"] == "request"), None)
        if request and request["turn"] > turn and request["remaining"] > 0:
            turn, used = request["turn"], request["prompt"]
            status = "in flight"
    return dict(
        trial=run.name,
        status=status,
        turn=turn,
        context=used,
        peak_context=max([used, *(t["used"] for t in turns)]),
        remaining=budget - used,
        generated=sum(t["generated"] for t in turns),
        followups=max(0, len(turns) - 1),
        hits=sum(t["timings"]["cache_n"] > 0 for t in turns[1:]),
        cached=sum(t["timings"]["cache_n"] for t in turns[1:]),
        prefill_s=sum(t["timings"]["prompt_ms"] for t in turns) / 1000
        if turns
        else None,
        decode_s=sum(t["timings"]["predicted_ms"] for t in turns) / 1000
        if turns
        else None,
        tool_s=tool_seconds(run, now) if started else None,
        task_s=elapsed,
    )


def progress(root, arms=None):
    config = json.loads((root / "queue.json").read_text())
    queue, budget = config["queue"], config["budget"]
    if arms:
        efforts = dict.fromkeys(e for _, e in queue)
        queue = [(a, e) for a in arms for e in efforts]
    order = {a: i for i, a in enumerate(LABELS)}
    queue = sorted(queue, key=lambda pair: order.get(pair[0], len(order)))
    now = time.time()
    rows = [snapshot(root / f"{a}-{e}", budget, now) for a, e in queue]
    completed = sum(r["status"] in DONE for r in rows)
    return dict(
        timestamp=now, budget=budget, completed=completed, total=len(rows), trials=rows
    )


def collage(rows, artifacts):
    done = {r["trial"] for r in rows if r["status"] in DONE}
    figures = []
    for decoder, group in GROUPS.items():
        name = LABELS[decoder]
        figure = artifacts / f"comparison-{name}.png"
        if figure.is_file() and any(
            f"{arm}-{effort}" in done for arm in group for effort in EFFORTS
        ):
            figures.extend(
                [
                    "",
                    f"#### {name}",
                    "",
                    f"![{name} decoder and NVFP4 task times]({figure})",
                ]
            )
    if not figures:
        return []
    return [
        "",
        "### Final browser captures",
        "",
        "Each caption shows elapsed task time. The table links to the original 1280 by 720 captures and replays.",
        *figures,
    ]


def markdown(data, artifacts=None):
    utc = datetime.fromtimestamp(data["timestamp"], timezone.utc)
    out = [
        "## Pagoda on RTX 5090",
        "",
        f"**{data['completed']}/{data['total']} runs complete** as of {utc:%Y-%m-%d %H:%M UTC}. "
        f"Each run has a {data['budget']:,}-token context limit and no time limit.",
        "",
        "Numbers in parentheses are decoder-specific optimizer updates. Step 0 uses the actual starting projections from the earlier IQ2_XXS refresh. Step 200 is the final export.",
        "",
        "Runs use one GPU sequentially. Context shows the latest confirmed count, including the prompt during generation. "
        "Generated is cumulative across responses. It can exceed the context limit when a later request omits truncated reasoning. "
        "Cache hits count follow-ups that reused a prefix.",
        "",
        "All times are in **minutes**. Prefill and decode cover completed responses. Tools include browser captures during calls. "
        "Total is agent wall time including overhead and excluding model loading.",
        "",
        "| Qwen3.8-27B + MTP | Effort | Status | Turn | Context | Generated | Cache hits | Prefill | Decode | Tools | Total | Replay |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in data["trials"]:
        name = row["trial"]
        arm, effort = name.split("-")
        times = [
            f"{row[k] / 60:.2f}" if row[k] is not None else "-"
            for k in ("prefill_s", "decode_s", "tool_s", "task_s")
        ]
        counts = [f"{row[k]:,}" for k in ("turn", "context", "generated")]
        if row["status"] == "pending":
            counts = ["-"] * 3
        links = []
        if artifacts:
            for ext, label in (("png", "Final"), ("mp4", "MP4")):
                if (artifacts / f"{name}.{ext}").is_file():
                    links.append(f"[{label}]({artifacts}/{name}.{ext})")
        video = " / ".join(links) or "-"
        hits = f"{row['hits']}/{row['followups']}" if row["followups"] else "-"
        status = row["status"].replace("_", " ")
        out.append(
            "| "
            + " | ".join([LABELS[arm], effort, status, *counts, hits, *times, video])
            + " |"
        )
    if artifacts:
        links = [
            f"[{p.stem}]({p})"
            for p in (artifacts / f"{k}.csv" for k in ("summary", "turns", "pairs"))
            if p.is_file()
        ]
        if links:
            out.extend(
                ["", "Metrics for completed runs in CSV format  " + " | ".join(links)]
            )
        out.extend(collage(data["trials"], artifacts))
    return "\n".join(out)


def update(path, section):
    text = path.read_text()
    if START not in text and END not in text:
        text = text.rstrip() + f"\n\n{START}\n{END}\n"
    if (
        text.count(START) != 1
        or text.count(END) != 1
        or text.index(START) > text.index(END)
    ):
        raise ValueError("invalid Pagoda section markers")
    path.write_text(
        text.split(START)[0] + START + "\n" + section + "\n" + END + text.split(END)[1]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-stages",
        action="store_true",
        help="Include every decoder, seed and 50-step checkpoint",
    )
    selection.add_argument(
        "--arms",
        nargs="+",
        choices=LABELS,
        help="Override the queue arms during a handoff",
    )
    p.add_argument("--watch", type=float, metavar="SECONDS")
    p.add_argument("--json", action="store_true")
    p.add_argument("--readme", type=Path, help="Update only the marked Pagoda section")
    p.add_argument(
        "--artifacts",
        type=Path,
        help="Published results directory relative to the README",
    )
    args = p.parse_args()
    if args.all_stages:
        args.arms = [arm for group in GROUPS.values() for arm in group]
    if args.artifacts and (
        args.artifacts.is_absolute() or ".." in args.artifacts.parts
    ):
        p.error("--artifacts must be a relative path inside the repository")
    while True:
        data = progress(args.root, args.arms)
        table = markdown(data, args.artifacts)
        if args.readme:
            update(args.readme, table)
        if args.watch:
            print("\033[2J\033[H", end="")
        print(json.dumps(data) if args.json else table, flush=True)
        if not args.watch or data["completed"] == data["total"]:
            break
        time.sleep(args.watch)
