"""Read completed trials and in-flight turns without contacting the server."""

import argparse
import csv
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
from statistics import median

from arms import DECODERS, EFFORTS, GROUPS, LABELS, PREFILLERS, STEPS
from itertools import product


def lines(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.endswith("\n"):
                    yield json.loads(line)


def tool_seconds(run, now=None):
    """Count overlapping Pi tool calls once. Include browser work inside each call."""
    path = run / "pi/agent.jsonl"
    if not path.is_file():
        return None
    active = set()
    start = elapsed = 0.0
    for item in lines(path):
        event = item["event"]
        if event["type"] == "tool_execution_start":
            if not active:
                start = item["time"]
            active.add(event["toolCallId"])
        elif event["type"] == "tool_execution_end":
            active.remove(event["toolCallId"])
            if not active:
                elapsed += item["time"] - start
    if active:
        if now is None:
            raise ValueError(f"{run.name}: unfinished tool call")
        elapsed += max(0, now - start)
    return elapsed


def omitted_turns(run, turns):
    """Check reasoning-only Pi responses against the next serialized request."""
    omitted = set()
    index = 0
    for item in lines(run / "pi/agent.jsonl"):
        event = item["event"]
        if event["type"] != "message_end" or event["message"]["role"] != "assistant":
            continue
        index += 1
        if index >= len(turns):
            break
        parts = event["message"]["content"]
        if not parts or any(p["type"] != "thinking" for p in parts):
            continue
        reasoning = "\n".join(p["thinking"] for p in parts)
        with gzip.open(run / "turns" / f"{index + 1:04d}.request.json.gz", "rt") as f:
            messages = json.load(f)["messages"]
        if reasoning and not any(
            m.get("reasoning_content") == reasoning for m in messages if m["role"] == "assistant"
        ):
            omitted.add(index)
    return omitted


def verify(run, result, turns, queue):
    def require(condition, message):
        if not condition:
            raise ValueError(f"{run.name}: {message}")

    from server import PROJECTOR

    cmd = json.loads((run / "command.json").read_text())
    props = json.loads((run / "props.json").read_text())
    require(run.name == f"{result['arm']}-{result['effort']}", "trial mismatch")
    require(result["budget"] == queue["budget"], "incorrect budget")
    model = DECODERS[result["arm"]]
    require(
        Path(cmd[cmd.index("-m") + 1]).name == model == Path(props["model_path"]).name, "decoder mismatch"
    )
    require(
        props["total_slots"] == 1 and props["default_generation_settings"]["n_ctx"] >= queue["budget"],
        "slot size",
    )
    require(Path(cmd[cmd.index("--mmproj") + 1]).name == PROJECTOR, "projector mismatch")
    weights = [model, PROJECTOR]
    prefiller = PREFILLERS.get(result["arm"])
    require(("--prefiller" in cmd) == bool(prefiller), "incorrect prefiller flag")
    require(("--prefiller-carve-out" in cmd) == bool(prefiller), "incorrect carve-out flag")
    if prefiller:
        require(Path(cmd[cmd.index("--prefiller") + 1]).name == prefiller, "prefiller mismatch")
        weights.append(prefiller)
    verified = {r["name"]: r["sha256"] for r in lines(run.parent / "verified.jsonl")}
    require(all(verified.get(w) == queue["weights"][w] for w in weights), "unverified weights")
    if result["arm"] != "bf16":
        gpu = re.search(
            r"offloaded (\d+)/(\d+) layers to GPU", (run / "server.log").read_text(errors="replace")
        )
        require(gpu and gpu[1] == gpu[2], "partial decoder GPU offload")
    require(cmd[cmd.index("--reasoning-effort") + 1] == result["effort"], "server effort mismatch")
    require(cmd[cmd.index("-ctxcp") + 1] == "1", "expected one recurrent checkpoint")
    require(len(turns) == result["calls"], "missing turns")
    if len(turns) > 1:
        require(result["cache_hits"] > 0, "no cache reuse on follow-ups, check recurrent checkpoints")
    require(result["context_used"] == turns[-1]["used"], "context count mismatch")
    require(result["generated"] == sum(t["generated"] for t in turns), "generation count mismatch")
    require(result["status"] == "budget_exhausted" or result["reviews"] == 2, "missing reviews")
    if queue["draft"]:
        require(int(cmd[cmd.index("--spec-draft-n-max") + 1]) == queue["draft"], "incorrect draft length")
        require("draft-mtp" in cmd and result["draft_tokens"] > 0, "inactive MTP")
    checked = set()
    for i, t in enumerate(turns, 1):
        usage, tm = t["usage"], t["timings"]
        require(t["turn"] == i, "turn order")
        require(usage["total_tokens"] == t["used"] <= queue["budget"], "context limit")
        require(t["generated"] == usage["completion_tokens"] == tm["predicted_n"], "output count")
        require(usage["prompt_tokens"] == tm["cache_n"] + tm["prompt_n"], "prompt count")
        require(t["generated"] <= t["max_tokens"] <= queue["budget"] - t["prompt"], "prediction limit")
        prefix = run / "turns" / f"{i:04d}"
        with gzip.open(str(prefix) + ".request.json.gz", "rt") as f:
            req = json.load(f)
        require(req["reasoning_effort"] == result["effort"], "request effort mismatch")
        require(req["max_tokens"] == t["max_tokens"] and req["seed"] == queue["seed"], "request settings")
        for m in req["messages"]:
            if isinstance(m.get("content"), list):
                for part in m["content"]:
                    if part["type"] == "image_url":
                        import base64

                        data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1], validate=True)
                        checked.add(hashlib.sha256(data).hexdigest())
        with gzip.open(str(prefix) + ".stream.jsonl.gz", "rt") as f:
            last = 0
            streamed = None
            for line in f:
                offset, packet = json.loads(line)
                require(offset >= last, "non-monotonic stream clock")
                last = offset
                if packet.get("usage"):
                    streamed = packet["usage"]
            require(streamed == usage, "missing final stream usage")
    screenshots = {e["sha256"] for e in lines(run / "events.jsonl") if e["event"] == "screenshot"}
    if result["status"] == "finished":
        require(not screenshots or checked & screenshots, "screenshot missing in model input")
    if result["html"]:
        source = run / "pi/work/index.html"
        require(
            not source.is_symlink() and hashlib.sha256(source.read_bytes()).hexdigest() == result["html"],
            "artifact hash",
        )
    return len(checked & screenshots)


def summary(run, result, turns):
    tm = [t["timings"] for t in turns]
    ttf = [t["first_delta_s"] for t in turns if t["first_delta_s"] is not None]
    followup = [t["first_delta_s"] for t in turns[1:] if t["first_delta_s"] is not None]
    server = (run / "server.log").read_text(errors="replace")
    gpu = re.findall(r"offloaded (\d+/\d+) layers to GPU", server)
    last = result.get("render") or {}
    frames = last.get("screenshots", [])
    errors = [d for d in last.get("diagnostics", []) if d.get("type") != "warning"]
    return dict(
        trial=run.name,
        status=result["status"],
        calls=len(turns),
        peak_context=max(t["used"] for t in turns),
        length_stops=sum(t["finish"] == "length" for t in turns),
        generated=result["generated"],
        context=result["context_used"],
        processed=result["prompt_processed"],
        cached=result["cache_hits"],
        cached_followups=sum(t.get("cache_n", 0) > 0 for t in tm[1:]),
        cache_fraction=result["cache_hits"] / sum(t["prompt"] for t in turns),
        draft=result["draft_tokens"],
        accepted=result["accepted"],
        acceptance=result["acceptance"],
        task_s=result["task_s"],
        load_s=result["load_s"],
        total_s=result["wall_s"],
        model_s=result["model_s"],
        prefill_s=result["prompt_s"],
        decode_s=result["decode_s"],
        browser_s=result["browser_s"],
        tool_s=tool_seconds(run),
        median_ttft_s=median(ttf) if ttf else None,
        initial_ttft_s=turns[0]["first_delta_s"],
        median_followup_ttft_s=median(followup) if followup else None,
        decode_tps=sum(t["predicted_n"] - 1 for t in tm) / result["decode_s"] if result["decode_s"] else None,
        per_1k_generated_s=result["task_s"] * 1000 / result["generated"] if result["generated"] else None,
        gpu_layers=gpu[0] if gpu else "",
        reviews=result["reviews"],
        screenshots=result["screenshots"],
        revisions=result["revisions"],
        final_errors=len(errors) if frames else None,
        html_sha256=result["html"],
        frame="history/frames/" + Path(frames[-1]).name if frames else "",
    )


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pair_rows(rows):
    """Compare audited summaries within each decoder format and reasoning effort."""
    by_name = {r["trial"]: r for r in rows}
    pairs = []
    for control, group in GROUPS.items():
        for paired, effort in product(group[1:], EFFORTS):
            a = by_name.get(f"{paired}-{effort}")
            b = by_name.get(f"{control}-{effort}")
            if not a or not b:
                continue

            def delta(key, cast=float):
                return cast(a[key]) - cast(b[key])

            pairs.append(
                dict(
                    decoder=LABELS[control],
                    step=STEPS[paired],
                    effort=effort,
                    task_delta_s=delta("task_s"),
                    task_ratio=float(a["task_s"]) / float(b["task_s"]),
                    prefill_delta_s=delta("prefill_s"),
                    decode_delta_s=delta("decode_s"),
                    tool_delta_s=delta("tool_s")
                    if all(r["tool_s"] not in (None, "") for r in (a, b))
                    else None,
                    generated_delta=delta("generated", int),
                    processed_delta=delta("processed", int),
                )
            )
    return pairs


def report(root, audit=False, export=False):
    queue = json.loads((root / "queue.json").read_text())
    rows, details = [], []
    print(
        "trial             status               calls  generated    context  task(s)  prompt(s) decode(s) browser(s)"
    )
    for arm, effort in queue["queue"]:
        run = root / f"{arm}-{effort}"
        turns = list(lines(run / "turns.jsonl"))
        result = run / "result.json"
        if not result.exists():
            status = "pending"
            if run.exists():
                status = "failed" if (run / "failure.txt").exists() else "incomplete"
            print(
                f"{run.name:<17} {status:<19} {len(turns):>6} {sum(t['generated'] for t in turns):>10} {turns[-1]['used'] if turns else 0:>10}"
            )
            continue
        data = json.loads(result.read_text())
        verified = verify(run, data, turns, queue) if audit else None
        row = summary(run, data, turns)
        row["unique_images_verified"] = verified
        omitted = omitted_turns(run, turns)
        row["omitted_replies"] = len(omitted)
        row["omitted_response_tokens"] = sum(t["generated"] for t in turns if t["turn"] in omitted)
        row["omitted_decode_s"] = (
            sum(t["timings"]["predicted_ms"] for t in turns if t["turn"] in omitted) / 1000
        )
        rows.append(row)
        print(
            f"{run.name:<17} {row['status']:<19} {len(turns):>6} {row['generated']:>10} {row['context']:>10} "
            f"{row['task_s']:>8.1f} {row['prefill_s']:>10.1f} {row['decode_s']:>9.1f} {row['browser_s']:>10.1f}"
        )
        for t in turns:
            details.append(
                dict(
                    trial=run.name,
                    omitted_from_next_request=t["turn"] in omitted,
                    **{k: v for k, v in t.items() if k not in ("usage", "timings")},
                    **{
                        k: t["timings"].get(k, 0)
                        for k in (
                            "cache_n",
                            "prompt_n",
                            "prompt_ms",
                            "predicted_n",
                            "predicted_ms",
                            "draft_n",
                            "draft_n_accepted",
                        )
                    },
                )
            )
    pairs = pair_rows(rows)
    for pair in pairs:
        print(
            f"{pair['decoder']} step {pair['step']} {pair['effort']}: ODP / decoder wall time {pair['task_ratio']:.3f}, prompt delta {pair['prefill_delta_s']:+.1f}s, generated delta {pair['generated_delta']:+d}"
        )
    if export and rows:
        write_csv(root / "summary.csv", rows)
        write_csv(root / "turns.csv", details)
        if pairs:
            write_csv(root / "pairs.csv", pairs)
        else:
            (root / "pairs.csv").unlink(missing_ok=True)
        items = [
            '<!doctype html><meta charset="utf-8"><title>Pagoda</title><style>body{background:#121621;color:#eee;font:16px system-ui;margin:2em}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:1em}img{width:100%}a{color:#acf}</style><h1>Pagoda on RTX 5090</h1><main>'
        ]
        for r in rows:
            name = html.escape(r["trial"])
            items.append(
                f"<section><h2>{name}</h2><p>{r['task_s']:.1f} s, {r['generated']} generated tokens, {r['status']}</p>"
            )
            if r["frame"]:
                items.append(
                    f'<img src="{name}/{html.escape(r["frame"])}" alt="Final browser capture for {name}">'
                )
            items.append(f'<p><a href="{name}/result.json">Metrics</a></p></section>')
        (root / "gallery.html").write_text("\n".join(items) + "</main>")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--audit", action="store_true", help="Verify all completed request logs, response streams and hashes"
    )
    p.add_argument(
        "--export", action="store_true", help="Write CSVs and a static gallery of browser screenshots"
    )
    args = p.parse_args()
    report(args.root, args.audit, args.export)
