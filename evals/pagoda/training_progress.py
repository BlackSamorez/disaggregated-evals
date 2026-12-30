"""Render aggregate metrics from refresh runs in the Pagoda README."""

import argparse
import fcntl
import json
from datetime import datetime, timezone
from pathlib import Path

START = "<!-- refresh:start -->"
END = "<!-- refresh:end -->"
PHASES = {
    "new": "starting",
    "collecting": "sampling",
    "collected": "packing",
    "packing": "packing",
    "packed": "packed",
    "training": "training",
    "trained": "exporting",
    "exporting": "exporting",
    "complete": "round complete",
}


def records(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def active(lock):
    if lock.is_file():
        with lock.open() as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def status(tag, trace):
    devices = "-"
    phase = "queued"
    step = count = valid = stage = attempts = 0
    loss = "-"
    experiment = trace / "experiment.json"
    if experiment.exists():
        config = json.loads(experiment.read_text())
        if (config["turns"], config["training_steps"], config["prompts_per_turn"]) != (4, 50, 6400):
            raise ValueError(f"{tag} has a different training schedule")
        gpus = sorted(config["devices"])
        devices = (
            f"{gpus[0]}-{gpus[-1]}"
            if gpus == list(range(gpus[0], gpus[-1] + 1))
            else ", ".join(map(str, gpus))
        )
        phase = "starting"
    for state in sorted(trace.glob("[0-3]/state.json")):
        stage = int(state.parent.name) + 1
        phase = PHASES[json.loads(state.read_text())["phase"]]
        logs = state.parent / "logs"
        attempts = 0
        for row in records(logs / "rollout_metrics.jsonl"):
            attempts += 1
            valid += int(row["completed"])
        count += attempts
        for row in records(logs / "train_metrics.jsonl"):
            if row["campaign_step"] >= step:
                step = row["campaign_step"]
                loss = f"{row['loss']:.5f}"
    if (trace / "verified-final-exports.json").exists() and step == 200:
        phase = "export verified"
        devices = "-"
    elif active(trace / "runner.lock"):
        if phase == "queued":
            phase = "starting"
    elif phase != "queued":
        phase = "verifying" if stage == 4 and phase == "round complete" else "stopped"
        devices = "-"
    elif (trace / "launch.exit").exists():
        phase = "stopped"
    if phase == "queued" and tag == "IQ3_S":
        phase = "queued after IQ2_S"
    current = f"{attempts:,}/6,400" if stage else "-"
    return (
        f"| {tag} | {phase} | {devices} | {stage}/4 | {current} | {count:,}/25,600 | "
        f"{valid:,} | {step}/200 | {loss} |"
    )


def update(path, campaign, iq2_xs):
    traces = {"IQ2_XS": iq2_xs}
    for tag in ("IQ2_S", "IQ3_XXS", "IQ3_S"):
        traces[tag] = Path((campaign / tag / "path").read_text().strip())
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows = [status(tag, trace) for tag, trace in traces.items()]
    section = [
        START,
        "## NVFP4 refresh training",
        "",
        f"Updated {now}. Each of four rounds samples 6,400 rollouts and then runs 50 optimizer steps. Completed rollouts exclude failed attempts. Last loss is the loss at the latest completed optimizer step.",
        "",
        "| Decoder | Phase | B200 GPUs | Round | Round attempts | Total attempts | Completed rollouts | Steps | Last loss |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Pagoda runs on a separate RTX 5090 as each checkpoint becomes available. The [vLLM and NIXL Terminal-Bench comparison](evals/terminal2.1/#gsq-rco-refresh-with-vllm-and-nixl) uses the four final exports after training.",
        END,
    ]
    text = path.read_text()
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) >= text.index(END):
        raise ValueError("Expected one refresh section in the README")
    path.write_text(text.split(START)[0] + "\n".join(section) + text.split(END)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("readme", type=Path)
    p.add_argument("--campaign", required=True, type=Path)
    p.add_argument("--iq2-xs", required=True, type=Path)
    args = p.parse_args()
    update(args.readme, args.campaign, args.iq2_xs)
