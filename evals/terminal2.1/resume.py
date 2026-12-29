#!/usr/bin/env python3
"""Dry-run Harbor job reconciliation unless --resume is explicitly supplied."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import run

here = Path(__file__).resolve().parent
out = Path.home() / "odp-tb21-gsq-iq2-xs-refresh"
state_dir = here.parents[1] / ".cache/iq2-refresh/terminal21"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


async def pending(name):
    from harbor.job import Job
    from harbor.models.job.config import JobConfig

    source = out / "jobs" / name
    cfg = JobConfig.model_validate_json((out / f"{name}.json").read_text())
    stored = JobConfig.model_validate_json((source / "config.json").read_text())
    if cfg != stored:
        raise ValueError(f"{name}: Harbor config changed")
    # Reconcile a copy so a dry run cannot modify any trial directory.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / name
        dest.mkdir()
        shutil.copy2(source / "result.json", dest / "result.json")
        cfg.jobs_dir = Path(tmp)
        (dest / "config.json").write_text(cfg.model_dump_json())
        for trial in source.iterdir():
            if not trial.is_dir():
                continue
            result = read(trial / "result.json")
            if (
                not result.get("finished_at")
                or (result.get("exception_info") or {}).get("exception_type") == "CancelledError"
            ):
                raise ValueError(f"Unarchived interrupted trial: {trial}")
            directory = dest / trial.name
            directory.mkdir()
            shutil.copy2(trial / "result.json", directory / "result.json")
            tr = read(trial / "config.json")
            if Path(tr["trials_dir"]) != source:
                raise ValueError(f"Invalid trials path: {trial}")
            tr["trials_dir"] = str(dest)
            (directory / "config.json").write_text(json.dumps(tr))
        job = await Job.create(cfg)
        try:
            return sorted(t.task.path.name for t in job._remaining_trial_configs)
        finally:
            job._close_logger_handlers()


async def main(resume):
    snapshot = read(state_dir / "paused.json")
    if sha(out / "plan.json") != snapshot["plan"]:
        raise ValueError("Changed evaluation plan")
    for path, digest in snapshot["finished"].items():
        if sha(out / path) != digest:
            raise ValueError(f"Changed trial: {path}")
    todo = []
    total = 0
    for job in read(out / "plan.json")["jobs"]:
        name = job["name"]
        expected = snapshot["remaining"][name]
        if not expected:
            continue
        if sha(out / f"{name}.json") != snapshot["configs"][name]:
            raise ValueError(f"{name}: changed configuration")
        missing = await pending(name)
        if not set(missing) <= set(expected) or job["mode"] != "ram":
            raise ValueError(f"{name}: unexpected trials {missing}")
        if missing:
            print(name, *missing, flush=True)
            total += len(missing)
            todo.append(job)
    print(f"{len(snapshot['finished'])} original trial files verified, {total} trials pending", flush=True)
    if not resume or not todo:
        return
    inputs = read(state_dir / "inputs.json")
    # The original plan names the pre-migration binary. Verify the relocated copy before launch.
    server = state_dir / "bin/llama-server"
    for record in (state_dir / "SHA256SUMS").read_text().splitlines():
        digest, name = record.split()
        if sha(state_dir / name) != digest:
            raise ValueError(f"Changed snapshot: {name}")
    for job in todo:
        job["command"][0] = str(server)
    cmd = todo[0]["command"]
    args = SimpleNamespace(
        out=out, check=False, ctx=131072, server=Path(cmd[0]), decoder=Path(cmd[cmd.index("-m") + 1])
    )
    prefiller = Path(cmd[cmd.index("--prefiller") + 1])
    if sha(args.decoder) != inputs["decoder_sha256"] or sha(prefiller) != inputs["prefiller_sha256"]:
        raise ValueError("Changed model weights")
    free = run.free_gpus()
    if not free:
        raise RuntimeError("No free GPUs")
    # Keep the original assignments when available and serialize if fewer GPUs are free.
    groups = {gpu: [] for gpu in free}
    for job in sorted(todo, key=lambda x: x["gpu"] not in groups):
        gpu = job["gpu"] if job["gpu"] in groups else min(groups, key=lambda g: len(groups[g]))
        groups[gpu].append(dict(job, gpu=gpu))

    async def worker(jobs):
        for job in jobs:
            await run.run_job(args, job)

    async with asyncio.TaskGroup() as group:
        for jobs in groups.values():
            if jobs:
                group.create_task(worker(jobs))
    for job in todo:
        if await pending(job["name"]):
            raise RuntimeError("Remaining trials after resume")
    with (out / "report.txt").open("w") as f:
        subprocess.run([sys.executable, here / "report.py", out], stdout=f, check=True)
    print((out / "report.txt").read_text())
    subprocess.run([sys.executable, here / "compare_bf16.py"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    os.environ.update(
        OPENAI_API_KEY="local", LITELLM_LOCAL_MODEL_COST_MAP="True", NO_PROXY="localhost,127.0.0.1"
    )
    with (state_dir / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(main(options.resume))
