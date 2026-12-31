"""Run the Terminal-Bench 2.1 refresh subset against a validated 1P1D pair and control."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

import run


def metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as f:
        lines = f.read().decode().splitlines()
    result = {}
    for key, name, label in [
        ("bytes", "nixl_bytes_transferred_sum", ""),
        ("failed", "nixl_num_failed_transfers_total", ""),
        ("notifications_failed", "nixl_num_failed_notifications_total", ""),
        ("external", "prompt_tokens_by_source_total", 'source="external_kv_transfer"'),
        ("local", "prompt_tokens_by_source_total", 'source="local_compute"'),
    ]:
        result[key] = sum(
            float(line.split()[-1]) for line in lines if line.startswith(f"vllm:{name}{{") and label in line
        )
    return result


def split(names, digest, shard):
    if shard is None:
        return names
    data = json.loads((run.HERE / "shards.json").read_text())
    first, second = data["shards"]
    if data["subset_sha256"] != digest or len(first) != len(second) or sorted(first + second) != names:
        raise ValueError("Invalid 39-task partition")
    return data["shards"][shard]


async def launch(job, cfg, out, reserve):
    with (out / (job["name"] + ".harbor.log")).open("a") as log:
        command = [str(Path(sys.executable).with_name("harbor")), "run", "--config", str(cfg)]
        if reserve:
            command = [sys.executable, str(run.HERE / "harbor_job.py"), str(cfg), str(reserve)]
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=log,
            stderr=log,
        )
        try:
            if await proc.wait():
                raise RuntimeError(f"Harbor failed for {job['name']}")
        finally:
            await run.stop(proc)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", type=Path, default=run.REFERENCE / ".cache/tasks/terminal-bench-2-1")
    p.add_argument("--port", type=int, default=19750)
    p.add_argument("--consumer", type=int, default=19752)
    p.add_argument("--parallel", type=int, default=6, choices=range(1, 9))
    p.add_argument("--mode", choices=["decoder", "nixl", "both"], default="both")
    p.add_argument("--shard", type=int, choices=[0, 1], help="Run one balanced half of the 78 tasks")
    p.add_argument("--reserve-gib", type=int, default=0, help="Gate new Docker setups on free space on /")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--probe", action="store_true", help="Run synthetic throughput probes only")
    actions.add_argument("--check", action="store_true", help="Validate two synthetic turns on each route")
    actions.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.probe and args.mode != "both":
        p.error("--probe needs both routes")
    if args.reserve_gib < 0:
        p.error("Expected a nonnegative storage reserve")
    args.ctx, args.max_output = 131072, 32768
    args.tasks = args.tasks.resolve(strict=True)
    args.out = args.out.resolve()
    os.environ.update(
        OPENAI_API_KEY="local", LITELLM_LOCAL_MODEL_COST_MAP="True", NO_PROXY="localhost,127.0.0.1"
    )
    from harbor.models.job.config import JobConfig

    selection = run.HERE / "tasks-refresh.txt"
    digest = hashlib.sha256(selection.read_bytes()).hexdigest()
    if digest != "baafa5246810f9b596dd04030fb1518dc532d2bcc7bd8cb99fe7260a619c4472":
        raise ValueError("Unexpected task subset")
    names = split(sorted(selection.read_text().splitlines()), digest, args.shard)
    jobs = []
    configs = {}
    modes = ("decoder", "nixl") if args.mode == "both" else (args.mode,)
    for mode in modes:
        job = dict(mode=mode, name=mode, port=args.port, tasks=names)
        cfg = run.config(args, job)
        cfg["n_concurrent_trials"] = args.parallel
        agent = cfg["agents"][0]
        agent["kwargs"]["api_base"] = f"http://127.0.0.1:{args.port}/{mode}/v1"
        agent["kwargs"]["llm_call_kwargs"] = dict(max_tokens=args.max_output)
        ds = JobConfig.model_validate(cfg).datasets[0]
        paths = await ds.get_task_configs()
        if sorted(t.path.name for t in paths) != sorted(names):
            raise ValueError("Harbor resolved a different task set")
        jobs.append(job)
        configs[mode] = cfg
    if args.dry_run:
        print(f"{len(names)} tasks per arm, {args.parallel} parallel each")
        return
    checks = {}
    before = metrics(args.consumer) if "nixl" in modes else {}
    async with asyncio.TaskGroup() as group:
        for j in jobs:
            checks[j["mode"]] = group.create_task(
                run.check_chat(args, j, agent=configs[j["name"]]["agents"][0])
            )
    after = metrics(args.consumer) if before else {}
    delta = {k: after[k] - before[k] for k in before}
    print("Preflight", modes, delta, flush=True)
    if before and (
        delta["local"] != 2
        or delta["external"] != checks["nixl"].result() - 2
        or delta["bytes"] <= 0
        or delta["failed"]
        or delta["notifications_failed"]
    ):
        raise RuntimeError("Two-turn NIXL transfer was not verified")
    if args.check:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    if args.probe:
        import probe_vllm

        control, pair = await asyncio.gather(*(probe_vllm.measure(args.port, mode) for mode in modes))
        measured = dict(decoder=control, nixl=pair)
        measured["parallel"] = probe_vllm.select(measured)
        (args.out / "probe.json").write_text(json.dumps(measured, indent=2) + "\n")
        return
    plan = dict(
        jobs=jobs,
        subset_sha256=digest,
        parallel=args.parallel,
        shard=args.shard,
        reserve_gib=args.reserve_gib,
        validation=delta,
        before=after,
    )
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    async with asyncio.TaskGroup() as group:
        for j in jobs:
            path = args.out / (j["name"] + ".json")
            path.write_text(json.dumps(configs[j["mode"]], indent=2) + "\n")
            group.create_task(launch(j, path, args.out, args.reserve_gib))
    if not before:
        return
    counters = metrics(args.consumer)
    stats = {k: counters[k] - after[k] for k in after}
    (args.out / "transfers.json").write_text(json.dumps(stats, indent=2) + "\n")
    if stats["external"] <= 0 or stats["bytes"] <= 0 or stats["failed"] or stats["notifications_failed"]:
        raise RuntimeError("Missing or failed NIXL transfers in measured trials")


if __name__ == "__main__":
    asyncio.run(main())
