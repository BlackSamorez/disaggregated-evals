"""Run local, single-slot llama.cpp workers with stock Harbor Terminus-2."""

import argparse
import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = Path(os.environ.get("TERMINAL21_HOME", Path.home() / "llm-refill/evals/terminal2.1"))
MODEL = "Qwen3.8-27B"
SEED = 20261024


def server_command(args, mode, port):
    cmd = [
        str(args.server),
        "-m",
        str(args.decoder),
        "-a",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "--no-warmup",
        "-ngl",
        "all",
        "-sm",
        "none",
        "-fa",
        "on",
        "--fit",
        "on",
        "-np",
        "1",
        "-c",
        str(args.ctx),
        "-b",
        "8192",
        "-ub",
        "8192",
        "-t",
        "4",
        "-tb",
        "4",
        "--no-context-shift",
        "--cache-prompt",
        "-cram",
        "0",
        "--jinja",
        "--reasoning",
        "on",
        "--reasoning-format",
        "deepseek",
        "--reasoning-effort",
        "xhigh",
        "--temp",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0",
        "--repeat-penalty",
        "1.0",
        "--seed",
        str(SEED),
        "--predict",
        str(args.max_output),
        "-lv",
        "4",
    ]
    if mode == "ram":
        cmd += ["--prefiller", str(args.prefiller)]
        if args.carve_out:
            cmd.append("--prefiller-carve-out")
        if args.ram_ctxcp is not None:
            cmd += ["-ctxcp", str(args.ram_ctxcp)]
    return cmd


def free_gpus():
    def query(field):
        output = subprocess.check_output(["nvidia-smi", field, "--format=csv,noheader,nounits"], text=True)
        return output.strip().splitlines()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = visible.split(",") if visible is not None else None
    busy = set(query("--query-compute-apps=gpu_uuid"))
    free = []
    for line in query("--query-gpu=index,uuid,utilization.gpu"):
        idx, uid, util = map(str.strip, line.split(","))
        if allowed is not None and idx not in allowed and uid not in allowed:
            continue
        if uid not in busy and util.isdigit() and int(util) == 0:
            free.append(uid)
    return free


def config(args, job):
    return dict(
        job_name=job["name"],
        jobs_dir=str(args.out / "jobs"),
        n_concurrent_trials=1,
        n_attempts=1,
        datasets=[dict(path=str(args.tasks), task_names=job["tasks"])],
        agents=[
            dict(
                name="terminus-2",
                model_name="openai/" + MODEL,
                kwargs=dict(
                    api_base=f"http://127.0.0.1:{job['port']}/v1",
                    enable_summarize=False,
                    model_info=dict(
                        max_input_tokens=args.ctx,
                        max_output_tokens=args.max_output,
                        input_cost_per_token=0.0,
                        output_cost_per_token=0.0,
                        cache_creation_input_token_cost=0.0,
                        cache_read_input_token_cost=0.0,
                    ),
                    llm_call_kwargs=dict(max_tokens=args.max_output, extra_body={"cache_prompt": True}),
                ),
            )
        ],
    )


async def prepare(args):
    from harbor.models.job.config import JobConfig

    allowed = (HERE / "tasks.txt").read_text().splitlines()
    selected = args.task_list.read_text().splitlines() if args.task_list else args.task or allowed
    names = sorted(set(selected))
    if not names or not set(names) <= set(allowed):
        raise ValueError("Choose tasks listed in tasks.txt")
    gpus = free_gpus() if args.gpus == "auto" else args.gpus.split(",")
    if not gpus or len(set(gpus)) != len(gpus) or not all(gpus):
        raise ValueError("No free GPUs or invalid GPU list")
    gpus = gpus[: len(names)]
    workers = min(len(names), len(gpus) * args.replicas)
    random.Random(SEED).shuffle(names)
    jobs = []
    for i in range(workers):
        rank = i % len(gpus)
        modes = ["decoder", "ram"] if args.mode == "both" else [args.mode]
        if rank % 2:
            modes.reverse()
        for mode in modes:
            port = args.port + len(jobs)
            job = dict(mode=mode, name=f"{mode}-{i}", gpu=gpus[rank], port=port, tasks=names[i::workers])
            job["command"] = server_command(args, mode, job["port"])
            cfg = config(args, job)
            ds = JobConfig.model_validate(cfg).datasets[0]
            paths = await ds.get_task_configs()
            if sorted(t.path.name for t in paths) != sorted(job["tasks"]):
                raise ValueError(f"{job['name']}: Harbor resolved a different task set")
            jobs.append(job)
    args.out.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        path = args.out / (job["name"] + ".json")
        path.write_text(json.dumps(config(args, job), indent=2) + "\n")
    (args.out / "plan.json").write_text(json.dumps(dict(jobs=jobs), indent=2) + "\n")
    print(f"{len(names)} tasks per mode, {len(gpus)} GPUs, {len(jobs)} jobs in {args.out}", flush=True)
    if args.check:
        print("Checking the chat connector only. No benchmark tasks will run.", flush=True)
    return jobs


async def wait_server(proc, args, job):
    import httpx

    url = f"http://127.0.0.1:{job['port']}"
    deadline = time.monotonic() + 300
    async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                raise RuntimeError(f"Server stopped. Check {job['name']}.server.log")
            try:
                if (await client.get("/health")).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.5)
        else:
            raise TimeoutError(url)
        props = (await client.get("/props")).raise_for_status().json()
        if props["total_slots"] != 1 or props["default_generation_settings"]["n_ctx"] != args.ctx:
            raise RuntimeError(f"{url} reported unexpected slot count or context length")
        if Path(props["model_path"]).resolve() != args.decoder:
            raise RuntimeError(f"{url} is serving the wrong model")


async def stop(proc):
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 20)
        except TimeoutError:
            proc.kill()
            await proc.wait()


async def run_job(args, job):
    name = job["name"]
    print(f"Starting {name} on {job['gpu']}", flush=True)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", job["port"]))
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    env["CUDA_VISIBLE_DEVICES"] = job["gpu"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(args.server.parent), env.get("LD_LIBRARY_PATH")])
    )
    with (args.out / f"{name}.server.log").open("w") as log:
        proc = await asyncio.create_subprocess_exec(*job["command"], env=env, stdout=log, stderr=log)
        try:
            await wait_server(proc, args, job)
            if args.check:
                await check_chat(args, job)
                return
            with (args.out / f"{name}.harbor.log").open("w") as hlog:
                harbor = await asyncio.create_subprocess_exec(
                    str(Path(sys.executable).with_name("harbor")),
                    "run",
                    "--config",
                    str(args.out / f"{name}.json"),
                    stdout=hlog,
                    stderr=hlog,
                )
                try:
                    done, _ = await asyncio.wait(
                        [asyncio.create_task(p.wait()) for p in (proc, harbor)],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if proc.returncode is not None or any(t.result() for t in done):
                        raise RuntimeError(f"{name} stopped unexpectedly. Check logs in {args.out}")
                finally:
                    await stop(harbor)
        finally:
            await stop(proc)


async def check_chat(args, job, *, agent=None):
    from harbor.llms.lite_llm import LiteLLM

    if agent is None:
        agent = config(args, job)["agents"][0]
    kw = agent["kwargs"]
    llm = LiteLLM(model_name=agent["model_name"], api_base=kw["api_base"], model_info=kw["model_info"])
    history = []
    tokens = 0
    for prompt in ["Reply with the single word blue.", "What color did you just mention? Reply in one word."]:
        reply = await llm.call(prompt, message_history=history, **kw["llm_call_kwargs"])
        if not reply.content.strip() or not reply.usage or reply.usage.completion_tokens == 0:
            raise RuntimeError(f"{job['name']} returned no content or token counts")
        tokens += reply.usage.prompt_tokens
        history += [dict(role="user", content=prompt), dict(role="assistant", content=reply.content)]
        print(
            job["name"],
            "input",
            reply.usage.prompt_tokens,
            "output",
            reply.usage.completion_tokens,
            "cached",
            reply.usage.cache_tokens,
            flush=True,
        )
    return tokens


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--prefiller", type=Path)
    parser.add_argument("--mode", choices=["decoder", "ram", "both"], default="both")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", type=Path, default=REFERENCE / ".cache/tasks/terminal-bench-2-1")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-list", type=Path, help="File with one task per line")
    selection.add_argument("--task", action="append", help="Task in tasks.txt, repeatable")
    parser.add_argument("--gpus", default="auto", help="Free GPUs at launch, or comma-separated CUDA devices")
    parser.add_argument(
        "--replicas", type=int, choices=[1, 2], default=1, help="Independent server processes per GPU"
    )
    parser.add_argument("--port", type=int, default=19180)
    parser.add_argument("--ctx", type=int, default=131072)
    parser.add_argument("--max-output", type=int, default=32768)
    parser.add_argument("--ram-ctxcp", type=int, help="Override --ctx-checkpoints for the RAM server only")
    parser.add_argument("--carve-out", action=argparse.BooleanOptionalAction, default=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--dry-run", action="store_true", help="Validate the task split and write configs only"
    )
    action.add_argument("--check", action="store_true", help="Send two synthetic chat turns only, no trials")
    args = parser.parse_args()
    if args.mode != "decoder" and not args.prefiller:
        parser.error("RAM mode requires --prefiller")
    if not 0 < args.max_output < args.ctx:
        parser.error("output limit must be positive and smaller than the context")
    if args.ram_ctxcp is not None and args.ram_ctxcp < 0:
        parser.error("--ram-ctxcp must be nonnegative")
    for field in ("server", "decoder", "prefiller", "tasks", "out"):
        if path := getattr(args, field):
            setattr(args, field, path.resolve(strict=field != "out"))
    os.environ.update(
        OPENAI_API_KEY="local", LITELLM_LOCAL_MODEL_COST_MAP="True", NO_PROXY="localhost,127.0.0.1"
    )
    jobs = await prepare(args)
    if args.dry_run:
        return

    async def worker(gpu):
        local = [j for j in jobs if j["gpu"] == gpu]
        for mode in dict.fromkeys(j["mode"] for j in local):
            async with asyncio.TaskGroup() as replicas:
                for job in local:
                    if job["mode"] == mode:
                        replicas.create_task(run_job(args, job))

    async with asyncio.TaskGroup() as group:
        for gpu in dict.fromkeys(j["gpu"] for j in jobs):
            group.create_task(worker(gpu))


if __name__ == "__main__":
    asyncio.run(main())
