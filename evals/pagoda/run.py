"""Serial Pagoda evaluation with Pi, a streaming llama.cpp gateway, and Chromium."""

import argparse
import asyncio
import base64
import fcntl
import gzip
import hashlib
import json
import re
from pathlib import Path
import sys
import time
import traceback

from aiohttp import web
from arms import BF16, DECODERS, EFFORTS, MODEL, PREFILLERS
from history import CanvasHistory
from server import (
    ARMS,
    BUDGET,
    OUTPUT,
    SEED,
    serve,
    write,
    PROJECTOR,
)

HERE = Path(__file__).resolve().parent
CHAT = "/v1/chat/completions"
PROMPT = HERE / "prompt.txt"
WEIGHTS = {
    DECODERS["iq2_s"]: "e6406238a5cc0043775cd1963b6f9e5b8707400276e38d9fde742304906b1330",
    DECODERS["iq3_xxs"]: "63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262",
    DECODERS["iq3_s"]: "58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f",
    BF16: "31305c3e415f24c963a230216d908c4a2d447ddda2e7e7e450cfd778a5598720",
    DECODERS["decoder"]: "f3369f8d36968ab7dd12f5ff11452680aef9371aa19c9922d22ccd5e58c2d9c8",
    PREFILLERS["odp"]: "729c68843844ec8491bc024c6d8e32412043ad7bb724bab84de1753a0603f192",
    PROJECTOR: "0606ec9a68f3cd605e426c6c918496f983c2ad299efc9c0c60124fd288596b89",
}


def event(log_path, **fields):
    with log_path.open("a") as log:
        print(json.dumps({"timestamp": time.time(), **fields}, ensure_ascii=False), file=log)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Trial:
    def __init__(self, run, arm, effort, draft, client, history):
        self.run, self.arm, self.effort, self.draft = run, arm, effort, draft
        self.client, self.history = client, history
        self.lock = asyncio.Lock()
        self.latest = None
        self.capture_error = None
        self.turns = []
        self.used = self.inspections = self.reviews = 0
        self.exhausted = False
        self.failed = None
        self.capture_time = 0

    def log(self, kind, **fields):
        event(self.run / "events.jsonl", event=kind, **fields)

    def budget(self):
        return (
            f"Full context used through last response: {self.used:,}/{BUDGET:,} tokens. "
            f"{BUDGET - self.used:,} left before new tool results, images and framing."
        )

    async def chat(self, request):
        async with self.lock:
            try:
                return await self.generate(request, await request.json())
            except Exception:
                self.failed = traceback.format_exc()
                self.log("request_error", traceback=self.failed)
                raise

    async def generate(self, request, body):
        start = time.monotonic()
        turn = len(self.turns) + 1
        if self.failed or self.exhausted:
            raise RuntimeError("trial already stopped")
        body.update(
            model=MODEL,
            stream=True,
            stream_options={"include_usage": True},
            reasoning_effort=self.effort,
            chat_template_kwargs={"preserve_thinking": True},
            cache_prompt=True,
            seed=SEED,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.0,
        )
        body.pop("max_completion_tokens", None)
        body.pop("max_tokens", None)
        async with self.client.post(CHAT + "/input_tokens", json=body) as r:
            if r.status != 200:
                raise RuntimeError((await r.text())[:1000])
            tokens = (await r.json())["input_tokens"]
        count_s = time.monotonic() - start
        remaining = BUDGET - tokens
        body["max_tokens"] = min(OUTPUT, max(0, remaining))
        prefix = self.run / "turns" / f"{turn:04d}"
        with gzip.open(str(prefix) + ".request.json.gz", "wt", compresslevel=1) as f:
            json.dump(body, f, ensure_ascii=False)
        images = sum(
            part.get("type") == "image_url"
            for m in body["messages"]
            if isinstance(m.get("content"), list)
            for part in m["content"]
        )
        self.log("request", turn=turn, prompt=tokens, images=images, remaining=remaining)
        if remaining <= 0:
            self.exhausted = True
            return web.json_response({"error": {"message": "full context budget exhausted"}}, status=400)
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        await response.prepare(request)
        sent = time.monotonic()
        first = usage = finish = None
        timings = {}
        next_log = 512
        chunks = 0
        async with self.client.post(CHAT, json=body) as r:
            if r.status != 200:
                raise RuntimeError((await r.text())[:2000])
            with gzip.open(str(prefix) + ".stream.jsonl.gz", "wt", compresslevel=1) as raw:
                async for line in r.content:
                    dt = time.monotonic() - sent
                    if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                        packet = json.loads(line[5:])
                        if "error" in packet:
                            raise RuntimeError(packet["error"])
                        print(json.dumps([round(dt, 6), packet], ensure_ascii=False), file=raw)
                        if packet.get("timings"):
                            timings.update(packet["timings"])
                        if packet.get("usage"):
                            usage = packet["usage"]
                        for choice in packet.get("choices", []):
                            delta = choice.get("delta", {})
                            if any(
                                delta.get(k)
                                for k in ("content", "reasoning_content", "reasoning", "tool_calls")
                            ):
                                chunks += 1
                                if first is None:
                                    first = dt
                                    self.log("first_delta", turn=turn, seconds=dt)
                                if chunks >= next_log:
                                    self.log("stream", turn=turn, deltas=chunks, seconds=dt)
                                    next_log += 512
                            finish = choice.get("finish_reason") or finish
                    await response.write(line)
        model_s = time.monotonic() - sent
        if not usage or not finish or "predicted_n" not in timings:
            raise ValueError(f"incomplete stream: {usage}, {finish}, {timings}")
        completion = usage["completion_tokens"]
        if usage["prompt_tokens"] != tokens or completion > body["max_tokens"]:
            raise ValueError(f"token mismatch: {tokens}, {usage}")
        used = tokens + completion
        record = dict(
            turn=turn,
            effort=self.effort,
            arm=self.arm,
            images=images,
            prompt=tokens,
            new_input=tokens - self.used,
            generated=completion,
            used=used,
            max_tokens=body["max_tokens"],
            finish=finish,
            count_s=count_s,
            request_s=time.monotonic() - start,
            model_s=model_s,
            first_delta_s=first,
            stream_deltas=chunks,
            usage=usage,
            timings=timings,
        )
        self.used = used
        self.turns.append(record)
        event(self.run / "turns.jsonl", **record)
        print(self.run.name, turn, used, finish, round(model_s, 2), flush=True)
        await response.write_eof()
        return response

    async def capture(self, tool, call_id=None):
        start = time.monotonic()
        source = self.run / "pi/work/index.html"
        try:
            if not source.is_file() or source.is_symlink():
                self.latest = None
                self.capture_error = "No screenshot is available. index.html is missing; create the page."
                return
            value = await self.history.capture(source, turn=len(self.turns), tool=tool, call_id=call_id)
            if value:
                self.latest = value
                self.capture_error = None
        except Exception as error:
            self.latest = None
            self.capture_error = "Browser capture failed: " + str(error)
        finally:
            elapsed = time.monotonic() - start
            self.capture_time += elapsed
            self.log(
                "capture",
                turn=len(self.turns),
                tool=tool,
                call_id=call_id,
                seconds=elapsed,
                revision=self.latest and self.latest["revision"],
                error=self.capture_error,
            )

    async def after_tool(self, request):
        data = await request.json()
        async with self.lock:
            await self.capture(data["tool"], data.get("call_id"))
            return web.json_response(dict(budget=self.budget(), capture_error=self.capture_error))

    async def render(self, request):
        data = await request.json()
        async with self.lock:
            await self.capture("render_page")
            if data.get("review"):
                self.reviews += 1
            if not self.latest:
                return web.json_response(
                    {"content": [{"type": "text", "text": self.capture_error}], "details": {}}
                )
            frame = Path(self.latest["screenshots"][-1])
            info = dict(
                revision=self.latest["revision"], diagnostics=self.latest["diagnostics"], viewport=[1280, 720]
            )
            self.inspections += 1
            self.log(
                "screenshot",
                review=data.get("review"),
                turn=len(self.turns),
                path=str(frame),
                sha256=sha(frame),
            )
            return web.json_response(
                {
                    "content": [
                        {"type": "text", "text": json.dumps(info) + "\n" + self.budget()},
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": base64.b64encode(frame.read_bytes()).decode(),
                        },
                    ],
                    "details": {"revision": info["revision"], "screenshot": str(frame)},
                }
            )

    async def agent(self, port):
        work = self.run / "pi" / "work"
        work.mkdir(parents=True)
        for folder in ("home", "tmp"):
            (work.parent / folder).mkdir()
        cwd = HERE / ".cache/agent-workspace"
        if cwd.is_symlink():
            cwd.unlink()
        cwd.symlink_to(work, target_is_directory=True)
        node = HERE / ".venv/lib/python3.12/site-packages/nodejs_wheel/bin/node"
        env = dict(
            PATH=f"{node.parent}:/usr/bin:/bin",
            HOME=str(work.parent / "home"),
            TMPDIR=str(work.parent / "tmp"),
            LANG="C.UTF-8",
            TZ="UTC",
            PI_SKIP_VERSION_CHECK="1",
        )
        try:
            with (self.run / "pi.log").open("w") as log:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    HERE / "isolate.py",
                    str(port),
                    work.parent,
                    node,
                    HERE / "agent.mjs",
                    work.parent,
                    f"http://127.0.0.1:{port}",
                    PROMPT,
                    str(BUDGET),
                    self.effort,
                    env=env,
                    cwd=work,
                    stdout=log,
                    stderr=log,
                )
                rc = await proc.wait()
        finally:
            cwd.unlink()
        if self.failed or (rc and not self.exhausted):
            raise RuntimeError(self.failed or f"Pi exited {rc}, see {self.run}/pi.log")
        if not self.turns:
            raise RuntimeError("no response was recorded")
        if not self.exhausted and self.reviews != 2:
            raise RuntimeError("missing review rounds")

    async def execute(self):
        app = web.Application(client_max_size=128 * 1024**2)
        app.router.add_post(CHAT, self.chat)
        app.router.add_post("/history/capture", self.after_tool)
        app.router.add_post("/history/render", self.render)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            self.log("agent_start")
            start = time.monotonic()
            await self.agent(runner.addresses[0][1])
            elapsed = time.monotonic() - start
            self.log("agent_end", seconds=elapsed)
            await self.capture("final")
            return elapsed
        finally:
            await runner.cleanup()

    def summary(self, elapsed, load, total):
        def summed(key):
            return sum(turn["timings"].get(key, 0) for turn in self.turns)

        source = self.run / "pi/work/index.html"
        draft, accepted = summed("draft_n"), summed("draft_n_accepted")
        return dict(
            arm=self.arm,
            effort=self.effort,
            draft_max=self.draft,
            status="budget_exhausted" if self.exhausted else "finished",
            calls=len(self.turns),
            reviews=self.reviews,
            screenshots=self.inspections,
            revisions=self.history.revision,
            html=sha(source) if source.is_file() and not source.is_symlink() else None,
            render=self.latest,
            capture_error=self.capture_error,
            budget=BUDGET,
            context_used=self.used,
            generated=sum(r["generated"] for r in self.turns),
            prompt_processed=summed("prompt_n"),
            cache_hits=summed("cache_n"),
            prompt_s=summed("prompt_ms") / 1000,
            decode_s=summed("predicted_ms") / 1000,
            draft_tokens=draft,
            accepted=accepted,
            acceptance=accepted / draft if draft else None,
            task_s=elapsed,
            load_s=load,
            wall_s=total,
            browser_s=self.capture_time,
            model_s=sum(r["model_s"] for r in self.turns),
            count_s=sum(r["count_s"] for r in self.turns),
            first_delta_s=[r["first_delta_s"] for r in self.turns],
        )


async def run_one(root, run, arm, effort, draft):
    run.mkdir(parents=True)
    (run / "turns").mkdir()
    start = time.monotonic()
    event(run / "events.jsonl", event="starting", arm=arm, effort=effort, draft=draft)
    async with serve(root, run, arm, effort, draft) as (client, load):
        async with CanvasHistory(run) as history:
            trial = Trial(run, arm, effort, draft, client, history)
            trial.log("ready", load_s=load)
            elapsed = await trial.execute()
    summary = trial.summary(elapsed, load, time.monotonic() - start)
    write(run / "result.json", summary)
    print(run.name, summary["status"], round(elapsed, 2), flush=True)


def model_files(arm):
    return [PROJECTOR, DECODERS[arm]] + ([PREFILLERS[arm]] if arm in PREFILLERS else [])


def weight_hashes(arms, prefiller_sha256):
    models = {name for arm in arms for name in model_files(arm)}
    missing = models.difference(WEIGHTS)
    if not missing and prefiller_sha256 is None:
        return {name: WEIGHTS[name] for name in sorted(models)}
    if len(missing) != 1 or not missing.issubset(PREFILLERS.values()):
        raise ValueError("specify one unpinned prefiller per queue with --prefiller-sha256")
    if not re.fullmatch("[a-f0-9]{64}", prefiller_sha256 or ""):
        raise ValueError("supply the export digest with --prefiller-sha256")
    return {name: WEIGHTS.get(name, prefiller_sha256) for name in sorted(models)}


async def main(args):
    out, root = args.out.resolve(), args.root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    queue = [(a, e) for a in args.arms for e in args.efforts]
    config = dict(
        queue=queue,
        weights=weight_hashes(args.arms, args.prefiller_sha256),
        prompt_sha256=sha(PROMPT),
        draft=args.draft,
        budget=BUDGET,
        seed=SEED,
        source=(root / "source.commit").read_text().strip(),
        files={
            f.name: sha(f)
            for f in [
                root / "multimodal.diff",
                root / "build/bin/llama-server",
                root / "build/bin/libllama.so",
                root / "build/bin/libllama-server-impl.so",
                root / "build/bin/libmtmd.so",
                root / "weights/chat_template.jinja",
                *[
                    HERE / f
                    for f in (
                        "arms.py",
                        "server.py",
                        "history.py",
                        "isolate.py",
                        "run.py",
                        "agent.mjs",
                        "uv.lock",
                        "package-lock.json",
                    )
                ],
            ]
        },
    )
    manifest = out / "queue.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("configuration or code changed, choose a fresh output directory")
    write(manifest, config)
    verified = {}
    for arm, effort in queue:
        run = out / f"{arm}-{effort}"
        if (run / "result.json").exists():
            continue
        if run.exists():
            run.rename(run.with_name(run.name + f".partial-{time.time_ns()}"))
        for name in model_files(arm):
            if name not in verified:
                digest = sha(root / "weights" / name)
                if digest != config["weights"][name]:
                    raise RuntimeError(f"weight digest mismatch: {name}")
                verified[name] = digest
                event(out / "verified.jsonl", name=name, sha256=digest)
        print("starting", run, flush=True)
        try:
            await run_one(root, run, arm, effort, args.draft)
        except Exception:
            (run / "failure.txt").write_text(traceback.format_exc())
            raise
    print("Queue complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parents[1])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=tuple(DECODERS), default=ARMS)
    p.add_argument("--prefiller-sha256", help="SHA-256 of one newly trained prefiller GGUF")
    p.add_argument("--efforts", nargs="+", choices=EFFORTS, default=EFFORTS)
    p.add_argument("--draft", type=int, default=2)
    (HERE / ".cache").mkdir(exist_ok=True)
    with (HERE / ".cache/serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(main(p.parse_args()))
