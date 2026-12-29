"""One localhost llama-server per Pagoda trial."""

import asyncio
import json
import os
import re
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp

MODEL = "Qwen3.8-27B"
DECODER = MODEL + "-GSQ-RCO-IQ2_XS-mtp.gguf"
PREFILLER = MODEL + "-ODP-IQ2_XS.gguf"
BF16 = MODEL + "-BF16-mtp.gguf"
PROJECTOR = "mmproj-" + MODEL + "-BF16.gguf"
BUDGET = 132000
CONTEXT = 132096  # round up to the KV allocation boundary
OUTPUT = 32768
SEED = 20261024
EFFORTS = ("low", "medium", "xhigh")
DECODERS = {
    "odp": DECODER,
    "decoder": DECODER,
    "iq2_s": MODEL + "-GSQ-RCO-IQ2_S-mtp.gguf",
    "iq3_xxs": MODEL + "-GSQ-RCO-IQ3_XXS-mtp.gguf",
    "iq3_s": MODEL + "-GSQ-RCO-IQ3_S-mtp.gguf",
    "bf16": BF16,
}
ARMS = ("odp", "decoder", "iq2_s", "iq3_xxs", "iq3_s")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def command(root, arm, effort, draft, port):
    weights = root / "weights"
    model = weights / DECODERS[arm]
    cmd = [
        root / "build/bin/llama-server",
        "-m",
        model,
        "-a",
        MODEL,
        "--mmproj",
        weights / PROJECTOR,
        "--chat-template-file",
        weights / "chat_template.jinja",
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--no-webui",
        "-np",
        1,
        "-fa",
        "on",
        "--fit",
        "on",
        "-sm",
        "none",
        "-c",
        CONTEXT,
        "-b",
        8192,
        "-ub",
        8192,
        "--no-context-shift",
        "--cache-prompt",
        "-ctxcp",
        1,
        "-cram",
        0,
        "--jinja",
        "--reasoning",
        "on",
        "--reasoning-format",
        "deepseek",
        "--reasoning-effort",
        effort,
        "--temp",
        1,
        "--top-p",
        0.95,
        "--top-k",
        20,
        "--min-p",
        0,
        "--repeat-penalty",
        1,
        "--seed",
        SEED,
        "--predict",
        OUTPUT,
        "-lv",
        4,
    ]
    if arm != "bf16":
        cmd += ["-ngl", "all"]
    if arm == "odp":
        cmd += ["--prefiller", weights / PREFILLER, "--prefiller-carve-out"]
    if draft:
        cmd += [
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            draft,
            "--spec-draft-sampling",
            "probabilistic",
            "--spec-draft-p-min",
            0,
        ]
    return list(map(str, cmd))


@asynccontextmanager
async def serve(root, run, arm, effort, draft):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = command(root, arm, effort, draft, port)
    write(run / "command.json", cmd)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    env["LD_LIBRARY_PATH"] = str(root / "build/bin") + ":" + env.get("LD_LIBRARY_PATH", "")
    start = time.monotonic()
    with (run / "server.log").open("w") as log:
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=log, stderr=log, env=env)
        try:
            async with aiohttp.ClientSession(
                f"http://127.0.0.1:{port}", timeout=aiohttp.ClientTimeout(total=None)
            ) as client:
                while proc.returncode is None:
                    try:
                        async with client.get("/health") as response:
                            if response.status == 200:
                                break
                    except aiohttp.ClientConnectionError:
                        pass
                    await asyncio.sleep(0.2)
                else:
                    raise RuntimeError(f"server exited {proc.returncode}: see {run}/server.log")
                async with client.get("/props", raise_for_status=True) as resp:
                    props = await resp.json()
                write(run / "props.json", props)
                if (
                    props["total_slots"] != 1
                    or props["default_generation_settings"]["n_ctx"] < BUDGET
                    or Path(props["model_path"]).resolve() != Path(cmd[2]).resolve()
                ):
                    raise RuntimeError("model, context or slot mismatch")
                load_s = time.monotonic() - start
                if arm != "bf16":
                    placement = re.search(
                        r"offloaded (\d+)/(\d+) layers to GPU", (run / "server.log").read_text()
                    )
                    if not placement or placement[1] != placement[2]:
                        raise RuntimeError(f"expected all decoder layers on GPU: see {run}/server.log")
                yield client, load_s
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()
