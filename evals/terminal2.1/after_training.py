"""One-shot local comparison after the GSQ training runner releases its lock."""

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import report
import run

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
out = Path.home() / "odp-tb21-gsq-iq2-xs-refresh"
stage = root / "3"
tasks_sha = "baafa5246810f9b596dd04030fb1518dc532d2bcc7bd8cb99fe7260a619c4472"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wait_for_export():
    lock = root / "runner.lock"
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0 or libc.inotify_add_watch(fd, os.fsencode(lock), 8) < 0:
        raise OSError(ctypes.get_errno(), str(lock))
    try:
        print("Waiting for successful stage 4 export and release of runner.lock", flush=True)
        while True:
            # The runner holds its exclusive lock throughout all four stages.
            with lock.open() as stream:
                fcntl.flock(stream, fcntl.LOCK_SH)
                path = stage / "state.json"
                if path.exists():
                    state = read(path)
                    if state["phase"] == "complete" and not state.get("last_error"):
                        return state
            # A failed runner may be resumed. Wake on close of the next writer.
            os.read(fd, 65536)
    finally:
        os.close(fd)


def verify(state):
    exp = read(root / "experiment.json")
    if (exp["gguf_tag"], exp["policy"], exp["ggml"], exp["turns"], exp["training_steps"]) != (
        "IQ2_XS",
        "refresh",
        True,
        4,
        50,
    ):
        raise ValueError("Unexpected training settings")
    if not state["contract"]["final_turn"] or state["phase"] != "complete" or state.get("last_error"):
        raise ValueError("Final stage incomplete")
    record = exp["models"]["decode_gguf"]
    decoder = Path(record["path"])
    directory = stage / "checkpoints" / "prefill-gguf"
    path = directory / "export_manifest.json"
    receipts = state["artifacts"]["gguf"]
    if sha(path) != receipts[str(path)]:
        raise ValueError("Export manifest changed")
    m = read(path)
    expected = dict(
        format="llama.cpp",
        tag="IQ2_XS",
        activation="ggml-nvfp4",
        byte_verification="passed",
        shared_decoder_norms=False,
        decoder=str(decoder),
        source=str(directory.parent / "prefill-nvfp4"),
    )
    if any(m.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected GGUF export")
    (item,) = m["files"]
    prefiller = directory / "Qwen3.8-27B-ODP-IQ2_XS.gguf"
    if item["name"] != prefiller.name or item["bytes"] != prefiller.stat().st_size:
        raise ValueError("Unexpected GGUF file")
    if sha(prefiller) != item["sha256"] or item["sha256"] != receipts[str(prefiller)]:
        raise ValueError("Trained GGUF checksum mismatch")
    if sha(decoder) != record["sha256"]:
        raise ValueError("IQ2_XS decoder checksum mismatch")
    if sha(here / "tasks-refresh.txt") != tasks_sha:
        raise ValueError("Task list changed")
    return decoder, prefiller, record["sha256"], item["sha256"]


def command(decoder, prefiller, gpus, destination):
    return [
        run.REFERENCE / ".venv/bin/python",
        here / "run.py",
        "--server",
        Path(os.environ["LLAMA_SERVER"]).resolve(),
        "--task-list",
        here / "tasks-refresh.txt",
        "--decoder",
        decoder,
        "--prefiller",
        prefiller,
        "--mode",
        "both",
        "--ram-ctxcp",
        "0",
        "--gpus",
        ",".join(gpus),
        "--port",
        "19600",
        "--out",
        destination,
    ]


def main():
    if out.exists():
        raise FileExistsError(out)
    state = wait_for_export()
    decoder, prefiller, dec_sha, pre_sha = verify(state)
    subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True)
    gpus = run.free_gpus()
    if not gpus:
        raise RuntimeError("No free GPUs after training")
    info = dict(
        campaign=str(root),
        decoder_sha256=dec_sha,
        prefiller_sha256=pre_sha,
        task_list_sha256=tasks_sha,
        gpus=gpus,
        server_sha256=sha(Path(os.environ["LLAMA_SERVER"])),
    )
    print(
        f"Starting Terminal-Bench 2.1 on {len(gpus)} GPUs with llama.cpp. GSQ IQ2_XS alone and with the final NVFP4 RAM prefiller, 78 tasks each. Results in {out}"
    )
    proc = subprocess.run(command(decoder, prefiller, gpus, out), cwd=here)
    if (out / "plan.json").exists():
        (out / "inputs.json").write_text(json.dumps(info, indent=2) + "\n")
        text = subprocess.check_output([sys.executable, here / "report.py", out], text=True)
        (out / "report.txt").write_text(text)
        print(text)
    proc.check_returncode()
    rows = report.load(out)
    names = set((here / "tasks-refresh.txt").read_text().splitlines())
    if any(
        set(rows[m]) != names or any("reward" not in r for r in rows[m].values()) for m in ("decoder", "ram")
    ):
        raise RuntimeError("Incomplete trial records")
    brief = [
        s
        for s in text.splitlines()
        if s.startswith(("decoder  ", "ram  ", "Scored pairs", "  decoder  ", "  ram  ", "Median paired"))
    ]
    print(
        "Terminal-Bench 2.1 GSQ IQ2_XS comparison finished.\n"
        + "\n".join(brief)
        + f"\nReport in {out}/report.txt"
    )


if __name__ == "__main__":
    with (root / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
