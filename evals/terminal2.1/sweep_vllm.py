"""Schedule the four matched Terminal-Bench comparisons on eight local B200s."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time

import report
import run

TAGS = ("IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S")


def layout(gpus):
    if len(gpus) != 8 or len(set(gpus)) != 8 or not all(i.isdecimal() for i in gpus):
        raise ValueError("GPUS must contain eight distinct device indices")
    for i, tag in enumerate(TAGS):
        pair = gpus[2 * i : 2 * i + 2]
        port = 20700 + i * 20
        controls = [("decoder", j, [device], port + 10 * j) for j, device in enumerate(pair)]
        nixl = [("nixl", None, pair, port)]
        yield tag, (controls, nixl) if i % 2 == 0 else (nixl, controls)


def invoke(args, tag, mode, shard, devices, port, *, probe=False):
    model = args.models[tag]
    name = "probe" if probe else mode + ("" if shard is None else str(shard))
    parent = args.out / tag
    parent.mkdir(exist_ok=True)
    target = parent / name
    done = parent / f"{name}.done"
    if done.exists():
        if json.loads(done.read_text()) != model:
            raise ValueError(f"{target} was run with other weights")
        return
    if target.exists():
        raise ValueError(f"Unfinished run at {target}. Inspect the logs before resuming.")
    env = os.environ | dict(
        GPUS=",".join(devices),
        GATEWAY_PORT=str(port),
        MODE=mode,
        PARALLEL=str(args.parallel),
        PROBE=str(int(probe)),
        SHARD="" if shard is None else str(shard),
        RESERVE_GIB=str(args.reserve_gib),
    )
    command = ["bash", run.HERE / "vllm_pair.sh", model["decoder"], model["stage"], target, args.q8]
    print(tag, name, "GPUs", env["GPUS"], "port", port, flush=True)
    with (parent / f"{name}.log").open("a") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if json.loads((target / "weights.json").read_text())["tag"] != tag:
        raise ValueError(f"Unexpected checkpoint tag at {target}")
    if not probe:
        data = report.load(target / "eval")[mode]
        expected = 78 if shard is None else 39
        if len(data) != expected or not all(row.get("checksum") for row in data.values()):
            raise ValueError(f"Incomplete Harbor records at {target}")
    done.write_text(json.dumps(model, indent=2) + "\n")


def compare(args, tag, phases):
    for phase in phases:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(invoke, args, tag, *job) for job in phase]
            for job in jobs:
                job.result()
        # The vLLM subprocesses may still be releasing their CUDA contexts.
        time.sleep(10)
    root = args.out / tag
    paths = [root / name / "eval" for name in ("decoder0", "decoder1", "nixl")]
    weights = [json.loads((p.parent / "weights.json").read_text()) for p in paths]
    if not all(w == weights[0] for w in weights):
        raise ValueError(f"Inconsistent weights for {tag}")
    rows = report.merge(paths)
    names = set((run.HERE / "tasks-refresh.txt").read_text().splitlines())
    if set(rows["decoder"]) != names or set(rows["nixl"]) != names:
        raise ValueError(f"Incomplete task coverage for {tag}")
    if any(rows["decoder"][t]["checksum"] != rows["nixl"][t]["checksum"] for t in names):
        raise ValueError(f"Task checksum mismatch for {tag}")
    with (root / "comparison.txt").open("w") as log:
        subprocess.run([os.environ["HARBOR_PYTHON"], run.HERE / "report.py", *paths], stdout=log, check=True)
    print(tag, "both arms complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--q8", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reserve-gib", type=int, default=8)
    parser.add_argument("--max-parallel", type=int, default=6, choices=(4, 6, 8))
    args = parser.parse_args()
    args.models = json.loads(args.models.read_text())
    if set(args.models) != set(TAGS):
        parser.error("Provide one decoder and stage directory for each of the four tags")
    for tag in TAGS:
        model = args.models[tag]
        manifest = Path(model["stage"]) / "checkpoints/prefill-gguf/export_manifest.json"
        if json.loads(manifest.read_text())["tag"] != tag:
            parser.error(f"Unexpected tag for {tag}")
    gpus = os.environ["GPUS"].split(",")
    runs = list(layout(gpus))
    args.out.mkdir(parents=True, exist_ok=True)
    args.parallel = args.max_parallel
    invoke(args, TAGS[0], "both", None, gpus[:3], 20880, probe=True)
    probe = json.loads((args.out / TAGS[0] / "probe/eval/probe.json").read_text())
    args.parallel = min(args.max_parallel, probe["parallel"])
    print("Selected clients per decoder", args.parallel, flush=True)
    time.sleep(10)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(compare, args, tag, phases) for tag, phases in runs]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
