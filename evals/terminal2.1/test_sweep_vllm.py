"""Check placement, scoring coverage and backpressure without starting the models."""

import asyncio
import hashlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import harbor_job
import probe_vllm
import run_vllm
import sweep_progress
import sweep_vllm


class SweepTests(unittest.TestCase):
    def test_placement(self):
        gpus = list("01234567")
        jobs = list(sweep_vllm.layout(gpus))
        self.assertEqual(len(jobs), 4)
        ports = set()
        for phase in (0, 1):
            used = []
            ports.clear()
            for _, phases in jobs:
                for mode, shard, devices, port in phases[phase]:
                    self.assertEqual(len(devices), 2 if mode == "nixl" else 1)
                    self.assertEqual(shard is None, mode == "nixl")
                    used.extend(devices)
                    sockets = {port, port + 1, port + 2, port + 3, port + 101, port + 102}
                    self.assertFalse(ports & sockets)
                    ports.update(sockets)
            self.assertCountEqual(used, gpus)
        for invalid in [gpus[1:], gpus[:-1] + ["4"]]:
            with self.assertRaises(ValueError):
                list(sweep_vllm.layout(invalid))

    def test_coverage(self):
        subset = Path(__file__).with_name("tasks-refresh.txt").read_bytes()
        digest = hashlib.sha256(subset).hexdigest()
        names = sorted(subset.decode().splitlines())
        for _, phases in sweep_vllm.layout(list("01234567")):
            tasks = dict(decoder=[], nixl=[])
            for phase in phases:
                for mode, shard, _, _ in phase:
                    tasks[mode].extend(run_vllm.split(names, digest, shard))
            self.assertEqual(len(names), 78)
            self.assertCountEqual(tasks["decoder"], names)
            self.assertCountEqual(tasks["nixl"], names)
        with self.assertRaises(ValueError):
            run_vllm.split(names[1:], digest, 0)

    def test_partial_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, mode, reward in (("decoder1", "decoder", 0), ("nixl", "nixl", 1)):
                d = root / "IQ3_S" / name / "eval"
                result = d / "jobs" / mode / "trial"
                result.mkdir(parents=True)
                job = dict(name=mode, mode=mode, tasks=["mock"])
                (d / "plan.json").write_text(json.dumps(dict(jobs=[job], parallel=6)))
                trial = dict(
                    task_name="mock",
                    task_checksum="equal",
                    finished_at="2026-01-01",
                    verifier_result=dict(rewards=dict(reward=reward)),
                )
                (result / "result.json").write_text(json.dumps(trial))
            text = sweep_progress.table(root)
            self.assertIn("2/624 trials finished", text)
            self.assertIn("| IQ3_S + NVFP4 | 1/78 | 1 | 1 | 0 | 1 | 0 |", text)
            self.assertNotIn("mock", text)

    def test_batch_selection(self):
        for rates, expected in [([91, 94, 100], 4), ([60, 92, 100], 6), ([60, 74, 100], 8)]:
            probe = [dict(clients=c, output_per_s=r) for c, r in zip((4, 6, 8), rates)]
            self.assertEqual(probe_vllm.select(dict(nixl=probe, decoder=probe)), expected)

    def test_disk_gate(self):
        job = MagicMock()

        async def run():
            await job.on_environment_started.call_args.args[0](None)

        job.run = run
        cfg = MagicMock()
        free = [SimpleNamespace(free=v * 2**30) for v in (6, 8)]
        with (
            patch.object(harbor_job.JobConfig, "model_validate_json"),
            patch.object(harbor_job.Job, "create", AsyncMock(return_value=job)),
            patch.object(harbor_job.shutil, "disk_usage", side_effect=free),
            patch.object(asyncio, "sleep", AsyncMock()) as sleep,
        ):
            asyncio.run(harbor_job.main(cfg, 8))
            sleep.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
