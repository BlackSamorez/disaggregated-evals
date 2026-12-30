"""Regression tests for matching each refresh export to its MTP decoder."""

import json
from pathlib import Path
import tempfile
import unittest

from arms import COMPARISONS, DECODERS, GROUPS, LABELS, PREFILLERS, STEPS
from export import check_queues
from report import pair_rows
from run import WEIGHTS, weight_hashes
from server import command


class TestArms(unittest.TestCase):
    def test_only_prefiller_flags_differ(self):
        for control, paired in COMPARISONS:
            with self.subTest(paired=paired):
                base = command(Path("."), control, "low", 2, 8000)
                cmd = command(Path("."), paired, "low", 2, 8000)
                tag = LABELS[control]
                self.assertIn(f"weights/Qwen3.8-27B-GSQ-RCO-{tag}-mtp.gguf", base)
                i = cmd.index("--prefiller")
                self.assertEqual(
                    cmd[i : i + 3],
                    [
                        "--prefiller",
                        f"weights/Qwen3.8-27B-ODP-{tag}.gguf",
                        "--prefiller-carve-out",
                    ],
                )
                self.assertEqual(cmd[:i] + cmd[i + 3 :], base)

    def test_intermediate_stages(self):
        for control, group in GROUPS.items():
            self.assertEqual([STEPS[a] for a in group[1:]], [0, 50, 100, 150, 200])
            for paired in group[1:-1]:
                cmd = command(Path("."), paired, "xhigh", 2, 8000)
                tag = LABELS[control]
                self.assertEqual(DECODERS[paired], DECODERS[control])
                self.assertEqual(
                    cmd[cmd.index("--prefiller") + 1],
                    f"weights/Qwen3.8-27B-ODP-{tag}-step{STEPS[paired]}.gguf",
                )
                self.assertIn("--prefiller-carve-out", cmd)
        self.assertEqual(len(set(PREFILLERS.values())), 20)

    def test_weight_hashes(self):
        self.assertIn(PREFILLERS["odp"], weight_hashes(["odp"], None))
        digest = "f" * 64
        for control, paired in COMPARISONS[1:]:
            hashes = weight_hashes([control, paired], digest)
            self.assertEqual(hashes[DECODERS[paired]], WEIGHTS[DECODERS[control]])
            self.assertEqual(hashes[PREFILLERS[paired]], digest)
        for arms, invalid in (
            (["odp"], digest),
            (["odp_iq2_s"], None),
            (["odp_iq3_s"], "bad"),
            (["odp_iq3_s", "odp_iq2_s"], digest),
        ):
            with self.assertRaises(ValueError):
                weight_hashes(arms, invalid)

    def test_pairing(self):
        def row(name, duration):
            return dict(
                trial=name,
                task_s=duration,
                prefill_s=2,
                decode_s=1,
                tool_s=None,
                generated=12,
                processed=15,
            )

        rows = [
            row("decoder-low", 100),
            row("iq3_s-medium", 10),
            row("odp_iq3_s-low", 6),
        ]
        self.assertEqual(pair_rows(rows), [])
        (pair,) = pair_rows([*rows, row("iq3_s-low", 4)])
        self.assertEqual(
            (pair["decoder"], pair["task_ratio"], pair["task_delta_s"]),
            ("IQ3_S", 1.5, 2),
        )

        stages = pair_rows(
            [
                *rows,
                row("iq3_s-low", 4),
                row("odp_iq3_s_step0-low", 9),
                row("odp_iq3_s_step100-low", 5),
            ]
        )
        self.assertEqual(
            [(p["step"], p["task_delta_s"]) for p in stages],
            [(0, 5), (100, 1), (200, 2)],
        )

    def test_queue_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.mkdir()
            b.mkdir()
            base = dict(
                queue=[["iq2_s", "low"]],
                weights={"model": "abc"},
                files={"llama-server": "a"},
                source="abc",
                seed=1,
                draft=2,
                prompt_sha256="b",
                budget=132000,
            )
            (a / "queue.json").write_text(json.dumps(base))
            paired = dict(base, queue=[["odp_iq2_s", "low"]])
            (b / "queue.json").write_text(json.dumps(paired))
            check_queues([a, b])
            for mismatch in (
                base,
                dict(paired, seed=2),
                dict(paired, weights={"model": "def"}),
                dict(paired, files={"llama-server": "b"}),
            ):
                (b / "queue.json").write_text(json.dumps(mismatch))
                with self.assertRaises(ValueError):
                    check_queues([a, b])
