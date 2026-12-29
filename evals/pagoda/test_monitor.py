"""Progress uses confirmed prompt counts and never accumulates overlapping history."""

import gzip
import json
from pathlib import Path
import tempfile
import unittest

from monitor import markdown, progress, update
from report import omitted_turns


class TestMonitor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "odp-low"
        self.run.mkdir()
        config = {"queue": [["odp", "low"], ["decoder", "low"]], "budget": 132000}
        (self.root / "queue.json").write_text(json.dumps(config))
        (self.run / "turns.jsonl").write_text(
            '{"turn":1,"used":3200,"generated":500,"timings":{"cache_n":0,"prompt_ms":60000,"predicted_ms":30000}}\n{"turn":2'
        )
        (self.run / "events.jsonl").write_text(
            '{"event":"agent_start","timestamp":100}\n'
            '{"event":"request","turn":2,"prompt":4200,"remaining":127800}\n'
            '{"event":"stream","turn":2,"deltas":512}\n'
        )

    def test_in_flight(self):
        info = progress(self.root)
        pending, current = info["trials"]
        self.assertEqual(info["completed"], 0)
        self.assertEqual(current["context"], 4200)
        self.assertEqual(current["remaining"], 127800)
        self.assertEqual(current["turn"], 2)
        self.assertEqual(current["generated"], 500)
        self.assertEqual(pending["status"], "pending")

    def test_cached_followup(self):
        with (self.run / "turns.jsonl").open("a") as f:
            f.write(
                ',"used":4300,"generated":100,"timings":{"cache_n":2696,"prompt_ms":500,"predicted_ms":3000}}\n'
            )
        row = progress(self.root)["trials"][1]
        self.assertEqual((row["hits"], row["followups"], row["cached"]), (1, 1, 2696))
        self.assertEqual((row["context"], row["generated"]), (4300, 600))

    def test_peak_includes_dropped_tokens(self):
        with (self.run / "turns.jsonl").open("a") as f:
            f.write(
                ',"used":1000,"generated":800,"timings":{"cache_n":10,"prompt_ms":20,"predicted_ms":200}}\n'
            )
        row = progress(self.root)["trials"][1]
        self.assertEqual(
            (row["context"], row["peak_context"], row["generated"]), (1000, 3200, 1300)
        )

    def test_budget_result(self):
        result = dict(status="budget_exhausted", calls=1, task_s=72, context_used=3200)
        (self.run / "result.json").write_text(json.dumps(result))
        info = progress(self.root, ["odp", "decoder", "iq2_s", "iq3_xxs", "iq3_s"])
        self.assertEqual((info["completed"], info["total"]), (1, 5))
        self.assertEqual(info["trials"][1]["context"], 3200)
        self.assertIn("| 1.00 | 0.50 | - | 1.20 |", markdown(info))

    def test_preserve_readme(self):
        path = self.root / "README.md"
        path.write_text("# Title\n")
        update(path, "old")
        with path.open("a") as f:
            f.write("Postscript\n")
        update(path, "new")
        text = path.read_text()
        update(path, "new")
        self.assertEqual(path.read_text(), text)
        self.assertTrue(text.startswith("# Title\n"))
        self.assertTrue(text.endswith("Postscript\n"))
        self.assertNotIn("old", text)

    def test_concurrent_tools(self):
        (self.run / "pi").mkdir()
        with (self.run / "pi/agent.jsonl").open("w") as f:
            for t, name, op in [
                (1, "a", "start"),
                (2, "b", "start"),
                (4, "a", "end"),
                (5, "b", "end"),
            ]:
                event = dict(type="tool_execution_" + op, toolCallId=name)
                print(json.dumps(dict(time=t, event=event)), file=f)
        row = progress(self.root)["trials"][1]
        self.assertEqual(row["tool_s"], 4)

    def test_collage_and_order(self):
        data = progress(
            self.root, ["odp_iq3_s", "iq3_s", "odp", "decoder", "iq2_s", "odp_iq2_s"]
        )
        self.assertEqual(
            [r["trial"] for r in data["trials"]],
            [
                "decoder-low",
                "odp-low",
                "iq2_s-low",
                "odp_iq2_s-low",
                "iq3_s-low",
                "odp_iq3_s-low",
            ],
        )
        data["trials"][1]["status"] = "finished"
        self.assertNotIn("Final browser captures", markdown(data, self.root))
        (self.root / "comparison-IQ2_XS.png").touch()
        (self.root / "comparison-IQ3_S.png").touch()
        text = markdown(data, self.root).split("### Final browser captures")[1]
        self.assertEqual(text.count("comparison-IQ2_XS.png"), 1)
        self.assertNotIn("comparison-IQ3_S.png", text)

    def test_reasoning_only_replies(self):
        (self.run / "pi").mkdir()
        (self.run / "turns").mkdir()
        with (self.run / "pi/agent.jsonl").open("w") as f:
            for body in ("first", "second"):
                msg = dict(
                    role="assistant", content=[dict(type="thinking", thinking=body)]
                )
                print(
                    json.dumps(dict(event=dict(type="message_end", message=msg))),
                    file=f,
                )
        for i, body in [(2, "first"), (3, "first")]:
            with gzip.open(self.run / "turns" / f"{i:04d}.request.json.gz", "wt") as f:
                json.dump(
                    dict(messages=[dict(role="assistant", reasoning_content=body)]), f
                )
        self.assertEqual(omitted_turns(self.run, [1, 2, 3]), {2})

    def test_failure(self):
        (self.run / "failure.txt").write_text("private error")
        info = progress(self.root)
        self.assertEqual(info["trials"][1]["status"], "failed")
        self.assertNotIn("private", markdown(info))
