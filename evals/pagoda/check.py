"""Verify the Pi runtime, trial isolation, tool dispatch, and a real screenshot without a model."""

import asyncio
import json
from pathlib import Path
import tempfile
from aiohttp import web
from history import CanvasHistory
from run import HERE, Trial


class Check(Trial):
    async def generate(self, request, body):
        i = len(self.turns)
        print(i, body.keys(), str(body["messages"][-1])[:130], flush=True)
        actions = [
            (
                "bash",
                {"command": "node --version && pwd; ! cat ../../marker >/dev/null 2>&1 && echo isolated"},
            ),
            ("write", {"path": "index.html", "content": "<html><title>demo</title><canvas></canvas></html>"}),
            ("render_page", {}),
        ]
        if i == 1 and "isolated" not in json.dumps(body["messages"][-1]):
            raise RuntimeError("shell isolation check failed")
        if i in (3, 4, 5) and "image_url" not in json.dumps(body["messages"][-3:]):
            raise RuntimeError("image missing")
        self.turns.append(i)
        delta = {"role": "assistant", "content": "Done."}
        if i < len(actions):
            name, args = actions[i]
            delta = {
                "role": "assistant",
                "tool_calls": [
                    dict(
                        index=0,
                        id=f"call_{i}",
                        type="function",
                        function=dict(name=name, arguments=json.dumps(args)),
                    )
                ],
            }
        frames = [
            dict(
                id="check",
                object="chat.completion.chunk",
                model="Qwen3.8-27B",
                choices=[dict(index=0, delta=d, finish_reason=f)],
            )
            for d, f in [(delta, None), ({}, "tool_calls" if i < len(actions) else "stop")]
        ]
        return web.Response(
            content_type="text/event-stream",
            text="".join("data: " + json.dumps(f) + "\n\n" for f in frames) + "data: [DONE]\n\n",
        )


async def test():
    with tempfile.TemporaryDirectory(dir=HERE / ".cache") as tmp:
        run = Path(tmp)
        (run / "marker").write_text("outside")
        async with CanvasHistory(run) as history:
            trial = Check(run, "odp", "xhigh", 2, None, history)
            try:
                await trial.execute()
                assert trial.inspections == 3 and len(trial.turns) == 6
                print("Pi, tools and screenshots passed")
            finally:
                print((run / "pi.log").read_text()[-1700:])


if __name__ == "__main__":
    asyncio.run(test())
