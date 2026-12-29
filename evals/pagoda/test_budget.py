"""Full-context cap regression tests with a local streaming backend."""

import json
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from run import BUDGET, CHAT, OUTPUT, Trial


class TestBudget(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = Path(tmp.name)
        (run / "turns").mkdir()
        self.generated = []
        app = web.Application()
        app.router.add_post(CHAT + "/input_tokens", self.count)
        app.router.add_post(CHAT, self.generate)
        self.model = TestClient(TestServer(app))
        await self.model.start_server()
        self.addAsyncCleanup(self.model.close)
        self.trial = Trial(run, "odp", "low", 2, self.model, None)
        app = web.Application()
        app.router.add_post(CHAT, self.trial.chat)
        self.gateway = TestClient(TestServer(app))
        await self.gateway.start_server()
        self.addAsyncCleanup(self.gateway.close)

    async def count(self, request):
        body = await request.json()
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertTrue(body["chat_template_kwargs"]["preserve_thinking"])
        self.assertNotIn("max_tokens", body)
        return web.json_response({"input_tokens": self.n})

    async def generate(self, request):
        self.generated.append((await request.json())["max_tokens"])
        packet = dict(
            choices=[dict(delta={"reasoning_content": "test"}, finish_reason="length")],
            usage=dict(prompt_tokens=self.n, completion_tokens=1, total_tokens=self.n + 1),
            timings=dict(prompt_n=self.n, cache_n=0, predicted_n=1),
        )
        return web.Response(
            text="data: " + json.dumps(packet) + "\n\ndata: [DONE]\n\n",
            content_type="text/event-stream",
        )

    async def send(self, n):
        self.n = n
        async with self.gateway.post(
            CHAT, json=dict(messages=[{"role": "user", "content": "test"}], max_tokens=10**6)
        ) as r:
            await r.read()
            return r.status

    async def test_full_history_counts_once(self):
        for n in (12, 100000, BUDGET - 1):
            self.assertEqual(await self.send(n), 200)
        self.assertEqual(self.generated, [OUTPUT, 32000, 1])
        self.assertEqual(self.trial.used, BUDGET)
        self.assertEqual(await self.send(BUDGET + 10), 400)
        self.assertTrue(self.trial.exhausted)
        self.assertEqual(len(self.generated), 3)

    async def test_no_room(self):
        self.assertEqual(await self.send(BUDGET), 400)
        self.assertEqual(self.generated, [])


if __name__ == "__main__":
    unittest.main()
