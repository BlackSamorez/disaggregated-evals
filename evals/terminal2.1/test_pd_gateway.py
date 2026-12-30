"""Exercise the local 1P1D and control routes without binding a socket."""

import json
import unittest
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiohttp import ServerDisconnectedError, web

from pd_gateway import complete


def completion(prompt, output):
    return {
        "choices": [{"message": {"content": "reply"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output},
    }


def transfer():
    return {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_block_ids": [[1], [3], [7], [9, 10]],
        "remote_engine_id": "engine",
        "remote_request_id": "request",
        "remote_host": "127.0.0.1",
        "remote_port": 19851,
        "remote_num_tokens": 122,
        "tp_size": 1,
        "pp_size": 1,
        "dcp_size": 1,
        "transfer_mode": "pull",
    }


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(control=19753, producer=19751, consumer=19752, log=Path(tmp.name) / "log")
        self.sent = []
        self.body = {
            "model": "Qwen3.8-27B",
            "messages": [{"role": "user", "content": "private text"}],
            "cache_prompt": True,
            "reasoning_effort": "low",
        }

    async def call(self, mode, *responses):
        pending = iter(responses)

        @asynccontextmanager
        async def post(url, *, json, headers):
            self.sent.append((url, deepcopy(json), headers["X-Request-Id"]))
            item = next(pending)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, int):
                yield SimpleNamespace(status=item, text=AsyncMock(return_value="upstream error"))
            else:
                yield SimpleNamespace(status=200, json=AsyncMock(return_value=item))

        request = SimpleNamespace(
            app={"args": self.args, "client": SimpleNamespace(post=post)},
            match_info={"mode": mode},
            json=AsyncMock(return_value=deepcopy(self.body)),
        )
        return json.loads((await complete(request)).body)

    def latest(self):
        text = self.args.log.read_text()
        self.assertNotIn("private text", text)
        return json.loads(text.splitlines()[-1])

    async def test_control_context_and_output_caps(self):
        for count, limit, expected in [(123, 65536, 32768), (131069, 10, 3), (123, 7, 7)]:
            self.body["max_completion_tokens"] = limit
            self.sent.clear()
            await self.call("decoder", {"count": count}, completion(count, 2))
            self.assertEqual(len(self.sent), 2)
            self.assertTrue(all(url.startswith("http://127.0.0.1:19753/") for url, _, _ in self.sent))
            body = self.sent[1][1]
            self.assertEqual(body["max_tokens"], expected)
            self.assertNotIn("max_completion_tokens", body)
            self.assertNotIn("kv_transfer_params", body)
            self.assertNotIn("cache_prompt", body)
            self.assertTrue(self.latest()["ok"])

    async def test_hybrid_handoff(self):
        self.body.update(stop=["END"], max_tokens=9)
        producer = dict(completion(123, 1), kv_transfer_params=transfer())
        decoder = dict(completion(123, 5), kv_transfer_params={"private": True})
        result = await self.call("nixl", {"count": 123}, producer, decoder)
        self.assertEqual(result, completion(123, 5))
        self.assertEqual(
            [url.split(":")[-1] for url, _, _ in self.sent],
            ["19752/tokenize", "19751/v1/chat/completions", "19752/v1/chat/completions"],
        )
        count, pre, dec = [body for _, body, _ in self.sent]
        for body in [count, pre, dec]:
            self.assertEqual(body["messages"], self.body["messages"])
            self.assertEqual(
                body["chat_template_kwargs"],
                {"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": True},
            )
        self.assertEqual(pre["max_tokens"], 1)
        self.assertTrue(pre["ignore_eos"])
        self.assertNotIn("stop", pre)
        self.assertEqual(pre["kv_transfer_params"], {"do_remote_decode": True})
        self.assertEqual(dec["kv_transfer_params"], transfer())
        self.assertEqual(dec["max_tokens"], 9)
        self.assertEqual(dec["stop"], ["END"])
        self.assertEqual(pre["seed"], dec["seed"])
        record = self.latest()
        self.assertEqual({key for _, _, key in self.sent}, {record["id"]})
        self.assertTrue(record["ok"])
        self.assertEqual(record["groups"], [1, 1, 1, 2])
        self.assertEqual(record["output"], 5)

    async def test_invalid_requests(self):
        for bad in [{"stream": True}, {"n": 2}, {"kv_transfer_params": {}}]:
            self.body = bad
            with self.assertRaises(web.HTTPBadRequest):
                await self.call("nixl")
            self.assertEqual(self.sent, [])

    async def test_context_full(self):
        with self.assertRaises(web.HTTPBadRequest):
            await self.call("nixl", {"count": 131072})
        self.assertEqual(len(self.sent), 1)
        self.assertFalse(self.latest()["ok"])

    async def test_broken_handoff_never_falls_back(self):
        for bad in [
            {},
            dict(transfer(), remote_block_ids=[[], [1]]),
            dict(transfer(), do_remote_prefill=False),
            dict(transfer(), do_remote_decode=True),
            dict(transfer(), tp_size=2),
            dict(transfer(), remote_num_tokens=123),
            dict(transfer(), remote_block_ids=[4, 5]),
            dict(transfer(), remote_engine_id=""),
            *[
                {k: v for k, v in transfer().items() if k != key}
                for key in ("remote_request_id", "remote_host", "remote_port")
            ],
        ]:
            with self.subTest(params=bad):
                self.sent.clear()
                producer = dict(completion(123, 1), kv_transfer_params=bad)
                with self.assertRaises(web.HTTPBadGateway):
                    await self.call("nixl", {"count": 123}, producer, completion(123, 5))
                self.assertEqual(len(self.sent), 2)
                self.assertFalse(self.latest()["ok"])

    async def test_upstream_errors(self):
        for failure in [
            503,
            ServerDisconnectedError(),
            dict(completion(122, 1), kv_transfer_params=transfer()),
        ]:
            self.sent.clear()
            with self.assertRaises(web.HTTPBadGateway):
                await self.call("nixl", {"count": 123}, failure)
            self.assertEqual(len(self.sent), 2)
            self.assertFalse(self.latest()["ok"])

    async def test_decoder_usage(self):
        for invalid in [completion(121, 3), completion(123, 131072)]:
            with self.assertRaises(web.HTTPBadGateway):
                await self.call("decoder", {"count": 123}, invalid)
            self.assertFalse(self.latest()["ok"])


if __name__ == "__main__":
    unittest.main()
