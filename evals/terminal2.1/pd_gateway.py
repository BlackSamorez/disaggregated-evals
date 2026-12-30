"""Loopback gateway for stock Harbor, with a direct route and a NIXL 1P1D route."""

import argparse
import json
import time
import uuid
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web


def handoff(response, count, producer):
    kv = response.get("kv_transfer_params") or {}
    groups = kv.get("remote_block_ids")
    if (
        not kv.get("do_remote_prefill")
        or kv.get("do_remote_decode")
        or not kv.get("remote_engine_id")
        or not kv.get("remote_request_id")
        or kv.get("remote_host") != "127.0.0.1"
        or kv.get("remote_port") != producer + 100
        or kv.get("tp_size") != 1
        or kv.get("remote_num_tokens") != count - 1
        or not groups
        or not all(isinstance(group, list) and group for group in groups)
    ):
        raise ValueError("Producer returned no usable hybrid KV handoff")
    return kv


async def complete(request):
    mode = request.match_info["mode"]
    body = await request.json()
    if body.get("stream") or body.get("n", 1) != 1 or "kv_transfer_params" in body:
        raise web.HTTPBadRequest(text="Expected one non-streamed Harbor completion")
    body.pop("cache_prompt", None)
    limit = body.pop("max_completion_tokens", None) or body.get("max_tokens") or 32768
    body.pop("reasoning_effort", None)
    body.update(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0,
        repetition_penalty=1.0,
        seed=20261024,
        chat_template_kwargs={
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
            "preserve_thinking": True,
        },
    )
    start = time.monotonic()
    key = uuid.uuid4().hex
    record = dict(id=key, time=time.time(), mode=mode, ok=False)
    args = request.app["args"]

    async def post(port, path, payload):
        url = f"http://127.0.0.1:{port}/{path}"
        async with request.app["client"].post(url, json=payload, headers={"X-Request-Id": key}) as response:
            if response.status >= 400:
                record.update(upstream=port, status=response.status)
                raise web.HTTPBadGateway(text=await response.text())
            return await response.json()

    try:
        # Count with the decoder tokenizer. The same template and settings are used on both legs.
        destination = args.consumer if mode == "nixl" else args.control
        inputs = {k: body[k] for k in ("model", "messages", "tools", "chat_template_kwargs") if k in body}
        count = (await post(destination, "tokenize", inputs))["count"]
        record.update(input=count, count_s=time.monotonic() - start)
        if count >= 131072:
            raise web.HTTPBadRequest(text="Context limit reached")
        body["max_tokens"] = min(131072 - count, limit, 32768)
        path = "v1/chat/completions"
        if mode == "nixl":
            pre = dict(body, max_tokens=1, ignore_eos=True, kv_transfer_params={"do_remote_decode": True})
            pre.pop("stop", None)
            pre.pop("stream_options", None)
            before = time.monotonic()
            result = await post(args.producer, path, pre)
            kv = handoff(result, count, args.producer)
            if result["usage"]["prompt_tokens"] != count:
                raise ValueError("Producer token count mismatch")
            body["kv_transfer_params"] = kv
            record.update(
                prefill_s=time.monotonic() - before,
                remote_tokens=kv["remote_num_tokens"],
                groups=list(map(len, kv["remote_block_ids"])),
            )
        before = time.monotonic()
        result = await post(destination, path, body)
        usage = result["usage"]
        if usage["prompt_tokens"] != count or usage["total_tokens"] > 131072:
            raise ValueError("Decoder token count mismatch")
        record.update(
            ok=True,
            decode_leg_s=time.monotonic() - before,
            output=usage["completion_tokens"],
            finish=result["choices"][0]["finish_reason"],
        )
        result.pop("kv_transfer_params", None)
        return web.json_response(result)
    except ClientError as exc:
        record["error"] = type(exc).__name__
        raise web.HTTPBadGateway(text=record["error"]) from exc
    except ValueError as exc:
        record["error"] = str(exc)
        raise web.HTTPBadGateway(text=str(exc)) from exc
    finally:
        record["elapsed_s"] = time.monotonic() - start
        with args.log.open("a") as f:
            print(json.dumps(record), file=f)


async def client(app):
    # Requests can be minutes apart, beyond vLLM's keep-alive window.
    async with ClientSession(
        connector=TCPConnector(force_close=True), timeout=ClientTimeout(total=None)
    ) as session:
        app["client"] = session
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=int, default=19753)
    p.add_argument("--producer", type=int, default=19751)
    p.add_argument("--consumer", type=int, default=19752)
    p.add_argument("--port", type=int, default=19750)
    p.add_argument("--log", required=True, type=Path)
    args = p.parse_args()
    app = web.Application(client_max_size=16 << 20)
    app["args"] = args
    app.cleanup_ctx.append(client)
    app.router.add_post("/{mode:decoder|nixl}/v1/chat/completions", complete)
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None, handler_cancellation=True)
