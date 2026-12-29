"""Serial multimodal MTP calibration on a synthetic, two-turn coding prompt."""

import asyncio
import base64
import io
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw

from server import MODEL, SEED, serve, write


async def probe(root, out, arm, draft):
    run = out / f"{arm}-{draft}"
    run.mkdir(parents=True)
    im = Image.new("RGB", (1280, 720), "skyblue")
    ImageDraw.Draw(im).rectangle([200, 200, 600, 520], fill="red")
    data = io.BytesIO()
    im.save(data, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What color is the rectangle? Write a full HTML demo of 20 interactive buttons of this color with unique labels, animations, and a JS click counter.",
                },
                {"type": "image_url", "image_url": {"url": uri}},
            ],
        }
    ]
    async with serve(root, run, arm, "low", draft) as (client, load):
        for turn in range(2):
            req = dict(
                model=MODEL,
                messages=messages,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                seed=SEED,
                max_tokens=384,
                cache_prompt=True,
                reasoning_effort="low",
            )
            path = "/v1/chat/completions"
            async with client.post(path + "/input_tokens", json=req) as response:
                count = await response.json()
            t = time.monotonic()
            async with client.post(path, json=req) as response:
                obj = await response.json()
            wall = time.monotonic() - t
            write(run / f"response-{turn}.json", obj)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            print(
                arm,
                draft,
                turn,
                round(load, 2),
                round(wall, 3),
                count,
                obj["usage"],
                obj.get("timings"),
                flush=True,
            )
            assert count["input_tokens"] == obj["usage"]["prompt_tokens"]
            messages.extend(
                [
                    obj["choices"][0]["message"],
                    {"role": "user", "content": "Continue with complete JavaScript and CSS."},
                ]
            )


async def main():
    root, out, *trials = sys.argv[1:]
    for trial in trials:
        arm, draft = trial.split("-")
        await probe(Path(root).resolve(), Path(out).resolve(), arm, int(draft))


if __name__ == "__main__":
    asyncio.run(main())
