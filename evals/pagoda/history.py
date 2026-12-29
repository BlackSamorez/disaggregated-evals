"""Capture actual source revisions and browser frames for an agent's canvas history."""

import asyncio
from datetime import datetime, timezone
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class CanvasHistory:
    def __init__(self, run, *, width=1280, height=720, frames=6, interval=0.5):
        self.root = Path(run).resolve() / "history"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "events.jsonl"
        old = (
            [json.loads(line) for line in self.manifest.read_text().splitlines()]
            if self.manifest.exists()
            else []
        )
        revisions = [r for r in old if r["event"] == "revision"]
        self.revision = len(revisions)
        self.frame = max((r["frame"] for r in old if r["event"] == "frame"), default=0)
        self.last_sha = revisions[-1]["sha256"] if revisions else None
        self.width, self.height, self.frames, self.interval = (
            width,
            height,
            frames,
            interval,
        )
        self.browser = self.playwright = self.server = None
        self.thread = None

    def append(self, event):
        event = {
            "timestamp": time.time(),
            "utc": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with self.manifest.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return event

    async def __aenter__(self):
        from playwright.async_api import async_playwright

        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(HERE / ".cache/browsers"))
        self.playwright = await async_playwright().start()
        try:
            self.browser = await self.playwright.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--disable-dev-shm-usage",
                ],
            )
            self.server = ThreadingHTTPServer(
                ("127.0.0.1", 0), partial(QuietHandler, directory=str(self.root))
            )
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *args):
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()
        if self.server:
            await asyncio.to_thread(self.server.shutdown)
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=5)

    async def capture(self, html, *, turn, tool, call_id=None):
        """Call after every agent tool, so bash edits are recorded as well as writes."""
        source = Path(html)
        if not source.exists():
            return None
        data = source.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha == self.last_sha:
            return None
        self.last_sha = sha
        self.revision += 1
        stem = f"{self.revision:05d}-{sha[:12]}"
        revision_dir = self.root / "revisions" / stem
        revision_dir.mkdir(parents=True, exist_ok=False)
        (revision_dir / "index.html").write_bytes(data)
        self.append(
            {
                "event": "revision",
                "revision": self.revision,
                "sha256": sha,
                "source": str((revision_dir / "index.html").relative_to(self.root)),
                "turn": turn,
                "tool": tool,
                "call_id": call_id,
                "bytes": len(data),
            }
        )
        page = await self.browser.new_page(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
            service_workers="block",
        )

        async def route_request(route):
            url = urlparse(route.request.url)
            if (url.scheme == "http" and url.netloc == f"127.0.0.1:{self.server.server_port}") or (
                url.scheme == "https"
                and url.netloc
                in {
                    "cdn.jsdelivr.net",
                    "unpkg.com",
                    "cdnjs.cloudflare.com",
                    "esm.sh",
                    "threejs.org",
                    "fonts.googleapis.com",
                    "fonts.gstatic.com",
                }
            ):
                await route.continue_()
            else:
                await route.abort()

        await page.context.route("**/*", route_request)
        await page.context.route_web_socket("**/*", lambda ws: ws.close())
        diagnostics = []
        page.on(
            "pageerror",
            lambda error: diagnostics.append({"type": "pageerror", "text": str(error)}),
        )
        page.on(
            "console",
            lambda message: (
                diagnostics.append({"type": message.type, "text": message.text})
                if message.type in ("error", "warning")
                else None
            ),
        )
        page.on(
            "requestfailed",
            lambda request: diagnostics.append(
                {"type": "requestfailed", "url": request.url, "text": request.failure}
            ),
        )
        paths = []
        try:
            await page.add_init_script("""
                window.__pagodaCanvases = [];
                const original = HTMLCanvasElement.prototype.getContext;
                HTMLCanvasElement.prototype.getContext = function(type, ...args) {
                    const context = original.call(this, type, ...args);
                    if (context && String(type).startsWith('webgl') && !this.__pagodaSeen) {
                        this.__pagodaSeen = true;
                        const ext = context.getExtension('WEBGL_debug_renderer_info');
                        window.__pagodaCanvases.push({type, renderer: ext ? context.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown'});
                    }
                    return context;
                };
            """)
            url = f"http://127.0.0.1:{self.server.server_port}/revisions/{stem}/index.html"
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            except Exception as error:
                diagnostics.append({"type": "navigation", "text": str(error)})
            frame_dir = self.root / "frames"
            frame_dir.mkdir(exist_ok=True)
            start = time.monotonic()
            for index in range(self.frames):
                await asyncio.sleep(max(0, start + index * self.interval - time.monotonic()))
                self.frame += 1
                relative = f"frames/{self.frame:07d}.png"
                try:
                    await page.screenshot(path=str(self.root / relative), timeout=30000)
                except Exception as error:
                    diagnostics.append({"type": "screenshot", "text": str(error)})
                    if paths:
                        break  # Earlier real frames remain valid model inputs.
                    raise
                try:
                    stats = await asyncio.wait_for(
                        page.evaluate("""() => ({
                    title: document.title,
                    canvases: Array.from(document.querySelectorAll('canvas')).map(c => ({width:c.width,height:c.height})),
                    webgl: window.__pagodaCanvases || []
                })"""),
                        timeout=5,
                    )
                except Exception as error:
                    diagnostics.append({"type": "browser_stats", "text": str(error)})
                    stats = {}
                self.append(
                    {
                        "event": "frame",
                        "frame": self.frame,
                        "revision": self.revision,
                        "path": relative,
                        "turn": turn,
                        "tool": tool,
                        "call_id": call_id,
                        "seconds_after_load": time.monotonic() - start,
                        "browser": stats,
                    }
                )
                paths.append(str(self.root / relative))
        finally:
            try:
                await asyncio.wait_for(page.close(), timeout=10)
            except Exception as error:
                diagnostics.append({"type": "page_close", "text": str(error)})
            self.append(
                {
                    "event": "diagnostics",
                    "revision": self.revision,
                    "items": diagnostics,
                }
            )
        return {
            "revision": self.revision,
            "sha256": sha,
            "screenshots": paths,
            "diagnostics": diagnostics,
        }
