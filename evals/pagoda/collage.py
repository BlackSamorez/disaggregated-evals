"""Render one comparison figure per decoder from audited Pagoda captures."""

import argparse
from base64 import b64encode
import csv
from pathlib import Path

from playwright.sync_api import sync_playwright

from monitor import COMPARISONS, EFFORTS, LABELS

STYLE = """
* { box-sizing: border-box }
body { margin: 0; padding: 22px; background: #101923; color: #f0f5f9; font-family: Arial, sans-serif }
header { display: flex; justify-content: space-between; align-items: baseline }
h1 { font-size: 30px; margin: 0; letter-spacing: -.5px }
small { color: #adbecb; font-size: 19px }
main { display: grid; grid-template-columns: repeat(3, 512px); gap: 12px }
h2 { text-align: center; color: #c4d2df; font-size: 22px; font-weight: 500; margin: 15px 0 0 }
figure { margin: 0; background: #203040; border-radius: 6px; overflow: hidden }
img, .empty { display: block; width: 512px; height: 288px }
.empty { display: grid; place-items: center; color: #a7b6c4; background: #182531; font-size: 22px }
figcaption { display: flex; justify-content: space-between; font-size: 21px; padding: 13px 15px }
b { font-variant-numeric: tabular-nums }
.paired { color: #8de2c7 }
"""


def panel(root, results, arm, effort, paired):
    name = f"{arm}-{effort}"
    row = results.get(name)
    label = "With NVFP4 prefiller" if paired else "Decoder only"
    time = ""
    if row and row["preview"]:
        png = root / f"{name}.png"
        encoded = b64encode(png.read_bytes()).decode("ascii")
        content = f'<img alt="{label}, {effort}" src="data:image/png;base64,{encoded}">'
    else:
        text = "No capture" if row else "Pending"
        content = f'<div class="empty">{text}</div>'
    if row:
        minutes, seconds = divmod(round(float(row["task_s"])), 60)
        time = f"{minutes}m {seconds:02d}s"
    style = "paired" if paired else "single"
    return f'<figure>{content}<figcaption><span class="{style}">{label}</span><b>{time}</b></figcaption></figure>'


def render(root):
    with (root / "summary.csv").open() as f:
        results = {r["trial"]: r for r in csv.DictReader(f)}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1604, "height": 900}, offline=True)
        for decoder, paired in COMPARISONS:
            if not any(
                f"{arm}-{e}" in results for arm in (decoder, paired) for e in EFFORTS
            ):
                continue
            title = LABELS[decoder]
            panels = "".join(
                panel(root, results, arm, e, arm == paired)
                for arm in (decoder, paired)
                for e in EFFORTS
            )
            page.set_content(
                f'<!doctype html><meta charset="utf-8"><style>{STYLE}</style>'
                f"<header><h1>GSQ-RCO {title}</h1><small>Qwen3.8-27B with MTP &nbsp; / &nbsp; RTX 5090 &nbsp; / &nbsp; Task wall time</small></header>"
                f"<main><h2>Low</h2><h2>Medium</h2><h2>XHigh</h2>{panels}</main>"
            )
            page.evaluate(
                "Promise.all(Array.from(document.images, img => img.decode()))"
            )
            page.locator("body").screenshot(path=root / f"comparison-{title}.png")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    render(parser.parse_args().results)
