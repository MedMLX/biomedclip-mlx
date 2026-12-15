# /// script
# requires-python = ">=3.13"
# dependencies = ["playwright==1.66.0"]
# ///
"""Typeset the GitHub and Hub examples from the model guide's zero-shot match grid.

With Chrome installed, run from the repository root:
    uv run scripts/render_example.py ../medmlx.org/site/assets --hub-dir HUB_CARD_DIR
"""

import argparse
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast


class _Locator(Protocol):
    def screenshot(self, *, path: Path) -> None: ...


class _Page(Protocol):
    def goto(self, url: str) -> None: ...
    def evaluate(self, expression: str) -> object: ...
    def locator(self, selector: str) -> _Locator: ...


class _Browser(Protocol):
    def new_page(self, *, device_scale_factor: int) -> _Page: ...
    def close(self) -> None: ...


class _Chromium(Protocol):
    def launch(self, *, channel: str, args: list[str]) -> _Browser: ...


class _Playwright(Protocol):
    chromium: _Chromium


class _PlaywrightContext(Protocol):
    def __enter__(self) -> _Playwright: ...
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


class _SyncPlaywrightFactory(Protocol):
    def __call__(self) -> _PlaywrightContext: ...


LAYOUT = """<meta charset="utf-8">
<style>
@font-face { font-family: Plex; src: url(fonts/plex-sans-regular.woff2); }
@font-face { font-family: Plex; font-weight: 600; src: url(fonts/plex-sans-semibold.woff2); }
body { margin: 0; background: black; color: white; font-family: Plex, sans-serif; }
header { display: flex; align-items: center; justify-content: space-between;
         box-sizing: border-box; width: 600px; height: 60px; padding: 0 18px;
         font-size: 19px; letter-spacing: -.025em; }
header img { width: 150px; }
figure { margin: 0; }
figure img { display: block; width: 100%; }
#github { width: 838px; }
#hub { width: 600px; }
</style>
<header><img src="brand/wordmark-dark.svg" alt="MedMLX">
Biomedical image and text embeddings</header>
"""
PANELS = """<figure id="{}">
<img src="hero/biomedclip-matrix.webp" alt="">
</figure>"""


def render(assets: Path, hub: Path | None) -> None:
    """Capture each layout at twice its display width."""
    record = json.loads((assets / "hero" / "biomedclip-run.json").read_text())
    licenses = {source["license"] for source in record["source"]}
    if len(record["source"]) != 6 or licenses != {"CC0 1.0", "CC BY 4.0"}:
        raise ValueError("Check the six images' sources against the captions")

    sync_playwright = cast(
        _SyncPlaywrightFactory,
        import_module("playwright.sync_api").sync_playwright,
    )
    with TemporaryDirectory() as work, sync_playwright() as playwright:
        layout = Path(work) / "panels.html"
        layout.write_text(
            f'<!doctype html><base href="{assets.as_uri()}/">'
            + LAYOUT
            + PANELS.format("github")
            + PANELS.format("hub")
        )
        browser = playwright.chromium.launch(
            channel="chrome", args=["--allow-file-access-from-files"]
        )
        page = browser.new_page(device_scale_factor=2)
        page.goto(layout.as_uri())
        page.evaluate("Promise.all(Array.from(document.images, image => image.decode()))")
        page.evaluate("document.fonts.ready")
        page.locator("#github").screenshot(
            path=Path(__file__).resolve().parents[1] / "docs" / "example.png"
        )
        if hub:
            page.locator("#hub").screenshot(path=hub / "showcase.png")
            page.locator("header").screenshot(path=hub / "banner.png")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--hub-dir", type=Path)
    args = parser.parse_args()
    render(args.assets.resolve(), args.hub_dir)
