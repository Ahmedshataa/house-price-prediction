"""Take screenshots of every dashboard tab (used by .github/workflows/screenshots.yml).

Run with the dashboard already serving on http://localhost:8501.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/screenshots")
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")  # Google Chrome is preinstalled on GitHub runners
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
    page.goto("http://localhost:8501")
    page.wait_for_selector("text=Median price", timeout=300_000)
    page.wait_for_timeout(2500)
    for i, name in enumerate(["Overview", "Map", "Explore", "Model", "Predict"], 1):
        page.get_by_role("tab", name=name).click()
        page.wait_for_timeout(6000 if name == "Map" else 3000)
        page.screenshot(path=str(OUT / f"{i}-{name.lower()}.png"))
    browser.close()
