"""Headless browser check of the review dashboard: every page renders, with no JavaScript errors.

Opens the How / Overview / Stories pages, a story with each revision view (story text, as written,
changes vs draft, side by side), a mismatched-letter revision (its letter comes from another story's
file) and each editor-letter tab; fails on any console error or uncaught exception, and saves
screenshots for reading. Needs Playwright (here: the AI-Research-Index venv) and a running server:
    BASIC_AUTH_USER=t BASIC_AUTH_PASS=t PORT=8765 python3 dashboard/server.py &
    /home/jdr/raca/private_projects/AI-Research-Index/jdr-scratch/.venv/bin/python scripts/dashboard_smoke.py \
        --url http://127.0.0.1:8765 --user t --password t --run canary-v4 --author llama-3.1-8b \
        --story test/example_004 --shots /tmp/dash
"""

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--author", required=True)
    p.add_argument("--story", required=True)
    p.add_argument("--shots", type=Path, required=True)
    a = p.parse_args()
    a.shots.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    story = f"#/stories/{a.run}/{a.author}/{a.story.replace('/', '%2F')}"
    pages = [
        ("how", "#/how", "How the experiment works"),
        ("overview", f"#/overview/{a.run}", "Overview"),
        ("story", story, "Human Part One"),
        ("rev-story", story + "?rev=R1&view=story", "R1 ·"),
        ("rev-written", story + "?rev=R2&view=written", "As written"),
        ("rev-diff", story + "?rev=R2&view=diff", "Changes vs draft"),
        ("rev-side", story + "?rev=R3&view=side", "Side by side"),
        ("rev-mismatched", story + "?rev=R2x&view=story", "a different story"),
        ("letter-aims", story + "?letter=author_note", "Author's-aims editor"),
        ("how-editors", "#/how", "The four editors"),
        ("prompt-dropdown", story + "?rev=R2&view=story", "Prompt used for this step"),
        ("scores-dropdown", story + "?rev=R2&view=story", "Flattening scores"),
        ("scores-tab", "#/scores", "Flattening scores"),
        ("scores-points", "#/scores?metric=affective_charge&points=1", "Affective charge"),
        ("scores-set", "#/scores?metric=style_variance_rel_human", "Style variety vs human"),
    ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        creds = {"username": a.user, "password": a.password}
        ctx = browser.new_context(http_credentials=creds, viewport={"width": 1280, "height": 900})
        page = ctx.new_page()
        page.on("console", lambda m: errors.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        for name, frag, must_see in pages:
            page.goto(a.url + "/" + frag)
            page.wait_for_timeout(900)
            text = page.inner_text("body")
            if must_see not in text:
                errors.append(f"{name}: expected text {must_see!r} not found")
            if "Error" in text and "pre" in page.content() and "<pre>" in page.content():
                errors.append(f"{name}: the page shows an error")
            page.screenshot(path=str(a.shots / f"{name}.png"), full_page=False)
        mobile = browser.new_context(http_credentials=creds, viewport={"width": 390, "height": 844})
        mp = mobile.new_page()
        mp.goto(a.url + "/" + story + "?rev=R2&view=diff")
        mp.wait_for_timeout(900)
        width = mp.evaluate("document.documentElement.scrollWidth")
        if width > 400:
            errors.append(f"mobile: page is {width}px wide (horizontal scroll)")
        mp.screenshot(path=str(a.shots / "mobile.png"))
        browser.close()
    for e in errors:
        print("FAIL:", e)
    print("OK: all pages rendered without errors" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
