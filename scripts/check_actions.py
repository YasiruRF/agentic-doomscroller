#!/usr/bin/env python3
"""Check that the reel action selectors still match Instagram's page. Run with the server STOPPED
(it uses the same browser profile). Needs a logged-in profile (log in once via the dashboard).

Default is read-only: finds the current reel and reports whether Like / Comment / Save are found.
  --toggle   also clicks Like and Save, then clicks them again to undo (reversible)
  --comments also opens the comment panel, checks the input box, and closes it (never posts)

  python scripts/check_actions.py [--toggle] [--comments]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from app.browser import COMMENT_BOX, InstagramBrowser  # noqa: E402

CHECKS = {
    "Like": 'svg[aria-label="Like"], svg[aria-label="Unlike"]',
    "Comment": 'svg[aria-label="Comment"]',
    "Save": 'svg[aria-label="Save"], svg[aria-label="Remove"]',
}


async def visible(b: InstagramBrowser, sel: str) -> bool:
    try:
        return await b._reel(sel).is_visible(timeout=2000)
    except Exception:
        return False


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toggle", action="store_true")
    ap.add_argument("--comments", action="store_true")
    args = ap.parse_args()

    b = InstagramBrowser()
    ok = True
    try:
        await b.goto("https://www.instagram.com/")
        if not await b.is_logged_in():
            print("Not logged in - log in once via the dashboard, then re-run.")
            return 2
        await b.open_reels()
        info = await b.current_reel()
        print(f"current reel found: {info.get('found')}  author=@{info.get('author')}  liked={info.get('liked')}")
        if not info.get("found"):
            return 1
        for name, sel in CHECKS.items():
            hit = await visible(b, sel)
            ok &= hit
            print(f"  {name:<8} {'OK' if hit else 'NOT FOUND'}")

        if args.toggle:
            for name, on, off in (("Like", "Like", "Unlike"), ("Save", "Save", "Remove")):
                first = on if await visible(b, f'svg[aria-label="{on}"]') else off
                second = off if first == on else on
                await b.click(b._reel(f'svg[aria-label="{first}"]'))
                flipped = await visible(b, f'svg[aria-label="{second}"]')
                await b.click(b._reel(f'svg[aria-label="{second}"]'))  # undo
                ok &= flipped
                print(f"  {name} toggle {'OK' if flipped else 'FAILED'} (undone)")

        if args.comments:
            await b.click(b._reel(CHECKS["Comment"]))
            assert b._page is not None
            box = await b._page.locator(COMMENT_BOX).first.is_visible(timeout=4000)
            ok &= box
            print(f"  Comment box {'OK' if box else 'NOT FOUND'} (nothing posted)")
            await b._close_comments()
        return 0 if ok else 1
    finally:
        await b.stop()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
