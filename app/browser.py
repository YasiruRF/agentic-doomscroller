from __future__ import annotations

import asyncio
import base64
import json
import math
import random
from pathlib import Path
from typing import Any

from playwright.async_api import BrowserContext, Locator, Page, Playwright, async_playwright

from app.config import PROFILE_DIR, STORAGE_STATE_PATH, get_browser_channel, get_headless

VIEWPORT = {"width": 1280, "height": 800}

# Visible AI cursor drawn inside the page; it follows real mouse events, so it also shows
# in the screencast and in the headed window.
CURSOR_SCRIPT = """
(() => {
  if (window.top !== window || window.__dsCursor) return;  // top page only: never touch captcha iframes
  window.__dsCursor = true;
  const mount = () => {
    if (!document.body) return setTimeout(mount, 50);
    const c = document.createElement('div');
    c.id = '__ds_cursor';
    c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;z-index:2147483647;pointer-events:none;' +
      'transform:translate(-100px,-100px);transition:none';
    c.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24"><path d="M3 2l7 19 2.6-7.6L20 11z" ' +
      'fill="#ff375f" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    document.body.appendChild(c);
    document.addEventListener('mousemove', e => {
      c.style.transform = `translate(${e.clientX - 3}px, ${e.clientY - 2}px)`;
    }, true);
    document.addEventListener('mousedown', e => {
      const r = document.createElement('div');
      r.style.cssText = `position:fixed;left:${e.clientX - 14}px;top:${e.clientY - 14}px;width:28px;height:28px;` +
        'border-radius:50%;border:2px solid #ff375f;z-index:2147483646;pointer-events:none;' +
        'transition:transform .45s ease-out,opacity .45s ease-out';
      document.body.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(2)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 500);
    }, true);
  };
  mount();
})();
"""

# Marks the reel that is currently on screen with data-ds-reel="cur" and returns its details.
CURRENT_REEL_JS = r"""
() => {
  document.querySelectorAll('[data-ds-reel]').forEach(el => el.removeAttribute('data-ds-reel'));
  const vh = window.innerHeight, vw = window.innerWidth;
  let best = null, bestArea = 0;
  for (const v of document.querySelectorAll('video')) {
    const r = v.getBoundingClientRect();
    const w = Math.max(0, Math.min(vw, r.right) - Math.max(0, r.left));
    const h = Math.max(0, Math.min(vh, r.bottom) - Math.max(0, r.top));
    if (w * h > bestArea) { bestArea = w * h; best = v; }
  }
  if (!best) return { found: false };
  // Smallest ancestor that holds this reel's Like/Unlike button
  let box = best.parentElement;
  while (box && box !== document.body &&
         !box.querySelector('svg[aria-label="Like"], svg[aria-label="Unlike"]')) {
    box = box.parentElement;
  }
  if (!box || box === document.body) box = best.parentElement;
  box.setAttribute('data-ds-reel', 'cur');
  let author = '';
  // Profile links look like /username/ or /username/reels/ (skip /explore/, /reels/audio/, tags...)
  const reserved = ['reels', 'reel', 'p', 'explore', 'stories', 'direct', 'accounts'];
  for (const a of box.querySelectorAll('a[href^="/"]')) {
    const m = (a.getAttribute('href') || '').match(/^\/([A-Za-z0-9._]+)\/(?:reels\/)?$/);
    if (m && !reserved.includes(m[1])) { author = m[1]; break; }
  }
  let audio = '';
  const al = box.querySelector('a[href*="/audio/"]');
  if (al) audio = (al.innerText || '').trim();
  const r = best.getBoundingClientRect();
  return {
    found: true,
    id: best.currentSrc || best.src || String(Math.round(r.top)),
    author,
    audio,
    caption: (box.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 500),
    liked: !!box.querySelector('svg[aria-label="Unlike"]'),
    video: { x: Math.max(0, r.left), y: Math.max(0, r.top),
             width: Math.min(vw, r.right) - Math.max(0, r.left),
             height: Math.min(vh, r.bottom) - Math.max(0, r.top) },
  };
}
"""

COMMENT_BOX = (
    'input[placeholder*="comment" i], textarea[aria-label*="comment" i], textarea[placeholder*="comment" i], '
    'div[contenteditable="true"][aria-label*="comment" i]'
)


async def _shown(locator: Locator, timeout_ms: int) -> bool:
    """Wait up to timeout_ms for the element to be visible (Locator.is_visible() does not wait)."""
    try:
        await locator.wait_for(state="visible", timeout=timeout_ms)
        return True
    except Exception:
        return False


class InstagramBrowser:
    """Persistent-profile Playwright browser with a live screencast and a visible, human-like cursor."""

    def __init__(self, profile_dir: Path = PROFILE_DIR) -> None:
        self.profile_dir = profile_dir
        self._pw: Playwright | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._lock = asyncio.Lock()
        self._cursor = (VIEWPORT["width"] / 2, VIEWPORT["height"] / 2)
        self._frame_subs: set[asyncio.Queue[bytes]] = set()
        self._cdp: Any = None

    @property
    def is_running(self) -> bool:
        return self._page is not None and not self._page.is_closed()

    def has_saved_session(self) -> bool:
        return (self.profile_dir / "Default").exists() or STORAGE_STATE_PATH.exists()

    async def start(self) -> None:
        async with self._lock:
            if self.is_running:
                return
            self._pw = await async_playwright().start()
            kwargs: dict[str, Any] = {
                "headless": get_headless(),
                "viewport": VIEWPORT,
                "locale": "en-US",
                "args": [
                    "--disable-blink-features=AutomationControlled",
                    "--disable-backgrounding-occluded-windows",
                    "--disable-renderer-backgrounding",
                    "--disable-background-timer-throttling",
                    "--autoplay-policy=no-user-gesture-required",
                ],
                "ignore_default_args": ["--enable-automation"],
            }
            channel = get_browser_channel()
            if channel:
                kwargs["channel"] = channel
            self._context = await self._pw.chromium.launch_persistent_context(
                str(self.profile_dir), **kwargs
            )
            await self._context.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
            )
            await self._context.add_init_script(CURSOR_SCRIPT)
            await self._import_legacy_cookies()
            self._page = self._context.pages[0] if self._context.pages else await self._context.new_page()
            self._context.on("page", self._on_new_page)
            await self._start_screencast()

    async def _import_legacy_cookies(self) -> None:
        """One-time migration: load cookies from an old/imported storage_state.json into the profile."""
        if not STORAGE_STATE_PATH.exists() or not self._context:
            return
        try:
            cookies = json.loads(STORAGE_STATE_PATH.read_text(encoding="utf-8")).get("cookies", [])
            if cookies:
                await self._context.add_cookies(cookies)
        except Exception:
            pass
        STORAGE_STATE_PATH.rename(STORAGE_STATE_PATH.with_suffix(".imported.json"))

    async def _on_new_page(self, page: Page) -> None:
        # Instagram rarely opens tabs; if it does, close them and stay on the main page.
        if self._page and page != self._page:
            await page.close()

    async def stop(self) -> None:
        async with self._lock:
            if self._context:
                try:
                    await self._context.close()
                except Exception:
                    pass
            if self._pw:
                await self._pw.stop()
            self._page = self._context = self._pw = self._cdp = None

    def import_storage_state(self, raw_json: str) -> None:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict) or "cookies" not in parsed:
            raise ValueError("Invalid Playwright storage_state JSON (missing 'cookies' key).")
        STORAGE_STATE_PATH.write_text(json.dumps(parsed), encoding="utf-8")

    # --- Live screencast ---
    async def _start_screencast(self) -> None:
        assert self._context and self._page
        self._cdp = await self._context.new_cdp_session(self._page)
        self._cdp.on("Page.screencastFrame", self._on_frame)
        await self._cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 60, "maxWidth": VIEWPORT["width"], "maxHeight": VIEWPORT["height"],
             "everyNthFrame": 2},  # half the frames: plenty for a live view, saves CPU for the models
        )

    def _on_frame(self, params: dict[str, Any]) -> None:
        frame = base64.b64decode(params["data"])
        for q in list(self._frame_subs):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(frame)
        if self._cdp:
            asyncio.create_task(
                self._cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
            )

    def subscribe_frames(self) -> asyncio.Queue[bytes]:
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        self._frame_subs.add(q)
        return q

    def unsubscribe_frames(self, q: asyncio.Queue[bytes]) -> None:
        self._frame_subs.discard(q)

    async def snapshot_frame(self) -> bytes:
        """Push one frame now (screencast only sends on change, so a new viewer would see nothing)."""
        return await self.screenshot_bytes(quality=60)

    # --- Human input relayed from the dashboard ---
    async def human_input(self, ev: dict[str, Any]) -> None:
        if not self.is_running:
            return
        assert self._page is not None
        t = ev.get("t")
        x, y = float(ev.get("x", 0)), float(ev.get("y", 0))
        m = self._page.mouse
        if t == "move":
            await m.move(x, y)
            self._cursor = (x, y)
        elif t == "down":
            await m.move(x, y)
            await m.down(button=ev.get("button", "left"))
        elif t == "up":
            await m.move(x, y)
            await m.up(button=ev.get("button", "left"))
        elif t == "wheel":
            await m.move(x, y)
            await m.wheel(float(ev.get("dx", 0)), float(ev.get("dy", 0)))
        elif t == "text":
            await self._page.keyboard.type(str(ev.get("text", ""))[:500])
        elif t == "key":
            await self._page.keyboard.press(str(ev.get("key", ""))[:40])

    # --- Navigation & login ---
    async def goto(self, url: str = "https://www.instagram.com/") -> str:
        await self.start()
        assert self._page is not None
        await self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await asyncio.sleep(2.0)
        await self.dismiss_popups()
        return self._page.url

    async def dismiss_popups(self) -> None:
        if not self._page:
            return
        for label in ("Not Now", "Not now", "Decline optional cookies", "Allow all cookies"):
            try:
                btn = self._page.get_by_role("button", name=label).first
                if await _shown(btn, 600):
                    await self.click(btn)
            except Exception:
                pass

    async def is_logged_in(self) -> bool:
        if not self._page:
            return False
        url = self._page.url
        if "instagram.com" not in url or any(
            k in url for k in ("/accounts/login", "challenge", "two_factor", "checkpoint")
        ):
            return False
        for sel in (
            'svg[aria-label="Home"]',
            'svg[aria-label="New post"]',
            'a[href="/direct/inbox/"]',
            'a[href="/reels/"]',
        ):
            try:
                if await _shown(self._page.locator(sel).first, 800):
                    return True
            except Exception:
                pass
        return False

    async def auto_login(self, username: str, password: str) -> tuple[bool, str]:
        """Best-effort login with .env credentials. Falls back to manual login in the live view."""
        await self.goto("https://www.instagram.com/accounts/login/")
        if await self.is_logged_in():
            return True, "Already logged in"
        assert self._page is not None
        try:
            user_input = self._page.locator(
                'input[name="username"], input[name="email"], input[aria-label*="username" i]'
            ).first
            pass_input = self._page.locator(
                'input[name="password"], input[name="pass"], input[type="password"]'
            ).first
            await user_input.wait_for(state="visible", timeout=10000)
            await self.click(user_input)
            await self._page.keyboard.type(username, delay=random.randint(45, 95))
            await asyncio.sleep(random.uniform(0.4, 0.9))
            await self.click(pass_input)
            await self._page.keyboard.type(password, delay=random.randint(45, 95))
            await asyncio.sleep(random.uniform(0.4, 0.9))
            await self._page.keyboard.press("Enter")

            for _ in range(12):
                await asyncio.sleep(1.2)
                await self.dismiss_popups()
                if await self.is_logged_in():
                    return True, "Logged into Instagram."
                url = self._page.url.lower()
                if any(k in url for k in ("challenge", "two_factor", "checkpoint", "suspended")):
                    return False, "Instagram wants verification — finish it in the live view."
            err = self._page.locator('#slfErrorAlert, [role="alert"]').first
            if await _shown(err, 800):
                return False, f"Instagram says: {(await err.inner_text()).strip()}"
            return False, "Login didn't complete — finish it in the live view."
        except Exception as exc:
            return False, f"Auto-login error: {exc}"

    async def screenshot_bytes(self, quality: int = 72, clip: dict[str, float] | None = None) -> bytes:
        await self.start()
        assert self._page is not None
        if clip and clip.get("width", 0) > 50 and clip.get("height", 0) > 50:
            return await self._page.screenshot(type="jpeg", quality=quality, clip=clip)
        return await self._page.screenshot(type="jpeg", quality=quality, full_page=False)

    # --- Human-like cursor ---
    async def move_cursor(self, x: float, y: float) -> None:
        """Glide along a curved path with ease-in-out, like a hand on a mouse."""
        assert self._page is not None
        sx, sy = self._cursor
        dist = math.hypot(x - sx, y - sy)
        steps = max(8, min(40, int(dist / 18)))
        # Control point offset perpendicular to the path for a gentle arc
        mx, my = (sx + x) / 2, (sy + y) / 2
        nx, ny = -(y - sy), x - sx
        norm = math.hypot(nx, ny) or 1
        bend = random.uniform(-0.25, 0.25) * dist
        cx, cy = mx + nx / norm * bend, my + ny / norm * bend
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)  # smoothstep easing
            px = (1 - t) ** 2 * sx + 2 * (1 - t) * t * cx + t * t * x
            py = (1 - t) ** 2 * sy + 2 * (1 - t) * t * cy + t * t * y
            await self._page.mouse.move(px, py)
            await asyncio.sleep(random.uniform(0.008, 0.02))
        self._cursor = (x, y)

    async def click(self, target: Locator) -> None:
        box = await target.bounding_box()
        if not box:
            raise RuntimeError("Element has no position on screen")
        x = box["x"] + box["width"] * random.uniform(0.35, 0.65)
        y = box["y"] + box["height"] * random.uniform(0.35, 0.65)
        await self.move_cursor(x, y)
        await asyncio.sleep(random.uniform(0.08, 0.2))
        assert self._page is not None
        await self._page.mouse.click(x, y, delay=random.randint(40, 110))
        await asyncio.sleep(random.uniform(0.3, 0.6))

    # --- Reels ---
    async def open_reels(self) -> None:
        assert self._page is not None
        if "/reels/" in self._page.url:
            return
        link = self._page.locator('a[href="/reels/"]').first
        try:
            if await _shown(link, 2500):
                await self.click(link)
                await self._page.wait_for_url("**/reels/**", timeout=10000)
        except Exception:
            pass
        if "/reels/" not in self._page.url:
            await self.goto("https://www.instagram.com/reels/")
        await asyncio.sleep(2.0)

    async def current_reel(self) -> dict[str, Any]:
        assert self._page is not None
        for _ in range(6):
            info = await self._page.evaluate(CURRENT_REEL_JS)
            if info.get("found"):
                return info
            await asyncio.sleep(0.8)
        return {"found": False}

    def _reel(self, selector: str) -> Locator:
        assert self._page is not None
        return self._page.locator(f'[data-ds-reel="cur"] {selector}').first

    async def like_current(self) -> tuple[bool, str]:
        try:
            if await _shown(self._reel('svg[aria-label="Unlike"]'), 400):
                return False, "Already liked"
            like = self._reel('svg[aria-label="Like"]')
            if not await _shown(like, 1500):
                return False, "Like button not found"
            await self.click(like)
            return True, "Liked reel"
        except Exception as exc:
            return False, f"Like failed: {exc}"

    async def save_current(self) -> tuple[bool, str]:
        try:
            if await _shown(self._reel('svg[aria-label="Remove"]'), 400):
                return False, "Already saved"
            save = self._reel('svg[aria-label="Save"]')
            if not await _shown(save, 1500):
                return False, "Save button not found"
            await self.click(save)
            return True, "Saved reel"
        except Exception as exc:
            return False, f"Save failed: {exc}"

    async def open_comments(self) -> tuple[bool, str]:
        """Open the current reel's comment panel and focus the input (can run while the text is written)."""
        assert self._page is not None
        try:
            icon = self._reel('svg[aria-label="Comment"]')
            if not await _shown(icon, 1500):
                return False, "Comment button not found"
            await self.click(icon)
            box = self._page.locator(COMMENT_BOX).first
            if not await _shown(box, 4000):
                await self._close_comments()
                return False, "Comment box not found"
            await self.click(box)
            return True, "Comments open"
        except Exception as exc:
            await self._close_comments()
            return False, f"Open comments failed: {exc}"

    async def post_comment(self, text: str) -> tuple[bool, str]:
        """Type into the already-open comment box, post, close the panel."""
        assert self._page is not None
        try:
            box = self._page.locator(COMMENT_BOX).first
            if not await _shown(box, 1500):
                return False, "Comment box closed before posting"
            await self.click(box)
            await self._page.keyboard.type(text, delay=random.randint(45, 95))
            await asyncio.sleep(random.uniform(0.5, 1.0))
            await self._page.keyboard.press("Enter")
            await asyncio.sleep(1.5)
            return True, f"Commented: {text}"
        except Exception as exc:
            return False, f"Comment failed: {exc}"
        finally:
            await self._close_comments()

    async def close_comments(self) -> None:
        await self._close_comments()

    async def comment_current(self, text: str) -> tuple[bool, str]:
        ok, note = await self.open_comments()
        return await self.post_comment(text) if ok else (False, note)

    async def _close_comments(self) -> None:
        assert self._page is not None
        close = self._page.locator('svg[aria-label="Close"]').first
        try:
            if await _shown(close, 600):
                await self.click(close)
                return
        except Exception:
            pass
        await self._page.keyboard.press("Escape")
        await asyncio.sleep(0.4)

    async def next_reel(self, video_box: dict[str, float] | None, prev_id: str) -> None:
        """Hover the video, then ArrowDown (snaps exactly one reel); wheel as fallback."""
        assert self._page is not None
        vb = video_box or {"x": 400, "y": 100, "width": 480, "height": 600}
        await self.move_cursor(
            vb["x"] + vb["width"] * random.uniform(0.3, 0.7),
            vb["y"] + vb["height"] * random.uniform(0.3, 0.6),
        )
        await self._page.keyboard.press("ArrowDown")
        await asyncio.sleep(1.2)
        info = await self._page.evaluate(CURRENT_REEL_JS)
        if info.get("found") and info.get("id") == prev_id:
            await self._page.mouse.wheel(0, VIEWPORT["height"])
            await asyncio.sleep(1.2)

    # --- Dispatch publishing (unchanged flow) ---
    async def publish_post(self, image_path: Path, caption: str) -> tuple[bool, str]:
        await self.start()
        assert self._page is not None
        try:
            if "instagram.com" not in self._page.url:
                await self.goto("https://www.instagram.com/")
            create_btn = self._page.locator(
                'svg[aria-label="New post"], a:has(svg[aria-label="New post"])'
            ).first
            if not await _shown(create_btn, 4000):
                return False, "Create ('New post') button not found — are you logged in?"
            await self.click(create_btn)
            post_menu = self._page.get_by_role("link", name="Post").first
            try:
                if await _shown(post_menu, 1000):
                    await self.click(post_menu)
            except Exception:
                pass
            await self._page.locator('input[type="file"]').first.set_input_files(str(image_path))
            await asyncio.sleep(2.0)
            for _ in range(2):
                next_btn = self._page.get_by_role("button", name="Next").first
                if await _shown(next_btn, 4000):
                    await self.click(next_btn)
                    await asyncio.sleep(1.0)
            caption_box = self._page.locator(
                'div[aria-label*="caption" i][contenteditable="true"], textarea[aria-label*="caption" i]'
            ).first
            if await _shown(caption_box, 3000):
                await self.click(caption_box)
                await self._page.keyboard.type(caption, delay=20)
                await asyncio.sleep(0.8)
            share_btn = self._page.get_by_role("button", name="Share").first
            if not await _shown(share_btn, 4000):
                return False, "Share button not found"
            await self.click(share_btn)
            await asyncio.sleep(5.0)
            return True, "Published post to Instagram!"
        except Exception as exc:
            return False, f"Publish failed: {exc}"
