from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from app.config import STORAGE_STATE_PATH, get_headless

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class InstagramBrowser:
    """Async Playwright controller for Instagram with persistent session and interactive login."""

    def __init__(self, storage_path: Path = STORAGE_STATE_PATH) -> None:
        self.storage_path = storage_path
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        return self._page is not None and not self._page.is_closed()

    def has_saved_session(self) -> bool:
        return self.storage_path.exists() and self.storage_path.stat().st_size > 10

    async def start(self) -> None:
        async with self._lock:
            if self.is_running:
                return
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(
                headless=get_headless(),
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-blink-features=AutomationControlled",
                ],
            )
            context_kwargs: dict[str, Any] = {
                "viewport": {"width": 1280, "height": 800},
                "user_agent": USER_AGENT,
                "locale": "en-US",
            }
            if self.has_saved_session():
                context_kwargs["storage_state"] = str(self.storage_path)

            self._context = await self._browser.new_context(**context_kwargs)
            self._page = await self._context.new_page()
            # Reduce obvious webdriver flag without bypassing security controls
            await self._page.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
            )

    async def stop(self) -> None:
        async with self._lock:
            if self._context:
                try:
                    await self._context.storage_state(path=str(self.storage_path))
                except Exception:
                    pass
                await self._context.close()
            if self._browser:
                await self._browser.close()
            if self._pw:
                await self._pw.stop()
            self._page = None
            self._context = None
            self._browser = None
            self._pw = None

    async def save_session(self) -> bool:
        if not self._context:
            return False
        await self._context.storage_state(path=str(self.storage_path))
        return True

    def import_storage_state(self, raw_json: str) -> None:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict) or "cookies" not in parsed:
            raise ValueError("Invalid Playwright storage_state JSON (missing 'cookies' key).")
        self.storage_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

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
                if await btn.is_visible(timeout=600):
                    await btn.click()
                    await asyncio.sleep(0.5)
            except Exception:
                pass

    async def is_logged_in(self) -> bool:
        if not self._page:
            return False
        url = self._page.url
        if "/accounts/login" in url:
            return False
        try:
            # Check for standard logged-in navigation icons or feed articles
            for sel in (
                'svg[aria-label="Home"]',
                'svg[aria-label="New post"]',
                'a[href="/direct/inbox/"]',
                "article",
            ):
                if await self._page.locator(sel).first.is_visible(timeout=1200):
                    return True
        except Exception:
            pass
        return False

    async def auto_login(self, username: str, password: str) -> tuple[bool, str]:
        """Log into Instagram using credentials from .env and persist cookies to storage_state.json."""
        await self.start()
        assert self._page is not None

        await self.goto("https://www.instagram.com/accounts/login/")
        if await self.is_logged_in():
            await self.save_session()
            return True, "Already logged in"

        try:
            user_input = self._page.locator(
                'input[name="username"], input[name="email"], input[aria-label*="username" i]'
            ).first
            pass_input = self._page.locator(
                'input[name="password"], input[name="pass"], input[type="password"]'
            ).first

            await user_input.wait_for(state="visible", timeout=10000)
            await user_input.click()
            await user_input.fill("")
            await self._page.keyboard.type(username, delay=random.randint(35, 75))
            await asyncio.sleep(random.uniform(0.4, 0.9))

            await pass_input.click()
            await pass_input.fill("")
            await self._page.keyboard.type(password, delay=random.randint(35, 75))
            await asyncio.sleep(random.uniform(0.5, 1.0))

            submit_btn = self._page.locator('button[type="submit"], div[role="button"]:has-text("Log in")').first
            if await submit_btn.is_visible(timeout=2000):
                await submit_btn.click()
            else:
                await self._page.keyboard.press("Enter")

            # Wait for login navigation & dismiss post-login prompts
            for _ in range(10):
                await asyncio.sleep(1.2)
                await self.dismiss_popups()
                if await self.is_logged_in():
                    await self.save_session()
                    return True, "Logged into Instagram and saved session!"

                url = self._page.url.lower()
                if any(k in url for k in ("challenge", "two_factor", "checkpoint", "suspended")):
                    return (
                        False,
                        f"Instagram requires manual verification ({self._page.url}). "
                        "Complete it in the 'Remote IG Login' modal and click Save Session.",
                    )

            # Check for visible error alert text
            err_el = self._page.locator('#slfErrorAlert, [role="alert"]').first
            if await err_el.is_visible(timeout=800):
                err_txt = (await err_el.inner_text()).strip()
                if err_txt:
                    return False, f"Instagram login message: {err_txt}"

            # Final check after navigating to home
            await self.goto("https://www.instagram.com/")
            if await self.is_logged_in():
                await self.save_session()
                return True, "Logged into Instagram and saved session!"

            return (
                False,
                "Login submitted but feed did not load yet (possible checkpoint or CAPTCHA). "
                "Check the live viewport or use 'Remote IG Login'.",
            )
        except Exception as exc:
            return False, f"Auto-login error: {exc}"

    async def screenshot_bytes(self, quality: int = 72) -> bytes:
        await self.start()
        assert self._page is not None
        return await self._page.screenshot(type="jpeg", quality=quality, full_page=False)

    # --- Interactive Remote Login Controls (for single-port Render UI) ---
    async def click_at(self, x: float, y: float) -> None:
        await self.start()
        assert self._page is not None
        await self._page.mouse.click(x, y)
        await asyncio.sleep(0.4)

    async def type_text(self, text: str) -> None:
        await self.start()
        assert self._page is not None
        await self._page.keyboard.type(text, delay=35)

    async def press_key(self, key: str) -> None:
        await self.start()
        assert self._page is not None
        await self._page.keyboard.press(key)
        await asyncio.sleep(0.4)

    # --- Feed Extraction & Scrolling ---
    async def inspect_visible_post(self) -> dict[str, Any]:
        """Extract metadata from the most prominent visible <article> in the viewport."""
        assert self._page is not None
        info = await self._page.evaluate(
            """
            () => {
                const articles = Array.from(document.querySelectorAll('article'));
                let best = null;
                let bestScore = -1;
                const vh = window.innerHeight;
                for (let i = 0; i < articles.length; i++) {
                    const rect = articles[i].getBoundingClientRect();
                    const visibleTop = Math.max(0, rect.top);
                    const visibleBottom = Math.min(vh, rect.bottom);
                    const visibleHeight = Math.max(0, visibleBottom - visibleTop);
                    if (visibleHeight > bestScore) {
                        bestScore = visibleHeight;
                        best = { el: articles[i], index: i };
                    }
                }
                if (!best) {
                    return { found: false, index: -1, author: '', caption: document.body.innerText.slice(0, 400) };
                }
                const el = best.el;
                // Author handle usually lives in the header link
                let author = '';
                const headerLinks = el.querySelectorAll('header a[href^="/"]');
                for (const a of headerLinks) {
                    const txt = (a.innerText || '').trim();
                    if (txt && !txt.includes(' ')) {
                        author = txt.replace(/^@/, '');
                        break;
                    }
                }
                if (!author) {
                    const anyLink = el.querySelector('a[href^="/"]');
                    if (anyLink) {
                        author = (anyLink.getAttribute('href') || '').replaceAll('/', '');
                    }
                }
                const rawText = (el.innerText || '').trim();
                const caption = rawText.replace(/\\s+/g, ' ').slice(0, 650);
                return { found: true, index: best.index, author, caption };
            }
            """
        )
        return info

    async def scroll_next(self) -> None:
        """Human-like smooth scroll down to the next post."""
        assert self._page is not None
        total = random.randint(620, 880)
        steps = random.randint(5, 9)
        chunk = total / steps
        for _ in range(steps):
            await self._page.mouse.wheel(0, chunk + random.uniform(-25, 25))
            await asyncio.sleep(random.uniform(0.08, 0.2))
        await asyncio.sleep(random.uniform(1.0, 2.2))

    async def like_visible_post(self, article_index: int) -> tuple[bool, str]:
        assert self._page is not None
        try:
            article = self._page.locator("article").nth(max(0, article_index))
            unlike_btn = article.locator('svg[aria-label="Unlike"]').first
            if await unlike_btn.is_visible(timeout=500):
                return False, "Already liked"
            like_svg = article.locator('svg[aria-label="Like"]').first
            if await like_svg.is_visible(timeout=1500):
                await like_svg.click()
                await asyncio.sleep(random.uniform(0.5, 1.1))
                return True, "Liked post"
            return False, "Like button not found"
        except Exception as exc:
            return False, f"Like failed: {exc}"

    async def comment_on_visible_post(
        self, article_index: int, comment_text: str
    ) -> tuple[bool, str]:
        assert self._page is not None
        try:
            article = self._page.locator("article").nth(max(0, article_index))
            box = article.locator('textarea[aria-label*="comment" i], textarea[placeholder*="comment" i]').first
            if not await box.is_visible(timeout=1500):
                # Try clicking comment icon to reveal input
                comment_icon = article.locator('svg[aria-label="Comment"]').first
                if await comment_icon.is_visible(timeout=1000):
                    await comment_icon.click()
                    await asyncio.sleep(1.0)
                    box = self._page.locator(
                        'textarea[aria-label*="comment" i], textarea[placeholder*="comment" i]'
                    ).first
            if not await box.is_visible(timeout=2000):
                return False, "Comment input not found"
            await box.click()
            await asyncio.sleep(0.3)
            await self._page.keyboard.type(comment_text, delay=random.randint(35, 75))
            await asyncio.sleep(0.5)
            await self._page.keyboard.press("Enter")
            await asyncio.sleep(1.5)
            return True, f"Posted comment: {comment_text}"
        except Exception as exc:
            return False, f"Comment failed: {exc}"

    async def publish_post(self, image_path: Path, caption: str) -> tuple[bool, str]:
        """Upload a generated image card and caption via Instagram Web's Create flow."""
        assert self._page is not None
        try:
            if "instagram.com" not in self._page.url:
                await self.goto("https://www.instagram.com/")

            create_btn = self._page.locator(
                'svg[aria-label="New post"], a:has(svg[aria-label="New post"])'
            ).first
            if not await create_btn.is_visible(timeout=4000):
                return False, "Create ('New post') button not found — are you logged in?"
            await create_btn.click()
            await asyncio.sleep(1.2)

            # Some IG layouts show a sub-menu ("Post") after clicking Create
            post_menu = self._page.get_by_role("link", name="Post").first
            try:
                if await post_menu.is_visible(timeout=1000):
                    await post_menu.click()
                    await asyncio.sleep(0.8)
            except Exception:
                pass

            file_input = self._page.locator('input[type="file"]').first
            await file_input.set_input_files(str(image_path))
            await asyncio.sleep(2.0)

            # Click Next (Crop -> Filter) and Next (Filter -> Caption)
            for _ in range(2):
                next_btn = self._page.get_by_role("button", name="Next").first
                if await next_btn.is_visible(timeout=4000):
                    await next_btn.click()
                    await asyncio.sleep(1.5)

            # Fill caption
            caption_box = self._page.locator(
                'div[aria-label*="caption" i][contenteditable="true"], textarea[aria-label*="caption" i]'
            ).first
            if await caption_box.is_visible(timeout=3000):
                await caption_box.click()
                await asyncio.sleep(0.4)
                await self._page.keyboard.type(caption, delay=20)
                await asyncio.sleep(0.8)

            share_btn = self._page.get_by_role("button", name="Share").first
            if not await share_btn.is_visible(timeout=4000):
                return False, "Share button not found"
            await share_btn.click()
            await asyncio.sleep(5.0)
            await self.save_session()
            return True, "Published post to Instagram!"
        except Exception as exc:
            return False, f"Publish failed: {exc}"
