from __future__ import annotations

import asyncio
import base64
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.browser import InstagramBrowser
from app.config import PERSONAS, SCREENSHOTS_DIR, get_api_key, get_instagram_credentials
from app.llm import LLMClient
from app.memory import MemoryStore
from app.post_maker import render_dispatch_card

SIMULATED_FEED = [
    {
        "author": "sourdough_at_3am",
        "caption": "Day 47 of feeding my starter named Bartholomew. He is thriving. #sourdough #baking",
    },
    {
        "author": "minimalist_desk_daily",
        "caption": "Just switched to a $400 split mechanical keyboard and my productivity increased by 0.2%.",
    },
    {
        "author": "unhinged_cat_memes",
        "caption": "Me pretending to work while my single remaining braincell plays Wii Sports music on loop.",
    },
    {
        "author": "grindset_bro_99",
        "caption": "I wake up at 3:45am, plunge into liquid nitrogen, and journal about synergy. What's your excuse?",
    },
    {
        "author": "tokyo_neon_frames",
        "caption": "Rainy Shibuya alleyways at midnight on 35mm film. No edits.",
    },
    {
        "author": "ai_startup_parody",
        "caption": "We raised $14M seed to put an LLM inside a toaster. It now critiques your bread choices.",
    },
    {
        "author": "streetfood_chaos",
        "caption": "Watching this vendor flip 12 dumplings at once while maintaining aggressive eye contact.",
    },
    {
        "author": "retro_synth_club",
        "caption": "POV: It's 2012, you have zero responsibilities, and this synth loop is playing in the rain.",
    },
]


@dataclass
class RunConfig:
    provider: str = "openrouter"
    model: str | None = None
    api_key_override: str | None = None
    persona_id: str = "cynical_meme_critic"
    max_posts: int = 8
    dry_run: bool = True
    auto_post_after: bool = True
    feed_mode: str = "instagram"  # "instagram" or "simulated"
    min_dwell: int = 3
    max_dwell: int = 8


class DoomscrollAgent:
    """Orchestrates the agentic doomscrolling loop, memory, post generation, and live telemetry."""

    def __init__(self, browser: InstagramBrowser, memory: MemoryStore) -> None:
        self.browser = browser
        self.memory = memory
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.state: dict[str, Any] = {
            "running": False,
            "session_id": None,
            "dopamine": 50,
            "posts_seen": 0,
            "likes": 0,
            "comments": 0,
            "status_text": "Idle — waiting for orders",
            "last_screenshot_b64": None,
            "dry_run": True,
            "persona": "cynical_meme_critic",
        }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {
            "type": event_type,
            "ts": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start_session(self, cfg: RunConfig) -> int:
        if self.is_running:
            raise RuntimeError("A doomscroll session is already running.")

        api_key = get_api_key(cfg.provider, cfg.api_key_override)
        llm = LLMClient(provider=cfg.provider, api_key=api_key, model=cfg.model)
        persona = PERSONAS.get(cfg.persona_id, PERSONAS["cynical_meme_critic"])

        session_id = self.memory.create_session(
            provider=cfg.provider,
            model=llm.model,
            persona=persona.id,
            dry_run=cfg.dry_run,
        )
        self._stop_event.clear()
        self.state.update(
            {
                "running": True,
                "session_id": session_id,
                "dopamine": int(self.memory.get_kv("last_dopamine", "50") or "50"),
                "posts_seen": 0,
                "likes": 0,
                "comments": 0,
                "status_text": f"Booting {persona.name} ({llm.provider})...",
                "dry_run": cfg.dry_run,
                "persona": persona.id,
            }
        )
        self._task = asyncio.create_task(self._run_loop(session_id, cfg, llm, persona))
        return session_id

    async def stop_session(self) -> None:
        self._stop_event.set()
        self.state["status_text"] = "Stopping session..."
        await self._emit("status", {"text": "Stop requested by Sherlock..."})

    async def _run_loop(
        self, session_id: int, cfg: RunConfig, llm: LLMClient, persona: Any
    ) -> None:
        dopamine = self.state["dopamine"]
        posts_seen = 0
        likes_count = 0
        comments_count = 0
        status = "completed"
        summary_text = ""

        try:
            await self._emit(
                "session_start",
                {
                    "session_id": session_id,
                    "persona": persona.name,
                    "provider": cfg.provider,
                    "model": llm.model,
                    "dry_run": cfg.dry_run,
                    "feed_mode": cfg.feed_mode,
                    "dopamine": dopamine,
                },
            )

            if cfg.feed_mode == "instagram":
                self.state["status_text"] = "Opening Instagram feed..."
                await self._emit("status", {"text": self.state["status_text"]})
                await self.browser.goto("https://www.instagram.com/")
                logged_in = await self.browser.is_logged_in()

                if not logged_in:
                    ig_user, ig_pass = get_instagram_credentials()
                    if ig_user and ig_pass:
                        self.state["status_text"] = f"Auto-logging into Instagram as @{ig_user}..."
                        await self._emit("status", {"text": self.state["status_text"]})
                        ok, login_msg = await self.browser.auto_login(ig_user, ig_pass)
                        if ok:
                            await self._emit("status", {"text": login_msg})
                            await self.browser.goto("https://www.instagram.com/")
                            logged_in = True
                        else:
                            shot = await self.browser.screenshot_bytes()
                            self.state["last_screenshot_b64"] = base64.b64encode(shot).decode("ascii")
                            await self._emit(
                                "error",
                                {
                                    "text": login_msg,
                                    "screenshot_b64": self.state["last_screenshot_b64"],
                                },
                            )
                            status = "needs_login"
                            return

                if not logged_in:
                    shot = await self.browser.screenshot_bytes()
                    self.state["last_screenshot_b64"] = base64.b64encode(shot).decode("ascii")
                    await self._emit(
                        "error",
                        {
                            "text": (
                                "Instagram is not logged in yet! Add INSTAGRAM_USERNAME / INSTAGRAM_PASSWORD "
                                "to .env or open the 'Remote Login' panel in the dashboard."
                            ),
                            "screenshot_b64": self.state["last_screenshot_b64"],
                        },
                    )
                    status = "needs_login"
                    return

            sim_pool = list(SIMULATED_FEED)
            random.shuffle(sim_pool)

            for step in range(1, cfg.max_posts + 1):
                if self._stop_event.is_set():
                    status = "stopped"
                    break

                self.state["status_text"] = f"Scrolling post {step}/{cfg.max_posts}..."
                await self._emit("status", {"text": self.state["status_text"]})

                screenshot_bytes: bytes | None = None
                screenshot_file: str | None = None
                article_index = 0

                if cfg.feed_mode == "instagram":
                    info = await self.browser.inspect_visible_post()
                    author = info.get("author") or "instagram_user"
                    caption = info.get("caption") or ""
                    article_index = int(info.get("index", 0))
                    screenshot_bytes = await self.browser.screenshot_bytes(quality=68)
                    shot_name = f"s{session_id}_p{step}.jpg"
                    (SCREENSHOTS_DIR / shot_name).write_bytes(screenshot_bytes)
                    screenshot_file = shot_name
                    self.state["last_screenshot_b64"] = base64.b64encode(screenshot_bytes).decode(
                        "ascii"
                    )
                else:
                    sample = sim_pool[(step - 1) % len(sim_pool)]
                    author = sample["author"]
                    caption = sample["caption"]

                memory_brief = self.memory.build_memory_brief()
                decision = await llm.evaluate_post(
                    persona=persona,
                    memory_brief=memory_brief,
                    dopamine=dopamine,
                    author=author,
                    caption=caption,
                    screenshot_bytes=screenshot_bytes,
                )

                dopamine = max(5, min(100, dopamine + decision["dopamine_delta"]))
                action = decision["action"]
                comment_text = decision["comment_text"]
                action_note = ""

                if action in ("like", "like_and_comment"):
                    likes_count += 1
                    if not cfg.dry_run and cfg.feed_mode == "instagram":
                        _, action_note = await self.browser.like_visible_post(article_index)
                    else:
                        action_note = "[DRY RUN] Would like post"

                if action in ("comment", "like_and_comment") and comment_text:
                    comments_count += 1
                    if not cfg.dry_run and cfg.feed_mode == "instagram":
                        _, c_note = await self.browser.comment_on_visible_post(
                            article_index, comment_text
                        )
                        action_note = f"{action_note}; {c_note}".strip("; ")
                    else:
                        action_note = f"{action_note}; [DRY RUN] Would comment: {comment_text}".strip(
                            "; "
                        )

                posts_seen += 1
                self.state.update(
                    {
                        "dopamine": dopamine,
                        "posts_seen": posts_seen,
                        "likes": likes_count,
                        "comments": comments_count,
                    }
                )
                self.memory.set_kv("last_dopamine", str(dopamine))

                self.memory.log_scroll_event(
                    session_id=session_id,
                    author=author,
                    caption=caption,
                    visual_summary=decision["visual_summary"],
                    thought=decision["thought"],
                    action=action,
                    comment_text=comment_text or None,
                    dopamine_after=dopamine,
                    interest_score=decision["interest_score"],
                    topics=decision["topics"],
                    screenshot_file=screenshot_file,
                    dry_run=cfg.dry_run,
                )

                await self._emit(
                    "scroll_event",
                    {
                        "step": step,
                        "max_posts": cfg.max_posts,
                        "author": author,
                        "visual_summary": decision["visual_summary"],
                        "thought": decision["thought"],
                        "action": action,
                        "action_note": action_note,
                        "comment_text": comment_text,
                        "interest_score": decision["interest_score"],
                        "dopamine": dopamine,
                        "topics": decision["topics"],
                        "screenshot_b64": self.state["last_screenshot_b64"]
                        if cfg.feed_mode == "instagram"
                        else None,
                    },
                )

                if step < cfg.max_posts and not self._stop_event.is_set():
                    dwell = random.uniform(
                        max(1, cfg.min_dwell), max(cfg.min_dwell + 1, cfg.max_dwell)
                    )
                    # Higher interest = lingers slightly longer
                    dwell += (decision["interest_score"] - 5) * 0.35
                    await asyncio.sleep(max(1.5, dwell))
                    if cfg.feed_mode == "instagram":
                        await self.browser.scroll_next()

            # End-of-session: synthesize and generate an Instagram post talking about what it scrolled
            if cfg.auto_post_after and posts_seen > 0:
                self.state["status_text"] = "Synthesizing Instagram dispatch post..."
                await self._emit("status", {"text": self.state["status_text"]})
                events = self.memory.session_events(session_id)
                post_data = await llm.synthesize_dispatch_post(
                    persona=persona,
                    session_events=events,
                    memory_brief=self.memory.build_memory_brief(),
                    final_dopamine=dopamine,
                )
                img_path = render_dispatch_card(
                    headline=post_data["headline"],
                    body_text=post_data["body_text"],
                    mood_label=post_data["mood_label"],
                    persona_name=persona.name,
                    accent_hex=persona.card_accent,
                    dopamine=dopamine,
                    posts_seen=posts_seen,
                    session_id=session_id,
                )
                published = False
                publish_note = "Saved to gallery (Dry Run — click Publish when ready)"
                if not cfg.dry_run and cfg.feed_mode == "instagram":
                    published, publish_note = await self.browser.publish_post(
                        img_path, post_data["caption"]
                    )

                post_id = self.memory.save_generated_post(
                    session_id=session_id,
                    headline=post_data["headline"],
                    body_text=post_data["body_text"],
                    caption=post_data["caption"],
                    image_file=img_path.name,
                    published=published,
                    persona=persona.id,
                )
                summary_text = post_data["headline"]
                await self._emit(
                    "post_generated",
                    {
                        "post_id": post_id,
                        "headline": post_data["headline"],
                        "body_text": post_data["body_text"],
                        "caption": post_data["caption"],
                        "image_url": f"/media/posts/{img_path.name}",
                        "published": published,
                        "publish_note": publish_note,
                    },
                )

            if cfg.feed_mode == "instagram":
                await self.browser.save_session()

        except Exception as exc:
            status = "error"
            summary_text = str(exc)
            await self._emit("error", {"text": f"Session error: {exc}"})
        finally:
            self.memory.finish_session(
                session_id=session_id,
                status=status,
                posts_seen=posts_seen,
                likes_count=likes_count,
                comments_count=comments_count,
                final_dopamine=dopamine,
                summary=summary_text,
            )
            self.state["running"] = False
            self.state["status_text"] = f"Finished ({status}) — ready when you are"
            await self._emit(
                "session_end",
                {
                    "session_id": session_id,
                    "status": status,
                    "posts_seen": posts_seen,
                    "likes": likes_count,
                    "comments": comments_count,
                    "dopamine": dopamine,
                },
            )
