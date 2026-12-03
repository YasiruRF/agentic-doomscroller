from __future__ import annotations

import asyncio
import io
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from PIL import Image

from app.browser import InstagramBrowser
from app import buzz, preferences, tuning
from app.config import (
    PERSONAS,
    SCREENSHOTS_DIR,
    get_api_key,
    get_brainrot_min,
    get_instagram_credentials,
)
from app.llm import LLMClient
from app.memory import MemoryStore
from app.post_maker import render_dispatch_card

FRAME_COUNT = int(os.getenv("FRAME_COUNT", "1"))  # local eyes decide from one frame (fast)
FRAME_GAP = 0.7  # seconds between captured frames
NOT_FUN_THOUGHTS = (
    "zero fun detected. next.",
    "this is just content. disgusting. swiping.",
    "no laughs, no business. next.",
    "normal reel. my neurons remain intact. next.",
    "insufficiently unhinged. swiping.",
)


LIKE_THOUGHTS = ("fine. that one gets a like.", "okay, respect.", "approved. reluctantly.", "this is acceptable content.")
MEH_THOUGHTS = ("almost. not quite.", "watched it. no notes. no like.", "close, but no.")


def judge(prefs: dict[str, Any], caption: str, audio: str, scene: str, eyes_score: int) -> dict[str, Any]:
    """Keyword/emoji buzz score + the user's topics (app/preferences.py). The vision model's own
    brainrot score only counts if BRAINROT_MIN_SCORE is lowered (it is noisy on small models)."""
    points, terms = buzz.score(caption, audio, scene, prefs.get("term_weights"))
    hits = buzz.match_topics(prefs["topics"], caption, audio, scene)
    points = round(points + sum(p for _, p in hits), 1)
    topics = [prefs["topics"][n] for n, _ in hits]
    names = [n for n, _ in hits]
    note = f"buzz {points:g}" + (f": {', '.join((names + terms)[:4])}" if names or terms else "")
    return {
        "points": points, "terms": terms[:6], "topics": names, "note": note,
        "engage": points >= prefs["engage_min"] or bool(names) or eyes_score >= get_brainrot_min(),
        "like": points >= prefs["like_min"] or any(t.get("like") for t in topics),
        "comment": any(t.get("comment") for t in topics),
        "save": any(t.get("save") for t in topics),
    }


def skip_decision(base: dict[str, Any], prefs: dict[str, Any]) -> dict[str, Any]:
    lo, hi = prefs["watch_skip"]
    return {
        **base,
        "thought": random.choice(NOT_FUN_THOUGHTS),
        "action": "skip", "comment_text": "", "like": False, "save": False,
        "watch_seconds": random.randint(lo, hi), "dopamine_delta": -1,
    }


REEL_TIMEOUT = float(os.getenv("REEL_TIMEOUT", "30"))  # max seconds on one reel before swiping


def _shrink(jpeg: bytes, max_h: int = int(os.getenv("FRAME_HEIGHT", "512"))) -> bytes:
    """Downscale frames so the vision model stays fast (fewer image tiles/tokens)."""
    im = Image.open(io.BytesIO(jpeg))
    if im.height > max_h:
        im = im.resize((int(im.width * max_h / im.height), max_h))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=75)
    return buf.getvalue()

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


class DoomscrollAgent:
    """Orchestrates the agentic doomscrolling loop, memory, post generation, and live telemetry."""

    def __init__(self, browser: InstagramBrowser, memory: MemoryStore) -> None:
        self.browser = browser
        self.memory = memory
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._ai_control = asyncio.Event()
        self._ai_control.set()
        self.state: dict[str, Any] = {
            "running": False,
            "session_id": None,
            "dopamine": 50,
            "posts_seen": 0,
            "likes": 0,
            "comments": 0,
            "status_text": "Idle — waiting for orders",
            "control": "ai",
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

    # --- Control handoff between the AI and the human in the live view ---
    @property
    def human_in_control(self) -> bool:
        return not self._ai_control.is_set()

    async def set_control(self, who: str) -> None:
        if who == "human":
            self._ai_control.clear()
        else:
            self._ai_control.set()
        self.state["control"] = "human" if self.human_in_control else "ai"
        await self._emit("control", {"control": self.state["control"]})

    async def _wait_if_paused(self) -> None:
        while self.human_in_control and not self._stop_event.is_set():
            await asyncio.sleep(0.3)

    async def _sleep(self, seconds: float) -> None:
        end = asyncio.get_running_loop().time() + seconds
        while not self._stop_event.is_set():
            left = end - asyncio.get_running_loop().time()
            if left <= 0:
                return
            await asyncio.sleep(min(0.3, left))

    async def _set_status(self, text: str) -> None:
        self.state["status_text"] = text
        await self._emit("status", {"text": text})

    async def _ensure_logged_in(self) -> bool:
        await self._set_status("Opening Instagram...")
        await self.browser.goto("https://www.instagram.com/")
        if await self.browser.is_logged_in():
            return True
        ig_user, ig_pass = get_instagram_credentials()
        if ig_user and ig_pass:
            await self._set_status(f"Trying auto-login as @{ig_user}...")
            ok, msg = await self.browser.auto_login(ig_user, ig_pass)
            await self._emit("status", {"text": msg})
            if ok:
                return True
        # Hand the browser to the human and wait for them to log in via the live view
        await self.set_control("human")
        await self._emit(
            "needs_login",
            {"text": "Log into Instagram in the live view. The agent resumes automatically."},
        )
        await self._set_status("Waiting for you to log in (live view)...")
        deadline = asyncio.get_running_loop().time() + 600
        while not self._stop_event.is_set() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(3)
            if await self.browser.is_logged_in():
                await self.set_control("ai")
                await self._set_status("Logged in — taking over.")
                return True
        await self.set_control("ai")
        if not self._stop_event.is_set():
            await self._emit("error", {"text": "Timed out waiting for Instagram login."})
        return False

    async def _act(self, decision: dict[str, Any], live: bool, notes: list[str]) -> None:
        """Like / comment / save via the visible cursor (or just note it in dry run)."""
        action = decision["action"]
        if action in ("like", "like_and_comment"):
            notes.append((await self.browser.like_current())[1] if live else "[DRY RUN] Would like")
        if action in ("comment", "like_and_comment") and decision["comment_text"]:
            text = decision["comment_text"]
            notes.append((await self.browser.comment_current(text))[1] if live else f"[DRY RUN] Would comment: {text}")
        if decision.get("save"):
            notes.append((await self.browser.save_current())[1] if live else "[DRY RUN] Would save")

    async def _reel_two_stage(
        self, llm: LLMClient, persona: Any, frames: list[bytes], author: str, caption: str, audio: str,
        dopamine: int, live: bool, notes: list[str], watch_start: float, deadline: float,
        comment_ok: bool = True, force_comment: bool = False,
    ) -> dict[str, Any]:
        """Local mode. Eyes (SmolVLM2) + preferences decide like / save / comment. If it comments, the
        reel is held: the comment box opens while the brain (qwen) writes only the comment text, then it
        posts and swipes. Raises TimeoutError past the deadline."""
        loop = asyncio.get_running_loop()
        prefs = preferences.load()
        await self._set_status("Eyes: looking...")
        eyes = await asyncio.wait_for(
            llm.eyes_classify(frames, caption, audio, {n: t.get("label", n) for n, t in prefs["topics"].items()}),
            timeout=max(1.0, deadline - loop.time()),
        )
        # Topics: the model's pick + keywords in caption/audio/its own description (+ "funny" from buzz)
        j = judge(prefs, caption, audio, eyes["visual_summary"], 0)
        matched = list(dict.fromkeys(([eyes["category"]] if eyes["category"] != "none" else []) + j["topics"]))
        if "funny" in prefs["topics"] and "funny" not in matched and j["points"] >= prefs["engage_min"]:
            matched.append("funny")
        j["topics"] = matched
        rules = [prefs["topics"][m] for m in matched]
        like = any(r.get("like") for r in rules)
        save = any(r.get("save") for r in rules)
        # Comments need two independent witnesses: the eyes' pick AND caption/audio keywords (not the
        # eyes' own description). Small vision models mislabel, and a wrong comment is public.
        heard = {n for n, _ in buzz.match_topics(prefs["topics"], caption, audio, "")}
        agreed = [m for m in matched if m == eyes["category"] and m in heard]
        want_comment = force_comment or (comment_ok and any(prefs["topics"][m].get("comment") for m in agreed))
        notes.append(f"saw: {eyes['category']}; topics: {', '.join(matched) or 'none'}; {j['note']}")
        if comment_ok and not agreed and any(r.get("comment") for r in rules):
            notes.append("no comment: eyes and caption disagree")
        if force_comment:
            notes.append("comment quota")
        eyes.update({
            "interest_score": 8 if matched else 3, "brainrot_score": 0, "like": like, "save": save,
            "comment_worthy": want_comment, "dopamine_delta": 6 if matched else -1,
            "watch_seconds": prefs["watch_engaged_max"] if matched else prefs["watch_skip"][1],
        })
        if not (like or save or want_comment):
            decision = skip_decision(eyes, prefs)
            await self._sleep(max(0.0, min(deadline, watch_start + decision["watch_seconds"]) - loop.time()))
            return {**decision, "buzz": j}
        await self._act({"action": "like" if like else "skip", "comment_text": "", "save": save}, live, notes)

        comment = ""
        if want_comment:
            await self._set_status("Holding reel: writing a comment...")
            writer = asyncio.create_task(
                llm.write_comment(persona, author, caption, eyes["visual_summary"], ", ".join(j["topics"]))
            )
            panel_open = False
            if live:  # open the comment box while the text is being written
                panel_open, note = await self.browser.open_comments()
                if not panel_open:
                    notes.append(note)
            try:  # leave ~6s for a fallback and for typing
                comment = await asyncio.wait_for(asyncio.shield(writer), timeout=max(0.1, deadline - 6 - loop.time()))
            except Exception:
                writer.cancel()
            if not comment:
                try:
                    comment = await asyncio.wait_for(llm.quick_comment(persona, eyes["visual_summary"], caption), 5)
                    notes.append("quick comment (brain too slow)")
                except Exception:
                    comment = ""
            if comment and live:
                ok, note = await (self.browser.post_comment(comment) if panel_open else self.browser.comment_current(comment))
                notes.append(note)
                comment = comment if ok else ""
            elif comment:
                notes.append(f"[DRY RUN] Would comment: {comment}")
            elif panel_open:
                await self.browser.close_comments()
        else:  # engaged but no comment: watch a bit (capped) and move on
            watch = min(eyes["watch_seconds"], prefs["watch_engaged_max"]) + random.uniform(-0.5, 1.0)
            await self._sleep(max(0.0, min(deadline, watch_start + watch) - loop.time()))

        action = {(True, True): "like_and_comment", (True, False): "like",
                  (False, True): "comment", (False, False): "skip"}[(like, bool(comment))]
        thought = comment or random.choice(LIKE_THOUGHTS if like else MEH_THOUGHTS)
        if j["topics"] and not comment:
            thought = f"{', '.join(j['topics'])}. {thought}"
        return {**eyes, "like": like, "save": save, "action": action, "comment_text": comment,
                "thought": thought, "buzz": j}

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
        self._ai_control.set()
        self.state.update(
            {
                "running": True,
                "session_id": session_id,
                "dopamine": 50,  # every session starts in a neutral mood
                "posts_seen": 0,
                "likes": 0,
                "comments": 0,
                "status_text": f"Booting {persona.name} ({llm.provider})...",
                "dry_run": cfg.dry_run,
                "persona": persona.id,
                "control": "ai",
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

            # Load local models in the background while the browser opens Instagram
            async def _warm() -> None:
                await llm.warmup()
                await llm.prime_brain(persona)  # cache the persona prompt in the brain's KV cache

            warm = asyncio.create_task(_warm())
            if cfg.feed_mode == "instagram":
                if not await self._ensure_logged_in():
                    status = "needs_login" if not self._stop_event.is_set() else "stopped"
                    return
                await self._set_status("Heading to Reels...")
                await self.browser.open_reels()
            if not warm.done():
                await self._set_status("Loading models...")
            try:
                await warm
            except Exception as exc:
                await self._emit("status", {"text": f"Model warm-up failed: {exc}"})

            sim_pool = list(SIMULATED_FEED)
            random.shuffle(sim_pool)
            prev_id = ""
            recent: list[str] = []  # short-term memory for callbacks within this session
            last_comment_step = -999

            for step in range(1, cfg.max_posts + 1):
                await self._wait_if_paused()
                if self._stop_event.is_set():
                    status = "stopped"
                    break

                await self._set_status(f"Watching reel {step}/{cfg.max_posts}...")
                frames: list[bytes] = []
                screenshot_file: str | None = None
                audio = ""
                video_box = None
                watch_start = asyncio.get_running_loop().time()

                if cfg.feed_mode == "instagram":
                    await asyncio.sleep(random.uniform(0.3, 0.5))  # let it start playing
                    info = await self.browser.current_reel()
                    author = info.get("author") or "instagram_user"
                    caption = info.get("caption") or ""
                    audio = info.get("audio") or ""
                    video_box = info.get("video")
                    prev_id = info.get("id") or ""
                    # "Watch" the clip: FRAME_COUNT frames ~1s apart, cropped to the video
                    for i in range(FRAME_COUNT):
                        if i:
                            await asyncio.sleep(FRAME_GAP)
                        shot = await self.browser.screenshot_bytes(quality=80, clip=video_box)
                        frames.append(_shrink(shot))
                    shot_name = f"s{session_id}_p{step}.jpg"
                    (SCREENSHOTS_DIR / shot_name).write_bytes(frames[len(frames) // 2])
                    screenshot_file = shot_name
                else:
                    sample = sim_pool[(step - 1) % len(sim_pool)]
                    author = sample["author"]
                    caption = sample["caption"]

                loop = asyncio.get_running_loop()
                deadline = watch_start + REEL_TIMEOUT  # hard cap: never hang on one reel
                live = not cfg.dry_run and cfg.feed_mode == "instagram"
                notes: list[str] = []
                try:
                    if llm.brain_model:
                        prefs = preferences.load()
                        reels_left = cfg.max_posts - step + 1
                        needed = max(0, prefs["min_comments"] - comments_count)
                        decision = await self._reel_two_stage(
                            llm, persona, frames, author, caption, audio, dopamine,
                            live, notes, watch_start, deadline,
                            comment_ok=comments_count < prefs["max_comments"]
                            and step - last_comment_step >= prefs["comment_gap"],
                            force_comment=needed > 0 and reels_left <= needed + 1,
                        )
                    else:
                        await self._set_status(f"Reel {step}: thinking...")
                        decision = await asyncio.wait_for(
                            llm.evaluate_post(
                                persona=persona,
                                memory_brief=self.memory.build_memory_brief(),
                                dopamine=dopamine,
                                author=author,
                                caption=caption,
                                frames=frames,
                                audio=audio,
                                recent=recent,
                                reel_id=prev_id if cfg.feed_mode == "instagram" else "",
                            ),
                            timeout=max(1.0, deadline - loop.time()),
                        )
                        prefs = preferences.load()
                        j = judge(prefs, caption, audio, decision.get("visual_summary", ""),
                                  decision.get("brainrot_score", 0))
                        notes.append(j["note"])
                        decision["buzz"] = j
                        if getattr(persona, "buzz_only", False) and not j["engage"]:
                            decision = skip_decision(decision, prefs)
                        elif j["like"] and decision["action"] in ("skip", "comment"):
                            decision["action"] = "like" if decision["action"] == "skip" else "like_and_comment"
                        await self._act(decision, live, notes)
                        watch_end = min(deadline, watch_start + decision["watch_seconds"] + random.uniform(-0.8, 1.2))
                        await self._sleep(max(0.0, watch_end - loop.time()))
                except asyncio.TimeoutError:
                    decision = {
                        "visual_summary": caption[:160] or "Reel",
                        "thought": f"(took longer than {REEL_TIMEOUT:.0f}s to decide, swiped)",
                        "interest_score": 3, "dopamine_delta": -2, "action": "skip", "comment_text": "",
                        "watch_seconds": 0, "save": False, "topics": ["reels"],
                    }
                    notes.append("Timed out")
                perf = llm.take_usage()
                recent.append(f"@{author}: {decision['visual_summary'][:140]} -> you thought: {decision['thought'][:140]}")
                # Mood: this reel's effect, plus a gentle pull back towards neutral (no getting stuck at 5)
                dopamine = max(5, min(100, round(dopamine + decision["dopamine_delta"] + (50 - dopamine) * 0.1)))
                action = decision["action"]
                comment_text = decision["comment_text"]
                if action in ("like", "like_and_comment"):
                    likes_count += 1
                if action in ("comment", "like_and_comment"):
                    comments_count += 1
                    last_comment_step = step
                reel_key = f"{session_id}-{step}"
                tuning.log_reel({
                    "key": reel_key, "session": session_id, "step": step, "author": author,
                    "caption": caption[:200], "scene": decision.get("visual_summary", "")[:300],
                    "buzz": (decision.get("buzz") or {}).get("points", 0),
                    "terms": (decision.get("buzz") or {}).get("terms", []),
                    "topics": (decision.get("buzz") or {}).get("topics", []),
                    "action": action, "save": bool(decision.get("save")), "comment": comment_text,
                    "mood": dopamine, "dry_run": cfg.dry_run, "seconds": perf.get("seconds", 0),
                })
                action_note = "; ".join(notes)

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
                        "watch_seconds": decision["watch_seconds"],
                        "perf": perf,
                        "reel_key": reel_key,
                        "dopamine": dopamine,
                        "topics": decision["topics"],
                    },
                )

                if step < cfg.max_posts and not self._stop_event.is_set():
                    await self._wait_if_paused()
                    if cfg.feed_mode == "instagram" and not self._stop_event.is_set():
                        await self.browser.next_reel(video_box, prev_id)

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
            self._ai_control.set()
            self.state["control"] = "ai"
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
