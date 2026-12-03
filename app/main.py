from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import preferences, tuning
from app.agent import DoomscrollAgent, RunConfig
from app.browser import InstagramBrowser
from app.config import PERSONAS, POSTS_DIR, PROVIDERS, SCREENSHOTS_DIR, get_instagram_credentials
from app.memory import MemoryStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

memory = MemoryStore()
browser = InstagramBrowser()
agent = DoomscrollAgent(browser=browser, memory=memory)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await browser.stop()


app = FastAPI(title="Agentic Doomscroller", lifespan=lifespan)

app.mount("/media/posts", StaticFiles(directory=str(POSTS_DIR)), name="posts")
app.mount("/media/screenshots", StaticFiles(directory=str(SCREENSHOTS_DIR)), name="screenshots")


class StartSessionRequest(BaseModel):
    provider: str = Field(default="openrouter")
    model: str | None = Field(default=None)
    api_key: str | None = Field(default=None)
    persona_id: str = Field(default="cynical_meme_critic")
    max_posts: int = Field(default=20, ge=1, le=200)
    dry_run: bool = Field(default=True)
    auto_post_after: bool = Field(default=True)
    feed_mode: str = Field(default="instagram")  # "instagram" | "simulated"


class UploadSessionRequest(BaseModel):
    storage_state_json: str


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "running": agent.is_running,
        "has_saved_session": browser.has_saved_session(),
    }


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    return {
        "providers": {
            k: {
                "name": v.name,
                "default_model": v.default_model,
                "suggested_models": list(v.suggested_models),
                "has_env_key": (not v.key_env) or bool(os.getenv(v.key_env, "").strip()),
            }
            for k, v in PROVIDERS.items()
        },
        "personas": [
            {
                "id": p.id,
                "name": p.name,
                "tagline": p.tagline,
                "accent": p.card_accent,
            }
            for p in PERSONAS.values()
        ],
        "has_saved_session": browser.has_saved_session(),
        "has_ig_credentials": all(get_instagram_credentials()),
        "state": agent.state,
    }


@app.post("/api/session/start")
async def start_session(req: StartSessionRequest) -> dict[str, Any]:
    try:
        session_id = await agent.start_session(
            RunConfig(
                provider=req.provider,
                model=req.model,
                api_key_override=req.api_key,
                persona_id=req.persona_id,
                max_posts=req.max_posts,
                dry_run=req.dry_run,
                auto_post_after=req.auto_post_after,
                feed_mode=req.feed_mode,
            )
        )
        return {"ok": True, "session_id": session_id}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/session/stop")
async def stop_session() -> dict[str, Any]:
    await agent.stop_session()
    return {"ok": True}


@app.get("/api/stream")
async def event_stream() -> StreamingResponse:
    queue = agent.subscribe()

    async def gen():
        try:
            # Send initial state snapshot
            yield f"data: {json.dumps({'type': 'state', 'state': agent.state})}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            agent.unsubscribe(queue)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/memory")
async def get_memory() -> dict[str, Any]:
    posts = memory.list_generated_posts(limit=20)
    for p in posts:
        p["image_url"] = f"/media/posts/{p['image_file']}"
    return {
        "stats": memory.stats(),
        "obsessions": memory.top_obsessions(limit=15),
        "recent_events": memory.recent_events(limit=25),
        "sessions": memory.list_sessions(limit=15),
        "generated_posts": posts,
    }


@app.post("/api/posts/{post_id}/publish")
async def publish_generated_post(post_id: int) -> dict[str, Any]:
    if agent.is_running:
        raise HTTPException(status_code=409, detail="Stop the active scroll session first.")
    post = memory.get_generated_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Generated post not found.")
    img_path = POSTS_DIR / post["image_file"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk.")
    await browser.start()
    ok, msg = await browser.publish_post(img_path, post["caption"])
    if ok:
        memory.mark_post_published(post_id)
    return {"ok": ok, "message": msg}


# --- Live browser: launch, auto-login, control handoff, viewport stream ---
@app.post("/api/browser/open")
async def browser_open() -> dict[str, Any]:
    if not agent.is_running:
        await browser.goto("https://www.instagram.com/")
    return {"ok": True, "logged_in": await browser.is_logged_in()}


@app.post("/api/browser/auto-login")
async def browser_auto_login() -> dict[str, Any]:
    if agent.is_running:
        raise HTTPException(status_code=409, detail="Stop the active scroll session first.")
    ig_user, ig_pass = get_instagram_credentials()
    if not ig_user or not ig_pass:
        raise HTTPException(status_code=400, detail="Set INSTAGRAM_USERNAME and INSTAGRAM_PASSWORD in .env first.")
    ok, msg = await browser.auto_login(ig_user, ig_pass)
    return {"ok": ok, "message": msg, "logged_in": ok}


class ControlRequest(BaseModel):
    who: str = Field(pattern="^(ai|human)$")


@app.post("/api/control")
async def set_control(req: ControlRequest) -> dict[str, Any]:
    await agent.set_control(req.who)
    return {"ok": True, "control": agent.state["control"]}


# --- Preferences, feedback & tuning ---
@app.get("/api/preferences")
async def get_preferences() -> dict[str, Any]:
    return preferences.load()


@app.put("/api/preferences")
async def put_preferences(body: dict[str, Any]) -> dict[str, Any]:
    try:
        return {"ok": True, "preferences": preferences.save(body)}
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/preferences")
async def reset_preferences() -> dict[str, Any]:
    preferences.PREFS_PATH.unlink(missing_ok=True)
    return {"ok": True, "preferences": preferences.load()}


class FeedbackRequest(BaseModel):
    reel_key: str
    vote: int = Field(ge=-1, le=1)


@app.post("/api/feedback")
async def post_feedback(req: FeedbackRequest) -> dict[str, Any]:
    try:
        tuning.log_feedback(req.reel_key, req.vote)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/api/tune")
async def run_tune(apply: bool = False) -> dict[str, Any]:
    return tuning.tune(apply=apply)


@app.websocket("/ws/viewport")
async def viewport_ws(ws: WebSocket) -> None:
    """Binary JPEG frames out; JSON mouse/keyboard events in (applied only when the human has control)."""
    await ws.accept()
    queue = browser.subscribe_frames()

    async def pump_frames() -> None:
        if browser.is_running:
            await ws.send_bytes(await browser.snapshot_frame())
        while True:
            await ws.send_bytes(await queue.get())

    sender = asyncio.create_task(pump_frames())
    try:
        while True:
            ev = json.loads(await ws.receive_text())
            if agent.is_running and not agent.human_in_control:
                continue  # AI is driving; ignore stray input
            try:
                await browser.human_input(ev)
            except Exception:
                pass
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        sender.cancel()
        browser.unsubscribe_frames(queue)


@app.post("/api/browser/upload-session")
async def browser_upload_session(req: UploadSessionRequest) -> dict[str, Any]:
    try:
        browser.import_storage_state(req.storage_state_json)
        await browser.stop()  # force reload on next start
        return {"ok": True, "message": "Session imported and saved to persistent storage."}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
