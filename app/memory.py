from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """Persistent SQLite memory for the AI doomscroller across cloud restarts."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    posts_seen INTEGER NOT NULL DEFAULT 0,
                    likes_count INTEGER NOT NULL DEFAULT 0,
                    comments_count INTEGER NOT NULL DEFAULT 0,
                    final_dopamine INTEGER NOT NULL DEFAULT 50,
                    summary TEXT
                );

                CREATE TABLE IF NOT EXISTS scroll_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    author TEXT,
                    caption TEXT,
                    visual_summary TEXT,
                    thought TEXT,
                    action TEXT NOT NULL,
                    comment_text TEXT,
                    dopamine_after INTEGER NOT NULL,
                    interest_score INTEGER NOT NULL,
                    topics_json TEXT,
                    screenshot_file TEXT,
                    dry_run INTEGER NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS obsessions (
                    topic TEXT PRIMARY KEY,
                    mentions INTEGER NOT NULL DEFAULT 1,
                    avg_interest REAL NOT NULL DEFAULT 5.0,
                    last_seen_at TEXT NOT NULL,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS generated_posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    created_at TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    body_text TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    image_file TEXT NOT NULL,
                    published INTEGER NOT NULL DEFAULT 0,
                    persona TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # --- Sessions ---
    def create_session(
        self, provider: str, model: str, persona: str, dry_run: bool
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sessions (started_at, provider, model, persona, dry_run, status)
                VALUES (?, ?, ?, ?, ?, 'running')
                """,
                (_utc_now(), provider, model, persona, int(dry_run)),
            )
            return int(cur.lastrowid)

    def finish_session(
        self,
        session_id: int,
        status: str,
        posts_seen: int,
        likes_count: int,
        comments_count: int,
        final_dopamine: int,
        summary: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, status = ?, posts_seen = ?, likes_count = ?,
                    comments_count = ?, final_dopamine = ?, summary = ?
                WHERE id = ?
                """,
                (
                    _utc_now(),
                    status,
                    posts_seen,
                    likes_count,
                    comments_count,
                    final_dopamine,
                    summary,
                    session_id,
                ),
            )

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Scroll Events ---
    def log_scroll_event(
        self,
        session_id: int,
        author: str,
        caption: str,
        visual_summary: str,
        thought: str,
        action: str,
        comment_text: str | None,
        dopamine_after: int,
        interest_score: int,
        topics: list[str],
        screenshot_file: str | None,
        dry_run: bool,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scroll_events (
                    session_id, created_at, author, caption, visual_summary,
                    thought, action, comment_text, dopamine_after, interest_score,
                    topics_json, screenshot_file, dry_run
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now,
                    author,
                    caption,
                    visual_summary,
                    thought,
                    action,
                    comment_text,
                    dopamine_after,
                    interest_score,
                    json.dumps(topics),
                    screenshot_file,
                    int(dry_run),
                ),
            )
            for raw_topic in topics:
                topic = raw_topic.strip().lower()[:40]
                if not topic:
                    continue
                existing = conn.execute(
                    "SELECT mentions, avg_interest FROM obsessions WHERE topic = ?",
                    (topic,),
                ).fetchone()
                if existing:
                    m = existing["mentions"] + 1
                    new_avg = (
                        existing["avg_interest"] * existing["mentions"] + interest_score
                    ) / m
                    conn.execute(
                        """
                        UPDATE obsessions
                        SET mentions = ?, avg_interest = ?, last_seen_at = ?, notes = ?
                        WHERE topic = ?
                        """,
                        (m, round(new_avg, 2), now, thought[:160], topic),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO obsessions (topic, mentions, avg_interest, last_seen_at, notes)
                        VALUES (?, 1, ?, ?, ?)
                        """,
                        (topic, float(interest_score), now, thought[:160]),
                    )
            return int(cur.lastrowid)

    def recent_events(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scroll_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["topics"] = json.loads(d.pop("topics_json") or "[]")
                result.append(d)
            return result

    def session_events(self, session_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scroll_events WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["topics"] = json.loads(d.pop("topics_json") or "[]")
                result.append(d)
            return result

    # --- Obsessions & Recall ---
    def top_obsessions(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM obsessions
                ORDER BY (mentions * avg_interest) DESC, last_seen_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def build_memory_brief(self) -> str:
        """Compact memory summary injected into the LLM prompt so the agent remembers past sessions."""
        obsessions = self.top_obsessions(limit=8)
        recent = self.recent_events(limit=6)
        lines: list[str] = []
        if obsessions:
            obs_str = ", ".join(
                f"{o['topic']} ({o['mentions']}x, interest {o['avg_interest']}/10)"
                for o in obsessions
            )
            lines.append(f"Recurring obsessions from past scrolls: {obs_str}.")
        if recent:
            lines.append("Recent memories:")
            for ev in reversed(recent):
                lines.append(
                    f"- Saw @{ev['author'] or 'unknown'}: {ev['visual_summary'][:80]} -> "
                    f"did '{ev['action']}' (thought: {ev['thought'][:90]})"
                )
        return "\n".join(lines) if lines else "No prior scroll memories yet. Fresh brain."

    # --- Generated Posts ---
    def save_generated_post(
        self,
        session_id: int | None,
        headline: str,
        body_text: str,
        caption: str,
        image_file: str,
        published: bool,
        persona: str,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO generated_posts (
                    session_id, created_at, headline, body_text, caption,
                    image_file, published, persona
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    _utc_now(),
                    headline,
                    body_text,
                    caption,
                    image_file,
                    int(published),
                    persona,
                ),
            )
            return int(cur.lastrowid)

    def mark_post_published(self, post_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE generated_posts SET published = 1 WHERE id = ?", (post_id,)
            )

    def list_generated_posts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generated_posts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_generated_post(self, post_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM generated_posts WHERE id = ?", (post_id,)
            ).fetchone()
            return dict(row) if row else None

    # --- KV State ---
    def get_kv(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM kv_state WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def set_kv(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, _utc_now()),
            )

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN action IN ('like', 'like_and_comment') THEN 1 ELSE 0 END) AS total_likes,
                    SUM(CASE WHEN action IN ('comment', 'like_and_comment') THEN 1 ELSE 0 END) AS total_comments
                FROM scroll_events
                """
            ).fetchone()
            sessions_cnt = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            posts_cnt = conn.execute("SELECT COUNT(*) FROM generated_posts").fetchone()[0]
            return {
                "sessions": sessions_cnt,
                "total_events": totals["total_events"] or 0,
                "total_likes": totals["total_likes"] or 0,
                "total_comments": totals["total_comments"] or 0,
                "generated_posts": posts_cnt,
            }
