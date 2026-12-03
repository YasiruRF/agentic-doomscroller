"""Data-driven tuning of the like/comment knobs in preferences.

Two signals:
  1. Rates  - every reel is logged (data/reels.jsonl) with its buzz score and what the agent did. The
              thresholds are set so the agent hits the target like rate and comment frequency.
  2. Taste  - thumbs up / down from the dashboard (data/feedback.jsonl). Terms and topics on reels you
              approve gain weight; a topic you keep rejecting stops being liked, and downvoted comments on a
              topic stop comments there.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from typing import Any

from app import buzz, preferences
from app.config import DATA_DIR

REELS_LOG = DATA_DIR / "reels.jsonl"
FEEDBACK_LOG = DATA_DIR / "feedback.jsonl"
MIN_REELS = 20


def _append(path, record: dict[str, Any]) -> None:
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read(path, limit: int = 1000) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def log_reel(record: dict[str, Any]) -> None:
    _append(REELS_LOG, record)


def log_feedback(reel_key: str, vote: int) -> None:
    if vote not in (-1, 1):
        raise ValueError("vote must be 1 or -1")
    _append(FEEDBACK_LOG, {"key": reel_key, "vote": vote})


def feedback_map() -> dict[str, int]:
    return {r["key"]: r["vote"] for r in _read(FEEDBACK_LOG)}  # latest vote wins


def _quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(q * len(s))))] if s else 0.0


def tune(apply: bool = False) -> dict[str, Any]:
    """Compute new preferences from logged data; save them if apply=True. Returns a report."""
    prefs = preferences.load()
    reels = _read(REELS_LOG)
    votes = feedback_map()
    report: dict[str, Any] = {"reels": len(reels), "votes": len(votes), "changes": {}}
    if len(reels) < MIN_REELS and not votes:
        report["message"] = f"Need at least {MIN_REELS} logged reels or some feedback (have {len(reels)})."
        return report
    new = copy.deepcopy(prefs)
    ch = report["changes"]

    # 1) Rate calibration
    if len(reels) >= MIN_REELS:
        points = [float(r.get("buzz", 0)) for r in reels]
        like_rate = float(prefs["targets"]["like_rate"])
        new["like_min"] = round(max(1.0, _quantile(points, 1 - like_rate)), 1)
        new["engage_min"] = round(max(1.0, min(new["like_min"], _quantile(points, 1 - min(0.9, like_rate * 1.6)))), 1)
        commented = sum(1 for r in reels if r.get("comment"))
        target = 1 / max(1, int(prefs["targets"]["comment_every"]))
        observed = commented / len(reels)
        # Too many comments -> wider gap between them; too few -> narrower (comments only happen on
        # topics marked "comment", so the gap is the knob)
        gap = int(prefs["comment_gap"])
        if observed > target * 1.5:
            gap += 2
        elif observed < target / 1.5:
            gap -= 1
        new["comment_gap"] = max(2, min(30, gap))
        report["observed"] = {
            "like_rate": round(sum(1 for r in reels if "like" in r.get("action", "")) / len(reels), 3),
            "comment_rate": round(observed, 3),
            "engaged_buzz_median": _quantile([p for p in points if p > 0], 0.5),
        }

    # 2) Taste from feedback
    if votes:
        by_key = {r["key"]: r for r in reels}
        term_delta: dict[str, float] = {}
        topic_delta: dict[str, float] = {}
        topic_comment: dict[str, int] = {}
        for key, vote in votes.items():
            r = by_key.get(key)
            if not r:
                continue
            for t in r.get("terms", []):
                if t in buzz.TERMS or t in new["term_weights"]:
                    term_delta[t] = term_delta.get(t, 0) + 0.5 * vote
            for t in r.get("topics", []):
                topic_delta[t] = topic_delta.get(t, 0) + 0.5 * vote
                if r.get("comment"):
                    topic_comment[t] = topic_comment.get(t, 0) + vote
        for t, d in term_delta.items():
            base = float(new["term_weights"].get(t, buzz.TERMS.get(t, 0)))
            new["term_weights"][t] = round(max(0.0, min(5.0, base + d)), 2)
        for t, d in topic_delta.items():
            if t in new["topics"]:
                w = float(new["topics"][t].get("weight", 3))
                new["topics"][t]["weight"] = round(max(0.5, min(6.0, w + d)), 2)
        # Rules follow taste: a topic you keep downvoting stops being liked; downvoted comments on a
        # topic stop comments there; a topic you keep upvoting gets liked.
        for t, d in topic_delta.items():
            if t not in new["topics"]:
                continue
            if d <= -1.0:
                new["topics"][t]["like"] = False
            elif d >= 1.0:
                new["topics"][t]["like"] = True
            if topic_comment.get(t, 0) <= -2:
                new["topics"][t]["comment"] = False

    for key in ("like_min", "engage_min", "comment_gap", "term_weights"):
        if new[key] != prefs[key]:
            ch[key] = {"from": prefs[key], "to": new[key]}
    for name, t in new["topics"].items():
        for f in ("weight", "like", "comment"):
            old = prefs["topics"].get(name, {}).get(f)
            if old != t.get(f):
                ch[f"topics.{name}.{f}"] = {"from": old, "to": t.get(f)}
    if apply and ch:
        preferences.save(new)
        report["applied"] = True
    return report
