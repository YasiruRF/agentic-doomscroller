"""User-editable AI preferences: topics it cares about, and the knobs for liking / commenting / saving.

Defaults live here; the user's edits are stored in data/preferences.json (git-ignored) and merged on top.
Edited from the dashboard (Preferences panel) or by hand, and tuned by app/tuning.py. Read fresh on
every reel, so changes apply without a restart.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from app.config import DATA_DIR

PREFS_PATH = DATA_DIR / "preferences.json"

DEFAULTS: dict[str, Any] = {
    # Topics: keywords are matched (fuzzy, incl. inside hashtags) against caption, hashtags, audio and
    # the vision model's description. A match makes the reel engaging and applies the actions.
    # The vision model sorts every reel into one topic (using "label") or "none"; caption keywords also
    # count. like / comment / save say what to do with a reel of that topic.
    "topics": {
        "cars": {
            "label": "cars, motorcycles, racing or drifting",
            "keywords": [
                "car", "cars", "supercar", "sportscar", "sports car", "jdm", "drift", "drifting",
                "bmw", "mercedes", "porsche", "ferrari", "lamborghini", "mclaren", "audi", "nissan gtr",
                "supra", "mustang", "corvette", "tesla", "carspotting", "carsofinstagram", "racing",
                "race car", "f1", "formula 1", "rally", "motorsport", "turbo", "exhaust", "engine",
                "motorcycle", "motorbike", "superbike",
            ],
            "weight": 3,
            "like": True,
            "comment": True,
            "save": False,
        },
        "funny": {
            "label": "a meme, comedy skit, prank, fail or something absurd and funny",
            "keywords": [
                "funny", "comedy", "meme", "memes", "prank", "fail", "fails", "lol", "lmao", "skit",
                "relatable", "hilarious", "brainrot", "unhinged", "wait for it",
            ],
            "weight": 2,
            "like": True,
            "comment": False,
            "save": False,
        },
        "animals": {
            "label": "a cute or funny pet or animal",
            "keywords": ["cat", "cats", "kitten", "dog", "dogs", "puppy", "doggo", "pets", "animals"],
            "weight": 1,
            "like": True,
            "comment": False,
            "save": False,
        },
    },
    # Extra weight overrides for built-in buzz terms (app/buzz.py), e.g. {"cat": 2, "pov": 0}
    "term_weights": {},
    "engage_min": 2.0,  # caption buzz points that count as the "funny" topic even if the model missed it
    "like_min": 3.0,  # (hosted-model mode) buzz points that auto-like
    "min_comments": 1,  # per session, forced near the end if needed
    "max_comments": 3,  # per session: more looks like a spam bot
    "comment_gap": 5,  # minimum reels between comments
    "watch_skip": [2, 3],  # seconds on reels it doesn't engage with
    "watch_engaged_max": 8,  # cap on watch time for engaged reels without a comment
    # What tuning aims for (scripts/tune.py, "Auto-tune" button)
    "targets": {"like_rate": 0.3, "comment_every": 15},
}

_cache: tuple[float, dict[str, Any]] | None = None


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k == "topics" and isinstance(v, dict):
            out["topics"] = v  # topics are replaced as a whole, so users can remove defaults
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load() -> dict[str, Any]:
    global _cache
    if not PREFS_PATH.exists():
        return copy.deepcopy(DEFAULTS)
    mtime = PREFS_PATH.stat().st_mtime
    if _cache and _cache[0] == mtime:
        return copy.deepcopy(_cache[1])
    try:
        prefs = _merge(DEFAULTS, json.loads(PREFS_PATH.read_text(encoding="utf-8")))
    except Exception:
        prefs = copy.deepcopy(DEFAULTS)  # broken file: fall back rather than crash a session
    _cache = (mtime, prefs)
    return copy.deepcopy(prefs)


def validate(prefs: dict[str, Any]) -> dict[str, Any]:
    """Merge onto defaults and sanity-check; raises ValueError with a readable message."""
    if not isinstance(prefs, dict):
        raise ValueError("Preferences must be a JSON object.")
    merged = _merge(DEFAULTS, prefs)
    for name, t in merged["topics"].items():
        if not isinstance(t, dict) or not isinstance(t.get("keywords"), list) or not t["keywords"]:
            raise ValueError(f"Topic '{name}' needs a non-empty 'keywords' list.")
        for flag in ("like", "comment", "save"):
            t[flag] = bool(t.get(flag, False))
        t["weight"] = float(t.get("weight", 3))
        t["label"] = str(t.get("label") or name)[:120]
    for key in ("engage_min", "like_min", "watch_engaged_max"):
        merged[key] = float(merged[key])
    for key in ("min_comments", "max_comments", "comment_gap"):
        merged[key] = max(0, int(merged[key]))
    lo, hi = (int(x) for x in merged["watch_skip"])
    merged["watch_skip"] = [max(1, lo), max(lo, hi)]
    return merged


def save(prefs: dict[str, Any]) -> dict[str, Any]:
    merged = validate(prefs)
    PREFS_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged
