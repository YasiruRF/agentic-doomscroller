"""Fuzzy buzzword matcher: a fast, deterministic "is this reel fun?" score from text.

Small local vision models can't reliably judge "funny" or "brainrot" from a few silent frames, but the
caption, hashtags, emojis, audio name and the on-screen text in the model's description usually say it.
Standard library only (difflib), runs in microseconds.
"""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher

# term -> weight. Multi-word terms match as phrases; single words also match inside glued hashtags
# (#funnyvideos) when they are 4+ letters, and fuzzily (typos) when they are 5+ letters.
TERMS: dict[str, int] = {
    # brainrot
    **dict.fromkeys((
        "brainrot", "brain rot", "skibidi", "tralalero", "tralala", "bombardiro", "crocodilo",
        "tung tung", "sahur", "cappuccina", "lirili", "larila", "chimpanzini", "bananini",
        "sigma", "rizz", "rizzler", "gyatt", "only in ohio", "fanum", "mewing", "looksmax",
        "aura farming", "italian brainrot", "goofy ahh", "subway surfers", "npc",
    ), 3),
    # funny / memes
    **dict.fromkeys((
        "funny", "comedy", "comedian", "humor", "humour", "lol", "lmao", "lmfao", "rofl", "meme",
        "memes", "joke", "jokes", "prank", "pranks", "fail", "fails", "hilarious", "relatable",
        "skit", "sketch", "parody", "standup", "stand up", "roast", "bruh", "sarcasm", "satire",
        "cursed", "unhinged", "chaos", "chaotic", "plot twist", "wait for it", "laughing", "laugh",
        "dank", "shitpost", "troll", "trolling", "goofy", "silly", "absurd", "ridiculous",
    ), 2),
    # buzz / fun content
    **dict.fromkeys((
        "trend", "trending", "challenge", "pov", "storytime", "reaction", "duet", "glow up",
        "wholesome", "satisfying", "cute", "puppy", "kitten", "doggo", "cat", "cats", "dog", "dogs",
        "animals", "pets", "dance challenge", "unexpected", "plot", "epic", "crazy", "insane",
    ), 1),
}
EMOJIS: dict[str, int] = {"😂": 2, "🤣": 2, "💀": 2, "😹": 2, "😭": 1, "🤡": 1, "🙃": 1, "😆": 1}
# On almost every reel: matching them would make everything "buzz".
NOISE = {
    "fyp", "foryou", "foryoupage", "reels", "reel", "reelsinstagram", "explore", "explorepage",
    "instagram", "instagood", "viral", "viralreels", "viralvideo", "trendingreels", "follow", "like",
}

_TOKEN = re.compile(r"[a-z0-9]+")


def _word_hits(token: str, words: dict[str, float]) -> list[str]:
    if token in NOISE or len(token) < 3:
        return []
    if token in words:
        return [token]
    hits = [t for t in words if len(t) >= 4 and t in token]  # glued hashtag: #funnyvideos
    if not hits and len(token) >= 5:  # typo: "hilarous", "funnny"
        hits = [t for t in words if len(t) >= 5 and SequenceMatcher(None, token, t).ratio() >= 0.85]
    return hits


def match(terms: dict[str, float], caption: str = "", audio: str = "", scene: str = "") -> dict[str, float]:
    """{term: points} for every term found. Caption/audio count fully; the model's scene description
    counts half (it says "laughing" about any smile). Each term counts once."""
    phrases = {t: w for t, w in terms.items() if " " in t}
    words = {t: w for t, w in terms.items() if " " not in t}
    found: dict[str, float] = {}
    for text, factor in ((f"{caption} {audio}", 1.0), (scene, 0.5)):
        low = text.lower()
        for phrase, w in phrases.items():
            if phrase in low:
                found[phrase] = max(found.get(phrase, 0), w * factor)
        for token in _TOKEN.findall(low):
            for t in _word_hits(token, words):
                found[t] = max(found.get(t, 0), words[t] * factor)
    return {t: p for t, p in found.items() if p > 0}


def score(
    caption: str = "", audio: str = "", scene: str = "", term_weights: dict[str, float] | None = None
) -> tuple[float, list[str]]:
    """Buzz score + matched terms (built-in terms, user weight overrides, emojis)."""
    terms = {**TERMS, **(term_weights or {})}
    found = match(terms, caption, audio, scene)
    for text, factor in ((f"{caption} {audio}", 1.0), (scene, 0.5)):
        for emo, w in EMOJIS.items():
            if emo in text:
                found[emo] = max(found.get(emo, 0), w * factor)
    return round(sum(found.values()), 1), sorted(found, key=lambda k: -found[k])


def match_topics(
    topics: dict[str, dict], caption: str = "", audio: str = "", scene: str = ""
) -> list[tuple[str, float]]:
    """[(topic name, points)] for user topics whose keywords appear (points = topic weight, halved if
    only the scene description mentions it)."""
    hits = []
    for name, t in topics.items():
        found = match({k.lower(): 1.0 for k in t.get("keywords", [])}, caption, audio, scene)
        if found:
            hits.append((name, round(float(t.get("weight", 3)) * max(found.values()), 1)))
    return hits
