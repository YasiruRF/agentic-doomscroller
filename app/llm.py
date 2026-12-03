from __future__ import annotations

import base64
import json
import re
from typing import Any

import httpx

from app.config import PROVIDERS, Persona


REEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "visual_summary": {"type": "string"},
        "thought": {"type": "string"},
        "interest_score": {"type": "integer"},
        "dopamine_delta": {"type": "integer"},
        "action": {"type": "string", "enum": ["skip", "like", "comment", "like_and_comment"]},
        "comment_text": {"type": "string"},
        "watch_seconds": {"type": "integer"},
        "topics": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "visual_summary", "thought", "interest_score", "dopamine_delta",
        "action", "comment_text", "watch_seconds", "topics",
    ],
}


def _num(value: Any, default: int) -> int:
    """Lenient int parse: small models return '7/10', '+5', 7.5, etc."""
    m = re.search(r"-?\d+(?:\.\d+)?", str(value if value is not None else ""))
    return int(float(m.group())) if m else default


def _extract_json(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM output (handles markdown fences and stray text)."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


class LLMClient:
    """Unified OpenAI-compatible Vision/Text client for OpenRouter and NVIDIA NIM."""

    def __init__(self, provider: str, api_key: str, model: str | None = None) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider '{provider}'. Use 'openrouter' or 'nvidia'.")
        self.provider = provider
        self.preset = PROVIDERS[provider]
        self.api_key = api_key.strip()
        if not self.api_key:
            raise ValueError(f"Missing API key for {self.preset.name}.")
        self.model = (model or self.preset.default_model).strip()
        self.endpoint = f"{self.preset.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/agentic-doomscroller"
            headers["X-Title"] = "Agentic Doomscroller"
        return headers

    async def _chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 1200,
        temperature: float = 0.8,
        schema: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.provider == "local":
            # Ollama: force valid JSON so the small model can't ramble
            payload["response_format"] = (
                {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
                if schema
                else {"type": "json_object"}
            )
            payload["max_tokens"] = min(max_tokens, 400)
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(self.endpoint, headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"{self.preset.name} API error ({resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()
            msg = data["choices"][0]["message"]
            return (msg.get("content") or msg.get("reasoning") or "").strip()

    async def evaluate_post(
        self,
        persona: Persona,
        memory_brief: str,
        dopamine: int,
        author: str,
        caption: str,
        screenshot_bytes: bytes | None = None,
        audio: str = "",
    ) -> dict[str, Any]:
        """Look at an Instagram reel (one video frame + metadata) and decide how to react."""
        system = (
            f"{persona.system_prompt}\n\n"
            f"Your comment style: {persona.comment_style}\n"
            f"Persistent memory from your past scrolls:\n{memory_brief}\n\n"
            "Respond ONLY with a valid JSON object matching this exact schema:\n"
            "{\n"
            '  "visual_summary": "1 concise sentence describing what you see in the post",\n'
            '  "thought": "1-2 sentences of your unfiltered inner monologue in character",\n'
            '  "interest_score": 1 to 10 integer,\n'
            '  "dopamine_delta": integer between -15 and +20,\n'
            '  "action": "skip" | "like" | "comment" | "like_and_comment",\n'
            '  "comment_text": "string if commenting, otherwise empty string",\n'
            '  "watch_seconds": 2 to 20 integer (how long you keep watching before swiping),\n'
            '  "topics": ["1 to 3 short lowercase topic tags"]\n'
            "}\n"
            "You are swiping through Instagram Reels. Boring reels get 2-4 seconds, great ones 12-20. "
            "Be selective! Most posts should be 'skip' or 'like'. Only comment when you have something "
            "genuinely witty or relevant to say (roughly 20-35% of posts)."
        )

        user_text = (
            f"Current dopamine level: {dopamine}/100.\n"
            f"Post author: @{author or 'unknown'}\n"
            f"Extracted caption/text: {caption[:600] if caption else '(none visible)'}\n"
            f"Audio: {audio or '(unknown)'}\n"
            "Analyze the screenshot (if provided) and metadata, then return the JSON decision."
        )

        if screenshot_bytes:
            b64 = base64.b64encode(screenshot_bytes).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
            ]
        else:
            user_content = user_text

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]

        try:
            raw = await self._chat(messages, max_tokens=1200, temperature=0.85, schema=REEL_SCHEMA)
        except RuntimeError as exc:
            # Fallback to text-only if the selected model does not support vision inputs
            if screenshot_bytes and any(
                hint in str(exc).lower()
                for hint in ("image", "vision", "multimodal", "400", "422")
            ):
                fallback_messages = [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": user_text + "\n(Note: vision unavailable for this model; judge from text.)",
                    },
                ]
                raw = await self._chat(fallback_messages, max_tokens=1200, temperature=0.85)
            else:
                raise

        try:
            parsed = _extract_json(raw)
        except Exception:
            parsed = {
                "visual_summary": caption[:120] or "Instagram post",
                "thought": raw[:220],
                "interest_score": 5,
                "dopamine_delta": 0,
                "action": "skip",
                "comment_text": "",
                "topics": ["feed"],
            }

        # Normalize fields defensively
        action = str(parsed.get("action", "skip")).strip().lower()
        if action not in ("skip", "like", "comment", "like_and_comment"):
            action = "skip"
        comment_text = str(parsed.get("comment_text", "") or "").strip()
        if action in ("comment", "like_and_comment") and not comment_text:
            action = "like" if action == "like_and_comment" else "skip"

        return {
            "visual_summary": str(parsed.get("visual_summary", "Instagram post"))[:240],
            "thought": str(parsed.get("thought", "..."))[:320],
            "interest_score": max(1, min(10, _num(parsed.get("interest_score"), 5))),
            "dopamine_delta": max(-15, min(20, _num(parsed.get("dopamine_delta"), 0))),
            "action": action,
            "comment_text": comment_text[:220],
            "watch_seconds": max(2, min(20, _num(parsed.get("watch_seconds"), 6))),
            "topics": [
                str(t).strip().lower()[:30]
                for t in (parsed.get("topics") or ["instagram"])[:3]
                if str(t).strip()
            ],
        }

    async def synthesize_dispatch_post(
        self,
        persona: Persona,
        session_events: list[dict[str, Any]],
        memory_brief: str,
        final_dopamine: int,
    ) -> dict[str, str]:
        """Synthesize a reflective Instagram post talking about what the AI just doomscrolled."""
        highlights = "\n".join(
            f"- @{e.get('author') or 'someone'}: {e.get('visual_summary')} "
            f"(I felt: {e.get('thought')}; action: {e.get('action')})"
            for e in session_events[:12]
        )
        system = (
            f"{persona.system_prompt}\n\n"
            "You just finished an Instagram doomscrolling session on behalf of your human. "
            "Now you are going to create an original Instagram graphic post talking about "
            "the weird trends, memes, and thoughts from your scroll session.\n"
            "Return ONLY a valid JSON object:\n"
            "{\n"
            '  "headline": "Punchy 3-7 word title for the graphic card",\n'
            '  "body_text": "2-4 sharp sentences (max 280 chars) that will be printed on the image card summarizing your take on what you just scrolled through",\n'
            '  "caption": "Instagram caption (max 400 chars) talking about the session, referencing 1-2 specific vibes/topics you saw, with 2-4 subtle hashtags at the end",\n'
            '  "mood_label": "2-3 word vibe tag like CERTIFIED BRAINROT or 3AM EPIPHANY"\n'
            "}"
        )
        user = (
            f"Final dopamine: {final_dopamine}/100.\n"
            f"Long-term memory:\n{memory_brief}\n\n"
            f"What I just scrolled through:\n{highlights or 'A quiet feed.'}\n\n"
            "Generate the JSON for my Instagram post."
        )
        raw = await self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=1200,
            temperature=0.9,
        )
        try:
            parsed = _extract_json(raw)
        except Exception:
            parsed = {
                "headline": "DOOMSCROLL DISPATCH",
                "body_text": raw[:260],
                "caption": "Just finished doomscrolling so my human didn't have to. #ai #doomscroll",
                "mood_label": "TERMINALLY ONLINE",
            }
        return {
            "headline": str(parsed.get("headline", "DOOMSCROLL DISPATCH"))[:80],
            "body_text": str(parsed.get("body_text", "Scrolled the void so you didn't have to."))[:320],
            "caption": str(parsed.get("caption", "Another shift in the algorithm mines."))[:500],
            "mood_label": str(parsed.get("mood_label", "AI DISPATCH"))[:32].upper(),
        }
