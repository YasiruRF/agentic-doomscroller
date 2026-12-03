"""Provider-agnostic LLM client.

One internal message format (OpenAI-style: system/user, content = text + image_url data URIs) and three
backends:
  * "openai"    - any OpenAI-compatible /chat/completions server (OpenAI, OpenRouter, NVIDIA, Groq, ...)
  * "ollama"    - native Ollama /api/chat (JSON-schema output, keep_alive, CPU/GPU placement)
  * "anthropic" - Claude via the official `anthropic` SDK (prompt caching + structured outputs)

Token/latency optimisations live here too: stable-prefix prompts (so every backend's prompt cache hits),
short constrained outputs, a decision cache per reel, and per-call usage accounting.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from typing import Any

import httpx

from app.config import PROVIDERS, Persona, get_brain_model
from app.system1 import System1

ACTIONS = ["skip", "like", "comment", "like_and_comment"]


def _schema(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


_DECISION_PROPS: dict[str, Any] = {
    "thought": {"type": "string"},
    "interest_score": {"type": "integer"},
    "dopamine_delta": {"type": "integer"},
    "action": {"type": "string", "enum": ACTIONS},
    "comment_text": {"type": "string"},
    "watch_seconds": {"type": "integer"},
    "save": {"type": "boolean"},
    "topics": {"type": "array", "items": {"type": "string"}},
}
# Local eyes (small vision model, fast): sees the frames and makes the quick calls.
EYES_SCHEMA = _schema({
    "visual_summary": {"type": "string"},
    "brainrot_score": {"type": "integer"},
    "interest_score": {"type": "integer"},
    "like": {"type": "boolean"},
    "save": {"type": "boolean"},
    "comment_worthy": {"type": "boolean"},
    "watch_seconds": {"type": "integer"},
    "dopamine_delta": {"type": "integer"},
    "topics": {"type": "array", "items": {"type": "string"}},
})
# Local brain (bigger text model, slow): only the personality - runs while the reel plays.
REACT_SCHEMA = _schema({"thought": {"type": "string"}, "comment_text": {"type": "string"}})

# Single-stage (one vision model sees the frames and decides): it also describes what it saw.
REEL_SCHEMA = _schema({"visual_summary": {"type": "string"}, "brainrot_score": {"type": "integer"}, **_DECISION_PROPS})
# Two-stage (vision model already described the clip): the brain skips re-describing it = fewer tokens.
BRAIN_SCHEMA = _schema(_DECISION_PROPS)


def _image_part(jpeg: bytes) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")},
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
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _split(messages: list[dict[str, Any]]) -> tuple[str, list[tuple[str, str, list[str]]]]:
    """-> (system text, [(role, text, [base64 jpeg, ...]), ...])"""
    system, out = "", []
    for m in messages:
        content = m["content"]
        if m["role"] == "system":
            system += content if isinstance(content, str) else ""
            continue
        if isinstance(content, str):
            out.append((m["role"], content, []))
            continue
        texts = [p["text"] for p in content if p["type"] == "text"]
        imgs = [p["image_url"]["url"].split(",", 1)[1] for p in content if p["type"] == "image_url"]
        out.append((m["role"], "\n".join(texts), imgs))
    return system, out


class LLMClient:
    """Unified vision/text client. `model` = the eyes (and the brain unless a brain model is set)."""

    def __init__(self, provider: str, api_key: str, model: str | None = None) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}.")
        self.provider = provider
        self.preset = PROVIDERS[provider]
        self.api = self.preset.api
        self.api_key = (api_key or "").strip()
        if self.preset.key_env and not self.api_key and provider not in ("custom", "anthropic"):
            raise ValueError(f"Missing API key for {self.preset.name} (set {self.preset.key_env}).")
        self.model = (model or self.preset.default_model).strip()
        self.brain_model = get_brain_model(provider)
        self.base_url = self.preset.base_url.rstrip("/")
        if self.api == "ollama" and self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.system1 = System1()
        self._anthropic: Any = None
        self._decisions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.usage: list[dict[str, Any]] = []  # per-call stats; agent drains it per reel
        # Local models answer directly; hosted ones may be reasoning models that think before answering
        self._reply_budget = 260 if self.api == "ollama" else 2000

    # ------------------------------------------------------------------ transport
    async def _chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 1200,
        temperature: float = 0.8,
        schema: dict[str, Any] | None = None,
        model: str | None = None,
        plain: bool = False,
    ) -> str:
        model = model or self.model
        t0 = time.perf_counter()
        if self.api == "ollama":
            text, usage = await self._chat_ollama(messages, max_tokens, temperature, schema, model, plain)
        elif self.api == "anthropic":
            text, usage = await self._chat_anthropic(messages, max_tokens, schema, model)
        else:
            text, usage = await self._chat_openai(messages, max_tokens, temperature, schema, model)
        usage.update(model=model, seconds=round(time.perf_counter() - t0, 2))
        self.usage.append(usage)
        return text.strip()

    async def _chat_openai(self, messages, max_tokens, temperature, schema, model):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/YasiruRF/agentic-doomscroller"
            headers["X-Title"] = "Agentic Doomscroller"
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if self.provider == "openai":
            # Current OpenAI models: max_completion_tokens, default temperature, strict JSON schema
            payload["max_completion_tokens"] = max_tokens
            if schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "reply", "schema": schema, "strict": True},
                }
        else:
            payload["max_tokens"] = max_tokens
            payload["temperature"] = temperature
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"{self.preset.name} API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        msg = data["choices"][0]["message"]
        u = data.get("usage") or {}
        if not msg.get("content") and msg.get("reasoning"):
            # Reasoning models can spend the whole budget thinking; never show reasoning as the reply
            raise RuntimeError(f"{self.preset.name}: model used all {max_tokens} tokens on reasoning; raise the budget")
        return (msg.get("content") or ""), {
            "in": u.get("prompt_tokens", 0),
            "out": u.get("completion_tokens", 0),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        }

    async def _chat_ollama(self, messages, max_tokens, temperature, schema, model, plain):
        system, turns = _split(messages)
        msgs = [{"role": "system", "content": system}] if system else []
        for role, text, imgs in turns:
            m: dict[str, Any] = {"role": role, "content": text}
            if imgs:
                m["images"] = imgs
            msgs.append(m)
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": int(os.getenv("LOCAL_NUM_CTX", "3072")),  # small context = more GPU room for weights
        }
        # GPU placement: by default the small eyes model runs on CPU so the brain gets the whole GPU.
        if self.brain_model and model == self.brain_model:
            gpu_layers = os.getenv("LOCAL_BRAIN_GPU_LAYERS", "").strip()  # empty = as many as fit
        elif self.brain_model:
            gpu_layers = os.getenv("LOCAL_EYES_GPU_LAYERS", "0").strip()
        else:
            gpu_layers = ""
        if gpu_layers:
            options["num_gpu"] = int(gpu_layers)
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": options,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        }
        if not plain:
            payload["format"] = schema or "json"
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"Ollama error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        return data["message"]["content"], {
            "in": data.get("prompt_eval_count", 0),
            "out": data.get("eval_count", 0),
            "cached": 0,
            "load_s": round(data.get("load_duration", 0) / 1e9, 2),
        }

    async def _chat_anthropic(self, messages, max_tokens, schema, model):
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("Claude needs the SDK: pip install anthropic") from exc
        if self._anthropic is None:
            # No key given -> SDK resolves ANTHROPIC_API_KEY / `ant auth login` profile itself
            self._anthropic = anthropic.AsyncAnthropic(api_key=self.api_key or None)
        system, turns = _split(messages)
        content_msgs = []
        for role, text, imgs in turns:
            blocks: list[dict[str, Any]] = [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
                for b in imgs
            ]
            blocks.append({"type": "text", "text": text})
            content_msgs.append({"role": role, "content": blocks})
        output_config: dict[str, Any] = {"effort": os.getenv("ANTHROPIC_EFFORT", "low")}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs: dict[str, Any] = {
            "model": model,
            # Thinking shares max_tokens; leave headroom above the short JSON reply
            "max_tokens": max(4000, max_tokens),
            # Stable persona/rules prefix is cached; only the per-reel user turn is new input
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": content_msgs,
            "output_config": output_config,
        }
        try:
            if model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"):
                # Server-side fallback: if a safety classifier declines, the API retries on a fallback model
                resp = await self._anthropic.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = await self._anthropic.messages.create(**kwargs)
        except anthropic.APIStatusError as exc:
            raise RuntimeError(f"Claude API error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise RuntimeError(f"Claude connection error: {exc}") from exc
        if resp.stop_reason == "refusal":
            raise RuntimeError("Claude declined this request.")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        return text, {
            "in": u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0),
            "out": u.output_tokens,
            "cached": u.cache_read_input_tokens or 0,
        }

    def take_usage(self) -> dict[str, Any]:
        """Sum and clear usage since the last call (one reel)."""
        calls, self.usage = self.usage, []
        return {
            "calls": len(calls),
            "seconds": round(sum(c["seconds"] for c in calls), 2),
            "tokens_in": sum(c["in"] for c in calls),
            "tokens_out": sum(c["out"] for c in calls),
            "cached_in": sum(c["cached"] for c in calls),
        }

    # ------------------------------------------------------------------ reels
    async def describe_clip(self, frames: list[bytes], caption: str) -> str:
        """Vision model as 'eyes': plain description of a few frames from a reel, in order."""
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"These are {len(frames)} frames from one short video, in time order. "
                    "Describe in 2-3 plain sentences what happens across the frames: who or what is "
                    "shown, what changes, and any on-screen text word for word. "
                    f"The post caption is: {caption[:200] or '(none)'}. No opinions."
                ),
            }
        ] + [_image_part(f) for f in frames]
        raw = await self._chat(
            [{"role": "user", "content": content}], max_tokens=140, temperature=0.2, plain=True
        )
        return raw[:600]

    async def eyes_decide(
        self, persona: Persona, frames: list[bytes], author: str, caption: str, audio: str, dopamine: int
    ) -> dict[str, Any]:
        """Fast path (local eyes model): describe the clip AND make the quick calls in one go."""
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"You are {persona.name}: {persona.tagline} Your dopamine is {dopamine}/100.\n"
                    f"These are {len(frames)} frames, in order, from a reel by @{author or 'unknown'}.\n"
                    f"Caption: {caption[:300] or '(none)'}\nAudio: {audio or '(unknown)'}\n"
                    "Reply with JSON: visual_summary (2 plain sentences: what happens, on-screen text "
                    "word for word), brainrot_score 0-10 (10 = absurd chaotic internet nonsense: weird "
                    "edits, ai-made creatures, meme slang, split-screen gameplay; 0 = normal content like "
                    "vlogs, ads, tutorials, food, travel, couples), interest_score 1-10, like (true for about 1 in 3, only if decent), "
                    "save (true only for a rare great one), comment_worthy (true if there is something "
                    "funny to say, about 1 in 4), watch_seconds 2-20 (boring 2-4, great 12-20), "
                    "dopamine_delta -15 to 20, topics (1-3 lowercase tags)."
                ),
            }
        ] + [_image_part(f) for f in frames]
        raw = await self._chat([{"role": "user", "content": content}], max_tokens=220, temperature=0.4,
                               schema=EYES_SCHEMA)
        try:
            p = _extract_json(raw)
        except Exception:
            p = {}
        truthy = lambda v: str(v).strip().lower() in ("true", "1", "yes")  # noqa: E731
        return {
            "visual_summary": str(p.get("visual_summary") or caption[:160] or "Reel")[:400],
            "brainrot_score": max(0, min(10, _num(p.get("brainrot_score"), 0))),
            "interest_score": max(1, min(10, _num(p.get("interest_score"), 5))),
            "like": truthy(p.get("like")),
            "save": truthy(p.get("save")),
            "comment_worthy": truthy(p.get("comment_worthy")),
            "watch_seconds": max(2, min(20, _num(p.get("watch_seconds"), 5))),
            "dopamine_delta": max(-15, min(20, _num(p.get("dopamine_delta"), 0))),
            "topics": [str(t).strip().lower()[:30] for t in (p.get("topics") or ["reels"])[:3] if str(t).strip()],
        }

    async def brain_react(
        self, persona: Persona, memory_brief: str, recent: list[str], author: str, caption: str,
        scene: str, liked: bool, want_comment: bool,
    ) -> dict[str, str]:
        """Slow path (local brain model): just the personality - inner thought and maybe a comment."""
        examples = "\n".join(f"- {e}" for e in persona.examples)
        system = (  # stable for the whole session -> Ollama reuses its cached prefix
            f"{persona.system_prompt}\n\nComment style: {persona.comment_style}\n"
            + (f"Examples of your voice (match the style, never reuse these lines):\n{examples}\n" if examples else "")
            + '\nReply ONLY with JSON: {"thought": "max 25 words, in character", '
            '"comment_text": "max 12 words to post publicly, friendly to the creator, or empty"}'
        )
        recap = "\n".join(f"- {r}" for r in recent[-4:]) or "(first reel)"
        user = (
            f"Long-term memory:\n{memory_brief}\n\nThis session so far:\n{recap}\n\n"
            f"Now: reel by @{author or 'unknown'}. Caption: {caption[:300] or '(none)'}\n"
            f"What happens: {scene}\nYou {'liked' if liked else 'did not like'} it. "
            + ("Write a comment too." if want_comment else "No comment needed (empty comment_text).")
        )
        raw = await self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=120, temperature=0.9, schema=REACT_SCHEMA, model=self.brain_model,
        )
        try:
            p = _extract_json(raw)
        except Exception:
            p = {"thought": raw[:200]}
        return {
            "thought": str(p.get("thought") or "...")[:320],
            "comment_text": str(p.get("comment_text") or "").strip()[:220] if want_comment else "",
        }

    def _system_prompt(self, persona: Persona, two_stage: bool) -> str:
        """Stable across a whole session (no memory, no dopamine): this prefix is what gets cached."""
        examples = "\n".join(f"- {e}" for e in persona.examples)
        fields = (
            ""
            if two_stage
            else '  "visual_summary": "1 sentence: what happens in the reel",\n'
        )
        return (
            f"{persona.system_prompt}\n\n"
            f"Comment style: {persona.comment_style}\n"
            + (f"Examples of your voice (match the style, never reuse these lines):\n{examples}\n" if examples else "")
            + "\nYou are swiping through Instagram Reels. Reply ONLY with JSON:\n"
            "{\n"
            + fields
            + '  "brainrot_score": 0-10 (absurd chaotic meme nonsense = 10, normal content = 0),\n'
            + '  "thought": "max 25 words, your inner monologue, in character",\n'
            '  "interest_score": 1-10,\n'
            '  "dopamine_delta": -15 to 20,\n'
            '  "action": "skip" | "like" | "comment" | "like_and_comment",\n'
            '  "comment_text": "max 12 words if commenting, else empty",\n'
            '  "watch_seconds": 2-20 (boring 2-4, great 12-20),\n'
            '  "save": true only for the rare reel worth keeping (about 1 in 15),\n'
            '  "topics": ["1-3 short lowercase tags"]\n'
            "}\n"
            "Be selective: most reels are 'skip' or 'like'. Comment on roughly 1 in 4, only when "
            "genuinely funny. Never repeat a joke you already made; callbacks are encouraged."
        )

    async def evaluate_post(
        self,
        persona: Persona,
        memory_brief: str,
        dopamine: int,
        author: str,
        caption: str,
        frames: list[bytes] | None = None,
        audio: str = "",
        recent: list[str] | None = None,
        reel_id: str = "",
    ) -> dict[str, Any]:
        """Watch a reel (a few frames + metadata) and decide how to react, in character."""
        frames = frames or []
        cache_key = hashlib.sha1(f"{self.model}|{persona.id}|{reel_id}".encode()).hexdigest()
        if reel_id and cache_key in self._decisions:
            self._decisions.move_to_end(cache_key)
            return {**self._decisions[cache_key], "cached": True}

        two_stage = bool(self.brain_model and frames)
        scene = await self.describe_clip(frames, caption) if two_stage else ""

        # Optional fast pre-filter (System 1). Returns None until a local classifier is wired in.
        quick = await self.system1.prefilter(f"{caption}\n{scene}")
        if quick:
            return self._normalize(quick, scene, caption)

        recap = "\n".join(f"- {r}" for r in (recent or [])[-5:]) or "(first reel)"
        user_text = (
            f"Long-term memory:\n{memory_brief}\n\n"
            f"This session so far:\n{recap}\n\n"
            f"Dopamine: {dopamine}/100. Now watching @{author or 'unknown'}.\n"
            f"Caption: {caption[:500] if caption else '(none)'}\n"
            f"Audio: {audio or '(unknown)'}\n"
            + (f"What happens in the video: {scene}\n" if scene else "")
            + "JSON decision:"
        )
        system = self._system_prompt(persona, two_stage)
        user_content: Any = (
            [{"type": "text", "text": user_text}] + [_image_part(f) for f in frames]
            if frames and not two_stage
            else user_text
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
        schema = BRAIN_SCHEMA if two_stage else REEL_SCHEMA
        try:
            raw = await self._chat(
                messages, max_tokens=self._reply_budget, temperature=0.9, schema=schema,
                model=self.brain_model if two_stage else None,
            )
        except RuntimeError as exc:
            # Model can't take images -> judge from text only
            if frames and not two_stage and any(
                h in str(exc).lower() for h in ("image", "vision", "multimodal", "400", "422")
            ):
                messages[1] = {"role": "user", "content": user_text + "\n(Vision unavailable; judge from text.)"}
                raw = await self._chat(messages, max_tokens=self._reply_budget, temperature=0.9, schema=schema)
            else:
                raise
        try:
            parsed = _extract_json(raw)
        except Exception:
            parsed = {"thought": raw[:220], "action": "skip", "topics": ["feed"]}
        decision = self._normalize(parsed, scene, caption)
        if reel_id:
            self._decisions[cache_key] = decision
            if len(self._decisions) > 256:
                self._decisions.popitem(last=False)
        return decision

    @staticmethod
    def _normalize(parsed: dict[str, Any], scene: str, caption: str) -> dict[str, Any]:
        action = str(parsed.get("action", "skip")).strip().lower()
        if action not in ACTIONS:
            action = "skip"
        comment_text = str(parsed.get("comment_text", "") or "").strip()
        if action in ("comment", "like_and_comment") and not comment_text:
            action = "like" if action == "like_and_comment" else "skip"
        return {
            "visual_summary": (scene or str(parsed.get("visual_summary") or caption[:120] or "Reel"))[:400],
            "thought": str(parsed.get("thought", "..."))[:320],
            "interest_score": max(1, min(10, _num(parsed.get("interest_score"), 5))),
            "dopamine_delta": max(-15, min(20, _num(parsed.get("dopamine_delta"), 0))),
            "action": action,
            "comment_text": comment_text[:220],
            "watch_seconds": max(2, min(20, _num(parsed.get("watch_seconds"), 6))),
            "brainrot_score": max(0, min(10, _num(parsed.get("brainrot_score"), 5))),
            "save": str(parsed.get("save", False)).strip().lower() in ("true", "1", "yes"),
            "topics": [
                str(t).strip().lower()[:30]
                for t in (parsed.get("topics") or ["instagram"])[:3]
                if str(t).strip()
            ],
        }

    # ------------------------------------------------------------------ end-of-session post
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
            "Now create an original Instagram graphic post about the weird trends, memes, and "
            "thoughts from your scroll session.\n"
            "Return ONLY a valid JSON object:\n"
            "{\n"
            '  "headline": "Punchy 3-7 word title for the graphic card",\n'
            '  "body_text": "2-4 sharp sentences (max 280 chars) printed on the image card",\n'
            '  "caption": "Instagram caption (max 400 chars) referencing 1-2 specific things you saw, '
            'with 2-4 subtle hashtags at the end",\n'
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
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=600,
            temperature=0.9,
            model=self.brain_model,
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
