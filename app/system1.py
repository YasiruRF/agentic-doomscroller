"""System 1: an optional fast, local pre-filter that runs before the LLM ("System 2").

Idea (dual-process thinking): a small classifier makes the cheap, obvious calls in milliseconds
(e.g. "boring ad -> skip, 2 seconds") and only escalates interesting reels to the LLM. That saves
most LLM calls on a typical feed.

The intended model is Laya (`llm/laya-multilingual`, an mmBERT-base encoder with an RL decision head
that can choose an action or "escalate"). It needs PyTorch + transformers, which are optional
dependencies, and its loader is not written yet - so `prefilter` currently always escalates (returns
None). See llm/README.md for the plan and how to contribute it.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

MODEL_DIR = Path(os.getenv("SYSTEM1_MODEL_DIR", Path(__file__).resolve().parent.parent / "llm" / "laya-multilingual"))


class System1:
    def __init__(self) -> None:
        self.enabled = os.getenv("SYSTEM1_ENABLED", "false").lower() in ("1", "true", "yes")
        self.available = (
            self.enabled
            and (MODEL_DIR / "model.safetensors").exists()
            and importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    async def prefilter(self, text: str) -> dict[str, Any] | None:
        """Return a decision dict to short-circuit the LLM, or None to escalate to System 2."""
        if not self.available:
            return None
        # TODO(laya): load encoder + decision head from MODEL_DIR and map its action/escalate output
        # to {"action", "watch_seconds", "interest_score", "thought", ...}. Until then, always escalate.
        return None
