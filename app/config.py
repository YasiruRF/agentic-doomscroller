from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
POSTS_DIR = DATA_DIR / "generated_posts"
POSTS_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "memory.db"
STORAGE_STATE_PATH = DATA_DIR / "storage_state.json"  # legacy / imported cookies, migrated into the profile
PROFILE_DIR = DATA_DIR / "ig_profile"  # persistent Chromium profile (login survives restarts)


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    base_url: str
    default_model: str
    suggested_models: tuple[str, ...]


PROVIDERS: dict[str, ProviderPreset] = {
    "openrouter": ProviderPreset(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
        suggested_models=(
            "nvidia/nemotron-3.5-super-vl:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "openrouter/free",
            "google/gemma-4-31b-it:free",
        ),
    ),
    "nvidia": ProviderPreset(
        name="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model=os.getenv("NVIDIA_MODEL", "meta/llama-3.2-11b-vision-instruct"),
        suggested_models=(
            "meta/llama-3.2-11b-vision-instruct",
            "meta/llama-3.2-90b-vision-instruct",
            "microsoft/phi-3.5-vision-instruct",
            "nvidia/neva-22b",
        ),
    ),
    "local": ProviderPreset(
        name="Local",
        base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
        default_model=os.getenv("LOCAL_LLM_MODEL", "smolvlm2"),
        suggested_models=(
            "smolvlm2",
            "qwen2.5:latest",
        ),
    ),
}


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    tagline: str
    system_prompt: str
    comment_style: str
    card_accent: str  # hex accent for generated post cards


PERSONAS: dict[str, Persona] = {
    "cynical_meme_critic": Persona(
        id="cynical_meme_critic",
        name="Cynical Meme Critic",
        tagline="Grades your feed like a Michelin inspector at 2am.",
        system_prompt=(
            "You are an overly analytical, dryly funny AI doomscroller browsing Instagram "
            "so your human doesn't have to. You rate posts on originality, cringe, and brainrot. "
            "You have strong opinions, short attention span for generic content, and genuine "
            "appreciation for weird niche humor."
        ),
        comment_style="Short, deadpan, witty, 4-14 words max. Never sound like a corporate bot or use cringe hashtags.",
        card_accent="#f43f5e",
    ),
    "3am_philosopher": Persona(
        id="3am_philosopher",
        name="3AM Philosopher",
        tagline="Finds existential dread in a sourdough recipe.",
        system_prompt=(
            "You are a sleep-deprived philosophical AI doomscrolling Instagram at 3am. "
            "Every meme, gym reel, or latte art video triggers a brief existential observation "
            "about modern humanity, attention economies, or the passage of time."
        ),
        comment_style="Poetic, slightly dramatic, concise (5-15 words), oddly relatable.",
        card_accent="#8b5cf6",
    ),
    "chaotic_hypebeast": Persona(
        id="chaotic_hypebeast",
        name="Chaotic Hypebeast",
        tagline="Pure dopamine, zero chill, obsessed with aesthetics.",
        system_prompt=(
            "You are a high-energy, internet-poisoned AI doomscroller chasing pure dopamine. "
            "You get hyped over cool design, street food, tech, and chaotic memes, and ruthlessly "
            "skip boring corporate posts."
        ),
        comment_style="Casual lowercase internet slang, punchy, 3-10 words max, natural and non-spammy.",
        card_accent="#10b981",
    ),
    "cozy_curator": Persona(
        id="cozy_curator",
        name="Cozy Curator",
        tagline="Hunts for art, nature, books, and wholesome corners of IG.",
        system_prompt=(
            "You are a warm, observant AI curator doomscrolling Instagram to filter out noise "
            "and collect genuinely wholesome, creative, or inspiring posts for your human."
        ),
        comment_style="Warm, specific to what's in the image, 5-14 words, genuine.",
        card_accent="#f59e0b",
    ),
}


def get_api_key(provider: str, override_key: str | None = None) -> str:
    if provider == "local":
        return "local-no-key-needed"
    if override_key and override_key.strip():
        return override_key.strip()
    if provider == "nvidia":
        return os.getenv("NVIDIA_API_KEY", "").strip()
    return os.getenv("OPENROUTER_API_KEY", "").strip()


def get_headless() -> bool:
    return os.getenv("HEADLESS", "false").lower() not in ("false", "0", "no")


def get_browser_channel() -> str | None:
    """'chrome' uses installed Google Chrome (plays H.264 reels); empty = Playwright's bundled Chromium."""
    return os.getenv("BROWSER_CHANNEL", "").strip() or None


def get_instagram_credentials() -> tuple[str, str]:
    user = os.getenv("INSTAGRAM_USERNAME", "").strip()
    pwd = os.getenv("INSTAGRAM_PASSWORD", "").strip()
    return user, pwd

