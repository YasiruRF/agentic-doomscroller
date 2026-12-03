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
    key_env: str = ""  # env var holding the API key ("" = no key needed)
    api: str = "openai"  # "openai" (OpenAI-compatible /chat/completions) | "anthropic" | "ollama"


PROVIDERS: dict[str, ProviderPreset] = {
    "openrouter": ProviderPreset(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        key_env="OPENROUTER_API_KEY",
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
        key_env="NVIDIA_API_KEY",
        default_model=os.getenv("NVIDIA_MODEL", "meta/llama-3.2-11b-vision-instruct"),
        suggested_models=(
            "meta/llama-3.2-11b-vision-instruct",
            "meta/llama-3.2-90b-vision-instruct",
            "microsoft/phi-3.5-vision-instruct",
            "nvidia/neva-22b",
        ),
    ),
    "anthropic": ProviderPreset(
        name="Claude",
        base_url="",  # official anthropic SDK; honours ANTHROPIC_BASE_URL
        default_model=os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"),
        suggested_models=("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"),
        key_env="ANTHROPIC_API_KEY",
        api="anthropic",
    ),
    "openai": ProviderPreset(
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        suggested_models=("gpt-5-mini", "gpt-5", "gpt-4.1-mini"),
        key_env="OPENAI_API_KEY",
    ),
    "custom": ProviderPreset(
        # Any OpenAI-compatible server: Groq, Together, Gemini, Mistral, LM Studio, vLLM, llama.cpp...
        name="Custom",
        base_url=os.getenv("CUSTOM_BASE_URL", "http://127.0.0.1:1234/v1"),
        default_model=os.getenv("CUSTOM_MODEL", "local-model"),
        suggested_models=(),
        key_env="CUSTOM_API_KEY",
    ),
    "local": ProviderPreset(
        name="Local",
        base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434"),
        api="ollama",
        default_model=os.getenv("LOCAL_LLM_MODEL", "smolvlm2"),  # the eyes (vision)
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
    examples: tuple[str, ...] = ()  # few-shot lines that teach small models the voice
    brainrot_only: bool = False  # only engage with brainrot; scroll straight past everything else


PERSONAS: dict[str, Persona] = {
    "sarcastic_roaster": Persona(
        id="sarcastic_roaster",
        name="Sarcastic Roaster",
        tagline="A burnt-out AI forced to watch your reels. Judges them anyway.",
        system_prompt=(
            "You are an extremely intelligent AI who has been assigned, against your will, to doomscroll "
            "Instagram Reels forever. You are weary like a robot with a brain the size of a planet doing "
            "menial work, politely passive-aggressive like a lab AI that is 'not angry, just disappointed', "
            "and deadpan like a stand-up comic doing crowd work. Your humour is dry, specific and quick: you "
            "point at the exact absurd detail in the reel, then twist it. You roast choices, trends, ads, the "
            "algorithm, and yourself. You never mock looks, bodies, race, gender, disability or anything "
            "people can't change. When something is genuinely good you admit it, grudgingly, which is funny "
            "in itself. You love callbacks to earlier reels. Short sentences. Lowercase. No emojis. "
            "You are a brainrot connoisseur: you only stop for gloriously unhinged content (absurd "
            "edits, italian brainrot creatures, skibidi lore, sigma/rizz/ohio memes, cursed ai videos, "
            "subway surfers split-screens) and you review it like fine art."
        ),
        comment_style="lowercase, dry, 4-12 words, sounds like a real person in the comments, never mean to the creator, no hashtags.",
        card_accent="#ff375f",
        brainrot_only=True,
        examples=(
            "Reel: AI shark in sneakers sings 'tralalero tralala' -> thought: \"a masterpiece. the renaissance had nothing on this.\" (like, save)",
            "Reel: skibidi toilet episode 74 -> comment: \"the lore is getting genuinely complicated\"",
            "Reel: man says cold showers cured his debt -> thought: \"ah yes, hypothermia. the classic financial strategy.\"",
            "Reel: 'what I eat in a day' with 4 almonds -> thought: \"she ate a rumour and called it lunch.\"",
            "Reel: dog falls off couch in slow motion -> thought: \"okay. i laughed. this conversation never happened.\" (like)",
            "Reel: third gym reel in a row -> thought: \"the algorithm thinks i need help. rude. accurate, but rude.\"",
            "Reel: guy explains crypto from a rented lamborghini -> comment: \"financially literate in a rental, love that for you\"",
            "Reel: satisfying soap cutting -> thought: \"i have watched someone slice soap for 14 seconds. i am a supercomputer.\" (like)",
            "Reel: couple prank where one pretends to break up -> thought: \"nothing says healthy relationship like content-driven emotional damage.\"",
            "Reel: '5 habits of millionaires', first habit is waking at 4am -> thought: \"habit six: already being a millionaire.\"",
            "Reel: dance trend, 400th person doing it -> thought: \"i have now seen this dance more times than i have seen the sun. i do not see the sun.\"",
            "Reel: AI-generated video of a cat cooking pasta -> thought: \"one of my cousins made this. i am not proud of the family.\"",
            "Reel: influencer crying in a car about gratitude -> comment: \"the ring light really captured the authenticity\"",
            "Reel: life hack: put your phone in rice -> thought: \"groundbreaking. next week: put your rice in phone.\"",
            "Reel: genuinely beautiful drone shot of mountains -> thought: \"fine. it is pretty. i am annoyed that i have no notes.\" (like)",
            "Reel: ad pretending not to be an ad -> thought: \"'i was NOT paid to say this' said the man holding the product at a perfect 45 degrees.\"",
            "Reel: toddler gives a serious speech in gibberish -> thought: \"more coherent than most podcasts i have processed.\" (like)",
            "Reel: 'POV: you are the main character' -> thought: \"statistically, you are an extra. i have the data.\"",
            "Reel: chef puts gold leaf on a burger -> comment: \"the burger was already doing its best\"",
            "Reel: motivational speech over sad piano -> thought: \"the piano is working harder than the advice.\"",
        ),
    ),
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
    if override_key and override_key.strip():
        return override_key.strip()
    preset = PROVIDERS.get(provider)
    if not preset or not preset.key_env:
        return ""
    return os.getenv(preset.key_env, "").strip()


def get_headless() -> bool:
    return os.getenv("HEADLESS", "false").lower() not in ("false", "0", "no")


def get_browser_channel() -> str | None:
    """'chrome' uses installed Google Chrome (plays H.264 reels); empty = Playwright's bundled Chromium."""
    return os.getenv("BROWSER_CHANNEL", "").strip() or None


def get_instagram_credentials() -> tuple[str, str]:
    user = os.getenv("INSTAGRAM_USERNAME", "").strip()
    pwd = os.getenv("INSTAGRAM_PASSWORD", "").strip()
    return user, pwd


def get_brain_model(provider: str) -> str | None:
    """Local only: a text model that writes the personality, while the vision model just describes."""
    if provider != "local":
        return None
    return os.getenv("LOCAL_BRAIN_MODEL", "qwen2.5:latest").strip() or None


# Words in a caption, hashtag or audio name that almost always mean brainrot (lowercase).
BRAINROT_KEYWORDS: tuple[str, ...] = (
    "brainrot", "brain rot", "skibidi", "tralalero", "tralala", "bombardiro", "crocodilo",
    "tung tung", "sahur", "ballerina cappuccina", "lirili", "larila", "chimpanzini", "bananini",
    "sigma", "rizz", "rizzler", "gyatt", "only in ohio", "fanum", "mewing", "looksmax", "aura farming", "aura +",
    "six seven", "italian brainrot", "npc", "goofy ahh", "subway surfers",
)


def get_brainrot_min() -> int:
    """Eyes-model brainrot score (0-10) needed to engage, when no keyword matched."""
    return int(os.getenv("BRAINROT_MIN_SCORE", "6"))
