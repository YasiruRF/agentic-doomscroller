#!/usr/bin/env python3
"""Benchmark the reel brain and recommend settings: latency, token usage and prompt-cache hits.

Runs a few synthetic reels (generated frames with on-screen text, no Instagram needed) through the
same code path the agent uses, then prints per-reel stats and a summary.

Examples:
  python scripts/optimize.py                          # local Ollama, default models
  python scripts/optimize.py --compare-placement      # local: brain on GPU/CPU split vs CPU-only
  python scripts/optimize.py --provider anthropic     # Claude (uses ANTHROPIC_API_KEY or `ant auth login`)
  python scripts/optimize.py --provider openai --model gpt-5-mini
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from PIL import Image, ImageDraw  # noqa: E402

from app.config import PERSONAS, get_api_key  # noqa: E402
from app.llm import LLMClient  # noqa: E402

REELS = [
    ("gymbro_alpha", "5am routine #grind", ["5:00 AM ICE BATH", "5:30 JOURNAL ABOUT WINNING", "6:00 RAW EGGS", "6:30 STILL TIRED"]),
    ("hustle_daily", "morning mindset", ["I WAKE UP AT 4AM", "NO EXCUSES", "BUY MY COURSE", "LINK IN BIO"]),
    ("cat_chaos", "he did NOT like the vacuum", ["CAT SITTING", "VACUUM TURNS ON", "CAT LAUNCHES", "CAT ON FRIDGE"]),
    ("chef_lux", "24k gold burger", ["BURGER", "GOLD LEAF", "MORE GOLD LEAF", "$400"]),
    ("tiny_speeches", "my son's TED talk", ["TODDLER AT PODIUM", "POINTS AT CROWD", "SAYS 'BANANA'", "APPLAUSE"]),
]


def frame(text: str, shade: int) -> bytes:
    im = Image.new("RGB", (360, 640), (30 + shade * 25, 30, 60))
    ImageDraw.Draw(im).text((20, 300), text, fill="white")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=75)
    return buf.getvalue()


async def run(args: argparse.Namespace, label: str) -> dict[str, float]:
    client = LLMClient(args.provider, get_api_key(args.provider), args.model)
    if args.brain is not None:
        client.brain_model = args.brain or None
    persona = PERSONAS[args.persona]
    recent: list[str] = []
    rows = []
    print(f"\n== {label}: provider={args.provider} eyes={client.model} brain={client.brain_model or '(same)'}")
    for i, (author, caption, texts) in enumerate(REELS[: args.reels]):
        frames = [frame(t, n) for n, t in enumerate(texts[: args.frames])]
        d = await client.evaluate_post(
            persona=persona, memory_brief="(none)", dopamine=50, author=author,
            caption=caption, frames=frames, recent=recent,
        )
        u = client.take_usage()
        recent.append(f"@{author}: {d['visual_summary'][:120]} -> you thought: {d['thought'][:120]}")
        rows.append(u)
        print(
            f"  reel {i + 1}: {u['seconds']:5.1f}s  {u['calls']} calls  in={u['tokens_in']:5d} "
            f"out={u['tokens_out']:4d} cached={u['cached_in']:5d}  {d['action']:<16} {d['thought'][:70]}"
        )
    # First reel includes model load/cache warm-up; steady state is what the agent feels.
    steady = rows[1:] or rows
    summary = {
        "s_per_reel": statistics.mean(r["seconds"] for r in steady),
        "tokens_in": statistics.mean(r["tokens_in"] for r in steady),
        "tokens_out": statistics.mean(r["tokens_out"] for r in steady),
        "cached_in": statistics.mean(r["cached_in"] for r in steady),
    }
    print(
        f"  steady state: {summary['s_per_reel']:.1f}s/reel, {summary['tokens_in']:.0f} in / "
        f"{summary['tokens_out']:.0f} out tokens, {summary['cached_in']:.0f} cached"
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "local"))
    ap.add_argument("--model", default=None, help="vision model (default: provider default)")
    ap.add_argument("--brain", default=None, help="local only: text model for personality ('' = none)")
    ap.add_argument("--persona", default="sarcastic_roaster")
    ap.add_argument("--reels", type=int, default=4)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--compare-placement", action="store_true",
                    help="local only: compare brain on GPU/CPU split vs CPU-only (LOCAL_BRAIN_GPU_LAYERS=0)")
    args = ap.parse_args()

    if not args.compare_placement:
        await run(args, "benchmark")
        return

    os.environ.pop("LOCAL_BRAIN_GPU_LAYERS", None)
    split = await run(args, "A: brain split GPU/CPU (models swap in VRAM)")
    os.environ["LOCAL_BRAIN_GPU_LAYERS"] = "0"
    cpu = await run(args, "B: brain CPU-only (vision model stays on GPU, no swapping)")
    best = "0" if cpu["s_per_reel"] < split["s_per_reel"] else ""
    print("\nRecommendation for .env:")
    print(f"  LOCAL_BRAIN_GPU_LAYERS={best}   # {'CPU-only brain' if best else 'leave unset (split)'} was faster")


if __name__ == "__main__":
    asyncio.run(main())
