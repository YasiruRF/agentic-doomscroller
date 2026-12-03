#!/usr/bin/env python3
"""Tune like/comment thresholds from logged reels (data/reels.jsonl) and your thumbs up/down.

  python scripts/tune.py          # show what would change
  python scripts/tune.py --apply  # write data/preferences.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.tuning import tune  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    print(json.dumps(tune(apply=ap.parse_args().apply), indent=2, ensure_ascii=False))
