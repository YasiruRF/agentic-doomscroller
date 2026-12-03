# Agentic Doomscroller

An AI that doomscrolls Instagram Reels so you don't have to — and has opinions about it.

It drives a real Chromium browser with a visible, human-like cursor, watches each reel (several
frames, caption, audio name), decides in character whether to skip, like, comment or save, and
streams everything live to a dashboard where you can take control at any time.

> ⚠️ **Use a dedicated or burner Instagram account.** Automating Instagram is against its Terms of
> Use and accounts can be rate-limited or banned. Keep **Dry run** on until you trust it. This project
> is for research and entertainment.

## Features

- **Live view** — the browser is streamed to the dashboard (CDP screencast over WebSocket). Click
  **Take control** to drive it yourself (log in, solve a captcha), **Hand to AI** to give it back.
- **Persistent login** — a real browser profile (`data/ig_profile`), so you log in once.
- **Reels agent** — opens Reels, watches each one, decides how long to watch, likes / comments /
  saves, then swipes (ArrowDown with wheel fallback).
- **Eyes + brain** — locally, a small vision model describes the clip and a text model writes the
  personality. Hosted models do both in one call.
- **Any model** — local Ollama, Claude, OpenAI, OpenRouter, NVIDIA NIM, or any OpenAI-compatible
  server (Groq, Together, Gemini, Mistral, LM Studio, vLLM, llama.cpp…).
- **Token-efficient** — stable prompt prefixes (prompt caching on every backend), schema-constrained
  short outputs, per-reel decision cache, per-call token/latency stats in the UI.
- **Memory & personas** — long-term topic memory, in-session callbacks, an end-of-session "dispatch"
  post card it can publish.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/YasiruRF/agentic-doomscroller.git
cd agentic-doomscroller
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # pick a provider, add a key if needed
uvicorn app.main:app --port 8000
```

Open http://localhost:8000 → **Open browser** → **Take control** → log into Instagram in the live
view (or in the Chromium window) → **Hand to AI** → **Start Doomscroll**.

If reels play as black/unsupported video, install Google Chrome and set `BROWSER_CHANNEL=chrome`
(Playwright's bundled Chromium lacks H.264).

## Choosing a model

| Provider | `LLM_PROVIDER` | Setup |
|---|---|---|
| Local (Ollama) | `local` | `ollama pull smolvlm2` (eyes) + `ollama pull qwen2.5` (brain). Free, private. |
| Claude | `anthropic` | `ant auth login`, or set `ANTHROPIC_API_KEY`. Default `claude-opus-5-5`. |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` (free vision models available) |
| NVIDIA NIM | `nvidia` | `NVIDIA_API_KEY` |
| Anything OpenAI-compatible | `custom` | `CUSTOM_BASE_URL`, `CUSTOM_MODEL`, optional `CUSTOM_API_KEY` |

You can also switch provider/model in the dashboard.

### Tuning speed vs. personality

```bash
python scripts/optimize.py --provider local                     # latency + tokens per reel
python scripts/optimize.py --provider local --compare-placement # brain on GPU/CPU split vs CPU-only
python scripts/optimize.py --provider local --brain ""          # single-model fast mode
```

Reference numbers on a 4 GB laptop GPU (RTX 3050): `smolvlm2 + qwen2.5:7b` ≈ 16 s/reel and genuinely
funny; `smolvlm2` alone ≈ 2 s/reel but bland. A brain that fits in VRAM next to the vision model (e.g.
`qwen2.5:3b`) avoids model swapping and is the best local middle ground.

### Checking Instagram selectors

Instagram changes its page often. With the server stopped:

```bash
python scripts/check_actions.py              # read-only: are Like / Comment / Save found?
python scripts/check_actions.py --toggle --comments   # click & undo, open/close comments (never posts)
```

## Project layout

```
app/
  main.py      FastAPI: dashboard, SSE events, /ws/viewport live view, control handoff
  agent.py     the reels loop: watch -> decide -> act -> swipe
  browser.py   Playwright: persistent profile, screencast, human-like cursor, reel actions
  llm.py       provider-agnostic client (OpenAI-compatible, Ollama, Claude) + caching/usage
  system1.py   optional fast local pre-filter (WIP, see llm/README.md)
  config.py    providers, personas, env settings
  memory.py    SQLite memory: sessions, events, obsessions
static/index.html   the dashboard
scripts/            optimize.py, check_actions.py
llm/                local model weights (git-ignored)
```

## Contributing

PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues: new personas, selector
fixes, wiring the System 1 model, new providers.

## License

[MIT](LICENSE)
