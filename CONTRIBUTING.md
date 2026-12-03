# Contributing

Thanks for helping! This project is small and friendly; a short PR is always welcome.

## Ground rules

- `main` is protected: open a pull request from a branch or fork. Direct pushes are blocked.
- PRs need one approving review from a maintainer (see `.github/CODEOWNERS`) and a green CI run.
- Keep PRs focused: one feature or fix per PR.
- Be kind — see the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

Use the **Simulated** feed (no Instagram needed) for most UI/LLM work.

## Before you open a PR

```bash
python -m compileall -q app scripts      # what CI runs
python scripts/optimize.py --provider local --reels 3   # if you touched prompts/llm.py
python scripts/check_actions.py          # if you touched browser selectors (server stopped)
```

## Good places to start

- **Personas** (`app/config.py`): a persona is a system prompt, a comment style and ~15 example lines.
  Example lines matter far more than the description for small models. Keep humour about choices
  and trends, never about people's looks or identity.
- **Selectors** (`app/browser.py`): Instagram changes its DOM; fixes with a `check_actions.py` run are gold.
- **Providers** (`app/config.py`, `app/llm.py`): OpenAI-compatible servers need only a preset.
- **System 1** (`app/system1.py`, `llm/README.md`): wire the Laya classifier as a fast pre-filter.

## Rules for automation code

- Dry run must stay the default.
- No captcha solving, credential harvesting, mass-following/DM features, or detection-evasion beyond
  ordinary human-like pacing. PRs adding these will be closed.
- Never commit `.env`, `data/`, browser profiles or model weights.
