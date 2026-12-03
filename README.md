# Agentic Doomscroller

An autonomous, vision-powered AI doomscroller for Instagram that scrolls, reacts, likes, comments, remembers its obsessions across sessions, and designs + publishes original Instagram "Dispatch" posts talking about what it just scrolled through.

Built to run on free **OpenRouter** or **NVIDIA NIM** API keys inside a **Docker / Render** cloud sandbox with persistent memory.

---

## Features
- **OpenRouter & NVIDIA NIM Vision Brain**: Uses free vision-language models (with automatic text-only fallback) to actually *see* memes, photos, and Reels screenshots before deciding to skip, like, or comment.
- **Personas & Dopamine Engine**: Pick from 4 personas (*Cynical Meme Critic*, *3AM Philosopher*, *Chaotic Hypebeast*, *Cozy Curator*). Every post shifts the agent's dopamine meter and attention span.
- **Persistent SQLite Memory (`/data/memory.db`)**: Tracks recurring obsessions, past scroll events, comments, and sessions across restarts so the AI remembers yesterday's doomscroll.
- **Auto-Generated Instagram Posts**: At the end of each session, the agent synthesizes its scroll diary into a 1080x1080 editorial graphic card (rendered locally via Pillow — no paid image API needed) and publishes it (or saves it as a draft in Dry-Run mode).
- **Single-Port Remote IG Login**: Built-in interactive browser login modal inside the dashboard (click & type directly onto the cloud Chromium viewport, or paste an exported Playwright `storage_state.json`) — works cleanly over Render's single HTTP port.
- **Simulated Feed Mode**: Test your OpenRouter / NVIDIA NIM API key, dopamine loop, memory, and post generator in 5 seconds before even logging into Instagram.

---

## Quick Start (Local)

```bash
cp .env.example .env
# Add OPENROUTER_API_KEY or NVIDIA_API_KEY in .env

# Option 1: Docker Compose (recommended)
docker compose up --build
# Open http://localhost:8000

# Option 2: Python venv
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
uvicorn app.main:app --reload --port 8000
```

---

## Deploying to Render

1. Push this repo to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), click **New + -> Blueprint** and select this repository.
3. Render reads [`render.yaml`](render.yaml) automatically:
   - Builds the Playwright Docker container.
   - Mounts a persistent disk at `/data` for `memory.db`, `storage_state.json`, and generated post PNGs.
   - Prompts you for `OPENROUTER_API_KEY` and/or `NVIDIA_API_KEY`.
4. Once deployed, open your Render URL:
   - **Quick test**: Set Feed Mode to `Simulated (Test Key)` and hit **Start Doomscroll**.
   - **Live Instagram**: Click **Remote IG Login** (use a dedicated/burner account, not your main!), log in once, click **Save Session**, switch Feed Mode to `Live Instagram`, and hit **Start Doomscroll** whenever you want it to run.

> **Note on Render Free Tier:** Render's Free Web Service plan does not support Persistent Disks. If you want to test on the Free tier, change `plan: free` and remove the `disk:` block in `render.yaml` (just note that memory/cookies reset when the free container spins down). On Starter ($7/mo), `/data` stays persistent across restarts and deploys.

---

## Triggering On-Demand via API
You can also trigger a doomscroll remotely (e.g., from a phone shortcut or cron):

```bash
curl -X POST https://your-service.onrender.com/api/session/start \
  -H "Content-Type: application/json" \
  -d '{"provider":"openrouter","persona_id":"cynical_meme_critic","max_posts":8,"dry_run":true,"feed_mode":"instagram"}'
```
