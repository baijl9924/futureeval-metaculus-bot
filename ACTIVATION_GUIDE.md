# 60-Second Activation Guide

This guide configures `futureeval-metaculus-bot` to run automatically via GitHub Actions or from a local shell.

## 1. Gather API credentials

1. Create or sign in to a Metaculus account at https://www.metaculus.com/ (use a dedicated bot account for MiniBench and FutureEval; review tournament rules before running automated submissions on Animal Futures `33016`).
2. Copy your token from Account Settings -> API token. Keep it private.
3. Choose an LLM provider key:
   - OpenAI-compatible (OpenAI, OpenRouter, Gemini OpenAI-compat, DeepSeek, Qwen): set `OPENAI_API_KEY` (or `LLM_API_KEY`), optionally `OPENAI_BASE_URL` and `LLM_MODELS` (comma-separated for multi-model ensembles).
   - Native Anthropic: set `ANTHROPIC_API_KEY` and optionally `ANTHROPIC_MODEL`.
4. Optional search keys (`TAVILY_API_KEY`, `EXA_API_KEY`, `SERPER_API_KEY`, `PERPLEXITY_API_KEY`, `ASKNEWS_API_KEY`). Without them, the bot uses free Wikipedia, Hacker News Algolia, arXiv, and DuckDuckGo Instant adapters.

## 2. Enable GitHub Actions automation

1. Open https://github.com/baijl9924/futureeval-metaculus-bot/settings/secrets/actions
2. Add repository secret `METACULUS_TOKEN`.
3. Add your chosen LLM secret (`OPENAI_API_KEY` or `LLM_API_KEY` or `ANTHROPIC_API_KEY`) plus optional `OPENAI_BASE_URL` and `LLM_MODELS`.
4. Open the Actions tab, select Forecast Schedule, and trigger a manual `workflow_dispatch` run with `mode=dry-run` first to inspect the uploaded `runs/latest.json` artifact.
5. Re-run with `mode=live` once outputs look solid. The daily cron (`0 14 * * *` UTC) stays in safe `dry-run` mode unless explicitly dispatched with `mode=live` and valid secrets.

## 3. Run locally

```bash
git clone https://github.com/baijl9924/futureeval-metaculus-bot.git
cd futureeval-metaculus-bot
python3 -m pip install -e .

# 1. Inspect open questions (no keys needed)
python3 -m futureeval scan --tournament 33016
python3 -m futureeval scan --tournament minibench --include-recent 10

# 2. Preview LLM forecasts without submitting
OPENAI_API_KEY=sk-... python3 -m futureeval run --tournament 33016 --dry-run --out runs/preview.json

# 3. Submit live forecasts with private rationale comments (add --public-comments if required)
METACULUS_TOKEN=... OPENAI_API_KEY=sk-... python3 -m futureeval run --tournament minibench --live --extremize-d 0.8
```

Useful flags:
- `--max-questions N` limits how many questions run in one batch.
- `--force` re-submits even when `my_forecasts.latest` already holds an active forecast.
- `--no-research` skips external web adapters.
- `--tournament spring-2027` resolves the Spring 2027 FutureEval slug automatically once Metaculus publishes it (scheduled for 2027-01-25).
