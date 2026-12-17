# 🧠 Multi-model Chatbot

Version 1.0

Streamlit chat over Venice, SambaNova, Cloudflare Workers AI, OpenAI, Google
Gemini, Groq, OpenRouter, Ollama Cloud and a local Ollama fallback. Models
answer alone, answer side by side, or run a reasoning pipeline: plan, answer,
cross-review, revise, judge.

## Getting API keys

| Provider | Cost | Card | Where |
|---|---|---|---|
| Venice | free tier, uncensored | no | https://venice.ai/settings/api |
| SambaNova | free, 20 req/day | no | https://cloud.sambanova.ai |
| Cloudflare Workers AI | free neurons/day | no | https://dash.cloudflare.com |
| Groq | free tier | no | https://console.groq.com/keys |
| OpenRouter | free `:free` models | no | https://openrouter.ai/keys |
| Google Gemini | free tier | no | https://aistudio.google.com/apikey |
| Ollama Cloud | starter credits | no | https://ollama.com/settings/keys |
| OpenAI | paid | yes | https://platform.openai.com/account/api-keys |
| Ollama local | free, own machine | no | https://ollama.com |

One working key is enough.

## Cloudflare setup

Needs both `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`. The token needs
the **Workers AI** permission. The account ID is the 32-character hex string on
the dashboard overview page.

## Unrestricted mode

The toggle strips disclaimers and hedging. Real uncensored output comes from the
model: `venice-uncensored` or `deepseek-v4-1-flash-1017-uncensored` on Venice.

## Deploy

Paste keys into **Settings → Secrets** on share.streamlit.io.

## Local run

1. `pip install -r requirements.txt`
2. Fill `.streamlit/secrets.toml`
3. `streamlit run streamlit_app.py`
