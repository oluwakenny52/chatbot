# 🧠 Multi-model Chatbot

Streamlit chat over OpenAI and Google Gemini with three modes: single model,
both in parallel, and a debate mode where the two read each other's reasoning,
rebut for N rounds, and a synthesizer writes the final answer. All thinking
streams are shown live.

## Local run

1. `pip install -r requirements.txt`
2. Create `.streamlit/secrets.toml` with `OPENAI_API_KEY` and `GEMINI_API_KEY`.
3. `streamlit run streamlit_app.py`

## Deploy

Push the repo without `secrets.toml`, then paste the same TOML into
**Settings → Secrets** on share.streamlit.io.
