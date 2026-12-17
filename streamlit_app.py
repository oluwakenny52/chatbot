"""
Multi-model Streamlit chat: OpenAI + Google Gemini.

Modes
-----
single  : one provider answers
duel    : both answer the same prompt, side by side
debate  : both answer, read each other, rebut for N rounds, then a synthesizer
          writes the final answer

Every reasoning/thinking stream is shown live in a collapsible panel.

Local run:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
from datetime import datetime

import requests
import streamlit as st
import streamlit.components.v1 as components
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="Multi-model Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

DEFAULT_SYSTEM_PROMPT = (
    "You are a rigorous, helpful assistant. Be concise and direct. "
    "State assumptions, flag uncertainty, and use markdown when it helps."
)

PROVIDERS: dict[str, dict] = {
    "openai": {
        "label": "OpenAI",
        "avatar": "🟩",
        "models": {
            "gpt-4o-mini": {"label": "gpt-4o-mini · fast & cheap", "in": 0.15, "out": 0.60},
            "gpt-4o": {"label": "gpt-4o · strong general model", "in": 2.50, "out": 10.00},
            "gpt-4.1-mini": {"label": "gpt-4.1-mini · balanced", "in": 0.40, "out": 1.60},
            "gpt-4.1": {"label": "gpt-4.1 · high quality", "in": 2.00, "out": 8.00},
        },
    },
    "gemini": {
        "label": "Google Gemini",
        "avatar": "💠",
        "models": {
            "gemini-flash-latest": {"label": "gemini-flash-latest · fast, thinks", "in": 0.30, "out": 2.50},
            "gemini-2.5-flash": {"label": "gemini-2.5-flash", "in": 0.30, "out": 2.50},
            "gemini-2.5-pro": {"label": "gemini-2.5-pro · deepest", "in": 1.25, "out": 10.00},
            "gemini-2.5-flash-lite": {"label": "gemini-2.5-flash-lite · cheapest", "in": 0.10, "out": 0.40},
        },
    },
}

MODES = {
    "single": "Single model",
    "duel": "Both in parallel",
    "debate": "Debate, then synthesize",
}

HISTORY_CHOICES = [5, 10, 20, 40]


class ProviderError(Exception):
    """Raised when a provider returns a non-retryable failure."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def secret(name: str, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default


def as_bool(value, default=False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def init_state() -> None:
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("usage", {"openai": {"prompt": 0, "completion": 0},
                                          "gemini": {"prompt": 0, "completion": 0}})
    st.session_state.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)


def build_openai_client(api_key: str, base_url: str | None) -> OpenAI:
    kwargs: dict = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def scroll_to_bottom() -> None:
    components.html(
        """
        <script>
        const doc = window.parent.document;
        for (const sel of ['section.main','[data-testid="stAppViewContainer"]','[data-testid="stMain"]']) {
            const el = doc.querySelector(sel);
            if (el) el.scrollTop = el.scrollHeight;
        }
        window.parent.scrollTo(0, doc.body.scrollHeight);
        </script>
        """,
        height=0,
    )


def is_reasoning_model(model: str) -> bool:
    return model.split("-")[0] in {"o1", "o3", "o4"}


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, ProviderError):
        return str(exc)
    if isinstance(exc, AuthenticationError):
        return "Invalid OpenAI key."
    if isinstance(exc, PermissionDeniedError):
        return "This OpenAI key can't access that model."
    if isinstance(exc, RateLimitError):
        return "OpenAI rate limit or quota hit."
    if isinstance(exc, APIConnectionError):
        return "Couldn't reach OpenAI."
    if isinstance(exc, BadRequestError):
        return f"OpenAI rejected the request: {exc}"
    if isinstance(exc, APIError):
        return f"OpenAI API error: {exc}"
    return f"{type(exc).__name__}: {exc}"


def cost_of(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = PROVIDERS[provider]["models"].get(model, {"in": 0.0, "out": 0.0})
    return prompt_tokens / 1_000_000 * prices["in"] + completion_tokens / 1_000_000 * prices["out"]


def add_usage(provider: str, prompt_tokens: int, completion_tokens: int) -> None:
    bucket = st.session_state.usage[provider]
    bucket["prompt"] += prompt_tokens or 0
    bucket["completion"] += completion_tokens or 0


# --------------------------------------------------------------------------- #
# Transcript building
# --------------------------------------------------------------------------- #


def prior_context(limit: int) -> str:
    """Flatten earlier turns into a compact context block."""
    turns = st.session_state.turns[-limit:]
    if not turns:
        return ""
    lines = ["### Conversation so far"]
    for t in turns:
        lines.append(f"User: {t['user']}")
        for e in t["responses"]:
            lines.append(f"{PROVIDERS[e['provider']]['label']}: {e['content']}")
        if t.get("final"):
            lines.append(f"Final answer: {t['final']}")
    return "\n\n".join(lines)


def openai_messages(system: str, context: str, transcript: list[dict], provider: str,
                    instruction: str) -> list[dict]:
    body = instruction
    if context:
        body = f"{context}\n\n---\n\n{instruction}"
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": body}]
    for e in transcript:
        role = "assistant" if e["provider"] == provider else "user"
        text = e["content"]
        if e["provider"] != provider:
            text = f"{PROVIDERS[e['provider']]['label']} said:\n{text}"
        if messages[-1]["role"] == role:
            messages[-1]["content"] += f"\n\n{text}"
        else:
            messages.append({"role": role, "content": text})
    return messages


def gemini_contents(context: str, transcript: list[dict], provider: str,
                    instruction: str) -> list[dict]:
    body = instruction
    if context:
        body = f"{context}\n\n---\n\n{instruction}"
    contents = [{"role": "user", "parts": [{"text": body}]}]
    for e in transcript:
        role = "model" if e["provider"] == provider else "user"
        text = e["content"]
        if e["provider"] != provider:
            text = f"{PROVIDERS[e['provider']]['label']} said:\n{text}"
        if contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += f"\n\n{text}"
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    return contents


# --------------------------------------------------------------------------- #
# Streaming engines
# --------------------------------------------------------------------------- #


def stream_openai(api_key: str, base_url: str | None, model: str, messages: list[dict],
                  temperature: float, max_tokens: int, top_p: float):
    client = build_openai_client(api_key, base_url)
    kwargs: dict = {"model": model, "messages": messages, "stream": True}
    if is_reasoning_model(model):
        kwargs["max_completion_tokens"] = max_tokens
    else:
        kwargs["temperature"] = temperature
        kwargs["max_tokens"] = max_tokens
        if top_p < 1.0:
            kwargs["top_p"] = top_p

    try:
        stream = client.chat.completions.create(stream_options={"include_usage": True}, **kwargs)
    except (BadRequestError, TypeError):
        stream = client.chat.completions.create(**kwargs)

    for chunk in stream:
        usage = getattr(chunk, "usage", None)
        if usage:
            yield "usage", (getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))
            continue
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta is None:
            continue
        reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if reasoning:
            yield "thinking", reasoning
        if delta.content:
            yield "text", delta.content


def stream_gemini(api_key: str, model: str, system: str, contents: list[dict],
                  temperature: float, max_tokens: int, top_p: float, show_thinking: bool):
    url = f"{GEMINI_BASE}/models/{model}:streamGenerateContent?alt=sse"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    gen_cfg: dict = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if top_p < 1.0:
        gen_cfg["topP"] = top_p
    if show_thinking:
        gen_cfg["thinkingConfig"] = {"includeThoughts": True}

    body = {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": system}]},
        "generationConfig": gen_cfg,
    }

    def post():
        return requests.post(url, headers=headers, json=body, stream=True, timeout=(20, 300))

    resp = post()
    if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
        gen_cfg.pop("thinkingConfig")
        body["generationConfig"] = gen_cfg
        resp = post()

    if resp.status_code != 200:
        detail = resp.text[:300]
        if resp.status_code in (401, 403):
            raise ProviderError("Gemini key rejected (401/403). Check GEMINI_API_KEY.")
        if resp.status_code == 429:
            raise ProviderError("Gemini rate limit hit.")
        raise ProviderError(f"Gemini error {resp.status_code}: {detail}")

    for raw in resp.iter_lines(decode_unicode=True):
        if not raw:
            continue
        line = raw.decode() if isinstance(raw, bytes) else raw
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue

        meta = payload.get("usageMetadata")
        if meta:
            yield "usage", (meta.get("promptTokenCount", 0), meta.get("candidatesTokenCount", 0))

        for cand in payload.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                text = part.get("text")
                if not text:
                    continue
                if part.get("thought"):
                    yield "thinking", text
                else:
                    yield "text", text


# --------------------------------------------------------------------------- #
# Turn execution
# --------------------------------------------------------------------------- #


def call_provider(provider: str, settings: dict, transcript: list[dict], instruction: str,
                  container) -> dict:
    """Stream one model's reply into `container`; return the stored entry."""
    context = settings["context"]
    model = settings["models"][provider]
    system = settings["system_prompt"]
    entry = {"provider": provider, "model": model, "content": "", "thinking": ""}

    with container:
        st.caption(f"**{PROVIDERS[provider]['avatar']} {PROVIDERS[provider]['label']}** · `{model}`")
        think_ph = st.empty()
        text_ph = st.empty()
        try:
            if provider == "openai":
                stream = stream_openai(
                    settings["openai_key"], settings["openai_base"], model,
                    openai_messages(system, context, transcript, provider, instruction),
                    settings["temperature"], settings["max_tokens"], settings["top_p"],
                )
            else:
                stream = stream_gemini(
                    settings["gemini_key"], model, system,
                    gemini_contents(context, transcript, provider, instruction),
                    settings["temperature"], settings["max_tokens"], settings["top_p"],
                    settings["show_thinking"],
                )

            for kind, value in stream:
                if kind == "thinking":
                    entry["thinking"] += value
                    think_ph.markdown(
                        f"🧠 *thinking…*\n\n> {entry['thinking'].replace(chr(10), chr(10) + '> ')}"
                    )
                elif kind == "text":
                    entry["content"] += value
                    text_ph.markdown(entry["content"] + "▌")
                elif kind == "usage":
                    add_usage(provider, value[0], value[1])

            text_ph.markdown(entry["content"] or "_(empty response)_")
            if not entry["thinking"]:
                think_ph.empty()
        except Exception as exc:  # noqa: BLE001
            message = friendly_error(exc)
            think_ph.empty()
            text_ph.error(message, icon="🚨")
            entry["content"] = f"⚠️ {message}"
            entry["error"] = True

    return entry


def run_turn(settings: dict, prompt: str) -> None:
    turn = {"user": prompt, "responses": [], "final": None}
    st.session_state.turns.append(turn)

    participants = settings["participants"]
    context = settings["context"]
    rounds = settings["rounds"] if settings["mode"] == "debate" else 1

    for rnd in range(rounds):
        for provider in participants:
            if rnd == 0:
                instruction = prompt
            else:
                instruction = (
                    f"Round {rnd + 1}. You already answered the question above and can read "
                    f"the other model's reply. Point out where it is wrong or incomplete, "
                    f"correct your own answer, and give your improved best answer. "
                    f"Do not restate the whole conversation."
                )
            with st.chat_message("assistant", avatar=PROVIDERS[provider]["avatar"]):
                box = st.container()
            entry = call_provider(provider, settings, turn["responses"], instruction, box)
            entry["round"] = rnd + 1
            turn["responses"].append(entry)
            st.session_state.turns[-1] = turn

    if settings["mode"] == "debate" and len(participants) > 1:
        synth = settings["synthesizer"]
        st.markdown("### 🏁 Synthesis")
        with st.chat_message("assistant", avatar="⚖️"):
            box = st.container()
        instruction = (
            "You are the synthesizer. Below are answers and rebuttals from other models. "
            "Produce one clean final answer: take what is correct, drop what is wrong, "
            "resolve contradictions, and note any remaining uncertainty. Address the user directly."
        )
        entry = call_provider(synth, settings, turn["responses"], instruction, box)
        turn["final"] = entry["content"]
        st.session_state.turns[-1] = turn


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("⚙️ Setup")

        openai_key = secret("OPENAI_API_KEY") or ""
        gemini_key = secret("GEMINI_API_KEY") or ""
        gemini_enabled = as_bool(secret("GEMINI_ENABLED"), True)
        env_gemini_model = secret("GEMINI_MODEL")

        if openai_key:
            st.success("OpenAI key loaded", icon="🟩")
        else:
            openai_key = st.text_input("OpenAI API key", type="password", placeholder="sk-...")

        if not gemini_enabled:
            st.info("Gemini disabled in secrets", icon="💠")
        elif gemini_key:
            st.success("Gemini key loaded", icon="💠")
        else:
            gemini_key = st.text_input("Gemini API key", type="password", placeholder="AQ...")

        have = {"openai": bool(openai_key), "gemini": bool(gemini_key) and gemini_enabled}

        st.divider()
        st.header("🧭 Mode")
        mode = st.radio("How should the models work?", list(MODES),
                        format_func=lambda m: MODES[m], horizontal=False)

        participants = []
        if mode == "single":
            only = st.radio("Provider", [p for p in PROVIDERS if have[p]] or list(PROVIDERS),
                            format_func=lambda p: PROVIDERS[p]["label"], horizontal=True)
            participants = [only]
        else:
            st.caption("Participants")
            for p in PROVIDERS:
                if have[p]:
                    if st.checkbox(PROVIDERS[p]["label"], value=True, key=f"part-{p}"):
                        participants.append(p)

        st.divider()
        st.header("🤖 Models")
        models: dict[str, str] = {}
        for p in PROVIDERS:
            names = list(PROVIDERS[p]["models"])
            if p == "gemini" and env_gemini_model:
                default = env_gemini_model if env_gemini_model in names else names[0]
            else:
                default = names[0]
            models[p] = st.selectbox(
                PROVIDERS[p]["label"],
                names,
                index=names.index(default),
                format_func=lambda m, p=p: PROVIDERS[p]["models"][m]["label"],
                key=f"model-{p}",
            )

        with st.expander("Advanced", expanded=False):
            temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
            top_p = st.slider("Top-p", 0.1, 1.0, 1.0, 0.05)
            max_tokens = st.slider("Max output tokens", 128, 4096, 1200, 128)
            history = st.select_slider("Turns of context", HISTORY_CHOICES, value=10)
            show_thinking = st.toggle("Show thinking", value=True)
            rounds = st.slider("Debate rounds", 1, 3, 2, disabled=mode != "debate")
            synthesizer = st.selectbox(
                "Synthesizer", participants or list(PROVIDERS),
                format_func=lambda p: PROVIDERS[p]["label"], disabled=mode != "debate",
            )

        system_prompt = st.text_area("System prompt", key="system_prompt", height=110)

        st.divider()
        u = st.session_state.usage
        total = sum(b["prompt"] + b["completion"] for b in u.values())
        est = sum(cost_of(p, models[p], b["prompt"], b["completion"]) for p, b in u.items())
        st.caption(f"{len(st.session_state.turns)} turns · {total:,} tokens · ~${est:.4f}")

        if st.button("🧹 Clear chat", use_container_width=True,
                     disabled=not st.session_state.turns):
            st.session_state.turns = []
            st.session_state.usage = {"openai": {"prompt": 0, "completion": 0},
                                      "gemini": {"prompt": 0, "completion": 0}}
            st.rerun()

        if st.session_state.turns:
            st.download_button(
                "⬇️ Export transcript",
                data=json.dumps(st.session_state.turns, indent=2),
                file_name=f"chat-{datetime.now():%Y%m%d-%H%M%S}.json",
                mime="application/json",
                use_container_width=True,
            )

    return {
        "openai_key": openai_key.strip(),
        "openai_base": (secret("OPENAI_BASE_URL") or "").strip() or None,
        "gemini_key": gemini_key.strip(),
        "models": models,
        "mode": mode,
        "participants": participants,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "context": prior_context(history),
        "show_thinking": show_thinking,
        "rounds": rounds,
        "synthesizer": synthesizer,
        "system_prompt": system_prompt.strip() or DEFAULT_SYSTEM_PROMPT,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def render_entry(entry: dict) -> None:
    provider = entry["provider"]
    with st.chat_message("assistant", avatar=PROVIDERS[provider]["avatar"]):
        st.caption(f"**{PROVIDERS[provider]['label']}** · `{entry['model']}` · round {entry.get('round', 1)}")
        if entry.get("thinking"):
            with st.expander("🧠 Thinking", expanded=False):
                st.markdown(entry["thinking"])
        st.markdown(entry["content"])


def main() -> None:
    init_state()
    st.title("🧠 Multi-model Chatbot")
    st.caption("OpenAI + Gemini. Switch, run them side by side, or let them debate and synthesize.")

    settings = render_sidebar()

    if not any(settings["participants"]):
        st.info("Add at least one API key and pick a provider.", icon="🗝️")
        return

    for turn in st.session_state.turns:
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(turn["user"])
        for entry in turn["responses"]:
            render_entry(entry)
        if turn.get("final"):
            st.markdown("---")
            st.markdown("### 🏁 Final answer")
            st.markdown(turn["final"])

    if prompt := st.chat_input("Send a message…"):
        run_turn(settings, prompt)
        st.rerun()

    if st.session_state.turns:
        if st.button("🔄 Regenerate last turn"):
            last = st.session_state.turns.pop()
            st.session_state.turns.append({"user": last["user"], "responses": [], "final": None})
            run_turn(settings, last["user"])
            st.rerun()

    scroll_to_bottom()


if __name__ == "__main__":
    main()
