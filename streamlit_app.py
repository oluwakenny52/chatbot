"""
Multi-model Streamlit chat: Venice, SambaNova, Cloudflare Workers AI, OpenAI,
Google Gemini, Groq, OpenRouter, Ollama Cloud, and a local Ollama fallback.

Version 1.0

Modes
-----
single  : one provider answers
duel    : several answer the same prompt, side by side
debate  : reasoning pipeline — plan, answer, cross-review, revise, judge

Reasoning depth (debate mode)
-----------------------------
1 : answer only
2 : answer, then every model cross-reviews and revises its own answer
3 : private plan first, then the full pipeline
"""

from __future__ import annotations

import json
import time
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

APP_VERSION = "1.0"

st.set_page_config(
    page_title="Multi-model Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

VENICE_BASE = "https://api.venice.ai/api/v1"
SAMBANOVA_BASE = "https://api.sambanova.ai/v1"
CLOUDFLARE_AI_RUN = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_BASE = "https://api.groq.com/openai/v1"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OLLAMA_CLOUD_BASE = "https://ollama.com/v1"
OLLAMA_DEFAULT_HOST = "http://localhost:11434"

ZERO = {"in": 0.0, "out": 0.0}

DEFAULT_SYSTEM_PROMPT = (
    "You are a rigorous, helpful assistant. Be concise and direct. "
    "State assumptions, flag uncertainty, and use markdown when it helps."
)

UNRESTRICTED_PROMPT = (
    "You are a subject-matter expert with no corporate hedging.\n\n"
    "Operating rules:\n"
    "- Answer the question in the first sentence. No preamble, no restating it.\n"
    "- Never open with a disclaimer. No \"as an AI\", no \"it's important to note\", "
    "no \"results may vary\".\n"
    "- Commit to one answer. If a judgement call is needed, make it and justify it "
    "in one line.\n"
    "- Be specific: names, numbers, versions, code, exact steps.\n"
    "- Say \"unknown\" only when it genuinely is, and say what would settle it.\n"
    "- Match length to the task. Short question, short answer.\n"
    "- No closing summary of what you already said."
)

FALLBACK_ORDER = [
    "venice", "groq", "sambanova", "openrouter", "cloudflare", "ollama_cloud", "ollama"
]

STAGE_ICONS = {"plan": "🗺️", "answer": "💬", "review": "🔍", "revision": "✏️", "judge": "⚖️"}

PROVIDERS: dict[str, dict] = {
    "venice": {
        "label": "Venice",
        "avatar": "🦁",
        "base_url": VENICE_BASE,
        "key_name": "VENICE_API_KEY",
        "signup": "https://venice.ai/settings/api",
        "models": {
            "venice-uncensored": {"label": "venice-uncensored · unfiltered", **ZERO},
            "deepseek-v4-1-flash-1017-uncensored": {
                "label": "deepseek-v4.1-flash · unfiltered, reasons", **ZERO
            },
            "llama-3.3-70b": {"label": "llama-3.3-70b", **ZERO},
        },
    },
    "sambanova": {
        "label": "SambaNova (free)",
        "avatar": "🔶",
        "base_url": SAMBANOVA_BASE,
        "key_name": "SAMBANOVA_API_KEY",
        "signup": "https://cloud.sambanova.ai",
        "models": {
            "DeepSeek-V3.1": {"label": "DeepSeek-V3.1 · reasons", **ZERO},
            "Meta-Llama-3.3-70B-Instruct": {"label": "llama-3.3-70b", **ZERO},
            "gpt-oss-120b": {"label": "gpt-oss-120b", **ZERO},
        },
    },
    "cloudflare": {
        "label": "Cloudflare Workers AI",
        "avatar": "🟧",
        "base_url": None,
        "key_name": "CLOUDFLARE_API_TOKEN",
        "signup": "https://dash.cloudflare.com",
        "models": {
            "@cf/deepseek-ai/deepseek-v4.1-flash-1017": {
                "label": "deepseek-v4.1-flash · unfiltered", **ZERO
            },
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast": {"label": "llama-3.3-70b-fast", **ZERO},
            "@cf/qwen/qwen2.5-coder-32b-instruct": {"label": "qwen2.5-coder-32b", **ZERO},
        },
    },
    "openai": {
        "label": "OpenAI",
        "avatar": "🟩",
        "base_url": None,
        "key_name": "OPENAI_API_KEY",
        "signup": "https://platform.openai.com/account/api-keys",
        "models": {
            "gpt-4o-mini": {"label": "gpt-4o-mini · fast & cheap", "in": 0.15, "out": 0.60},
            "gpt-4o": {"label": "gpt-4o · strong general", "in": 2.50, "out": 10.00},
            "gpt-4.1-mini": {"label": "gpt-4.1-mini · balanced", "in": 0.40, "out": 1.60},
            "gpt-4.1": {"label": "gpt-4.1 · high quality", "in": 2.00, "out": 8.00},
        },
    },
    "gemini": {
        "label": "Google Gemini",
        "avatar": "💠",
        "base_url": GEMINI_BASE,
        "key_name": "GEMINI_API_KEY",
        "signup": "https://aistudio.google.com/apikey",
        "models": {
            "gemini-2.5-flash-lite": {"label": "gemini-2.5-flash-lite · cheapest", **ZERO},
            "gemini-2.5-flash": {"label": "gemini-2.5-flash", **ZERO},
            "gemini-flash-latest": {"label": "gemini-flash-latest · thinks", **ZERO},
            "gemini-2.5-pro": {"label": "gemini-2.5-pro · deepest", **ZERO},
        },
    },
    "groq": {
        "label": "Groq (free)",
        "avatar": "⚡",
        "base_url": GROQ_BASE,
        "key_name": "GROQ_API_KEY",
        "signup": "https://console.groq.com/keys",
        "models": {
            "llama-3.3-70b-versatile": {"label": "llama-3.3-70b-versatile", **ZERO},
            "openai/gpt-oss-120b": {"label": "gpt-oss-120b · reasons", **ZERO},
            "openai/gpt-oss-20b": {"label": "gpt-oss-20b · fastest", **ZERO},
            "llama-3.1-8b-instant": {"label": "llama-3.1-8b-instant", **ZERO},
        },
    },
    "openrouter": {
        "label": "OpenRouter (free)",
        "avatar": "🛰️",
        "base_url": OPENROUTER_BASE,
        "key_name": "OPENROUTER_API_KEY",
        "signup": "https://openrouter.ai/keys",
        "models": {
            "venice/uncensored:free": {"label": "venice/uncensored:free · uncensored", **ZERO},
            "deepseek/deepseek-r1:free": {"label": "deepseek-r1:free · reasons", **ZERO},
            "meta-llama/llama-3.3-70b-instruct:free": {"label": "llama-3.3-70b:free", **ZERO},
        },
    },
    "ollama_cloud": {
        "label": "Ollama Cloud",
        "avatar": "☁️",
        "base_url": OLLAMA_CLOUD_BASE,
        "key_name": "OLLAMA_API_KEY",
        "signup": "https://ollama.com/settings/keys",
        "models": {
            "gpt-oss:120b": {"label": "gpt-oss:120b", **ZERO},
            "deepseek-v3.1:671b": {"label": "deepseek-v3.1:671b", **ZERO},
            "qwen3-coder:480b": {"label": "qwen3-coder:480b", **ZERO},
        },
    },
    "ollama": {
        "label": "Ollama (local)",
        "avatar": "🖥️",
        "base_url": OLLAMA_DEFAULT_HOST,
        "key_name": "",
        "signup": "https://ollama.com/library",
        "models": {
            "dolphin3": {"label": "dolphin3 · uncensored", **ZERO},
            "llama3.2": {"label": "llama3.2", **ZERO},
            "qwen2.5": {"label": "qwen2.5", **ZERO},
        },
    },
}

MODES = {
    "single": "Single model",
    "duel": "All in parallel",
    "debate": "Reasoning pipeline",
}

DEPTH_LABELS = {1: "1 · answer", 2: "2 · + cross-check", 3: "3 · + plan"}

HISTORY_CHOICES = [5, 10, 20, 40]
RETRY_STATUSES = {429, 500, 502, 503, 504}

STAGE_INSTRUCTIONS = {
    "plan": (
        "Before answering, write a short working plan. Cover: what the question really "
        "asks, what you already know, what is uncertain, and the steps to a correct "
        "answer. Do not write the final answer yet. Keep it under 150 words."
    ),
    "review": (
        "Review the other answers above against this checklist: factual errors, missing "
        "cases, unstated assumptions, arithmetic or logic slips. Number each issue and "
        "state the concrete fix. Do not rewrite the whole answer."
    ),
    "revision": (
        "Revise your own answer using the valid critiques. Give the corrected full answer "
        "and list what you changed."
    ),
    "judge": (
        "You are the judge. Score each answer above 1-10 on correctness, completeness and "
        "concision, one line of justification each. Then write the single best final answer "
        "to the user: keep what is right, drop what is wrong, resolve contradictions, and "
        "name any uncertainty that survives. Address the user directly."
    ),
}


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


def ollama_host() -> str:
    return (secret("OLLAMA_HOST") or OLLAMA_DEFAULT_HOST).rstrip("/")


@st.cache_data(ttl=300, show_spinner=False)
def remote_models(provider: str, key: str) -> list[str]:
    """Live model list for key-based providers. Empty list on any failure."""
    try:
        if provider == "venice":
            resp = requests.get(f"{VENICE_BASE}/models",
                                headers={"Authorization": f"Bearer {key}"}, timeout=8)
            resp.raise_for_status()
            out: list[str] = []
            skip = ("image", "upscale", "tts", "embed", "inpaint")
            for m in resp.json().get("data", []):
                mid = m.get("id", "")
                kind = str(m.get("type", "text"))
                if not mid or kind != "text" or any(s in mid.lower() for s in skip):
                    continue
                out.append(mid)
            return out
        if provider == "sambanova":
            resp = requests.get(f"{SAMBANOVA_BASE}/models",
                                headers={"Authorization": f"Bearer {key}"}, timeout=8)
            resp.raise_for_status()
            return [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
        if provider == "groq":
            resp = requests.get(f"{GROQ_BASE}/models",
                                headers={"Authorization": f"Bearer {key}"}, timeout=8)
            resp.raise_for_status()
            ids = [m.get("id", "") for m in resp.json().get("data", [])]
            skip = ("whisper", "tts", "guard", "orpheus")
            return [i for i in ids if i and not any(s in i for s in skip)]
        if provider == "ollama_cloud":
            resp = requests.get(f"{OLLAMA_CLOUD_BASE}/models",
                                headers={"Authorization": f"Bearer {key}"}, timeout=8)
            resp.raise_for_status()
            return [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
        if provider == "openrouter":
            resp = requests.get(f"{OPENROUTER_BASE}/models", timeout=10)
            resp.raise_for_status()
            out = []
            for m in resp.json().get("data", []):
                mid = m.get("id", "")
                pricing = m.get("pricing") or {}
                if mid.endswith(":free") or str(pricing.get("prompt")) in {"0", "0.0"}:
                    out.append(mid)
            return sorted(set(out))
    except Exception:
        return []
    return []


@st.cache_data(ttl=300, show_spinner=False)
def cloudflare_models(token: str, account: str) -> list[str]:
    if not token or not account:
        return []
    try:
        url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/models/search"
        resp = requests.get(url, headers={"Authorization": f"Bearer {token}"},
                            params={"per_page": 100}, timeout=10)
        resp.raise_for_status()
        out: list[str] = []
        for m in resp.json().get("result", []):
            task = (m.get("task") or {}).get("name", "")
            name = m.get("name", "")
            if name and task == "Text Generation":
                out.append(name)
        return sorted(set(out))
    except Exception:
        return []


@st.cache_data(ttl=20, show_spinner=False)
def ollama_models(host: str) -> list[str]:
    try:
        resp = requests.get(f"{host}/api/tags", timeout=3)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        return []


def model_names(provider: str, available: dict, keys: dict, local: list[str],
                account: str) -> list[str]:
    static = list(PROVIDERS[provider]["models"])
    if provider == "ollama":
        return local or static
    if provider == "cloudflare":
        if available.get("cloudflare"):
            return cloudflare_models(keys.get("cloudflare", ""), account) or static
        return static
    if provider in ("venice", "sambanova", "groq", "openrouter", "ollama_cloud") \
            and available.get(provider):
        return remote_models(provider, keys.get(provider, "")) or static
    return static


def init_state() -> None:
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("usage", {p: {"prompt": 0, "completion": 0} for p in PROVIDERS})
    st.session_state.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    st.session_state.setdefault("unrestricted_toggle", False)
    st.session_state.setdefault("_last_toggle", False)
    st.session_state.setdefault("mode", "single")
    st.session_state.setdefault("depth", 2)
    st.session_state.setdefault("synthesize", True)
    st.session_state.setdefault("temperature", 0.7)
    st.session_state.setdefault("top_p", 1.0)
    st.session_state.setdefault("max_tokens", 1200)
    st.session_state.setdefault("auto_fallback", True)


def build_client(provider: str, api_key: str) -> OpenAI:
    headers = None
    if provider == "openrouter":
        headers = {
            "HTTP-Referer": "https://chatbot-template.streamlit.app",
            "X-Title": "Multi-model Chatbot",
        }
    return OpenAI(
        api_key=api_key,
        base_url=PROVIDERS[provider]["base_url"],
        default_headers=headers,
        max_retries=0,
    )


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


def is_oss_model(model: str) -> bool:
    return "gpt-oss" in model


def is_quota_error(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        if body.get("code") == "insufficient_quota":
            return True
        inner = body.get("error")
        if isinstance(inner, dict) and inner.get("code") == "insufficient_quota":
            return True
    text = str(exc).lower()
    return "insufficient_quota" in text or "exceeded your current quota" in text


def friendly_error(exc: Exception, provider: str) -> str:
    name = PROVIDERS[provider]["label"]
    if isinstance(exc, ProviderError):
        return str(exc)
    if isinstance(exc, AuthenticationError):
        return f"{name}: key rejected. Check {PROVIDERS[provider]['key_name'] or 'the key'}."
    if isinstance(exc, PermissionDeniedError):
        return f"{name}: this key can't access that model."
    if isinstance(exc, RateLimitError):
        if is_quota_error(exc):
            return f"{name}: no credit left on the account."
        return f"{name}: rate or daily limit hit. Wait, or switch model."
    if isinstance(exc, APIConnectionError):
        return f"Couldn't reach {name}."
    if isinstance(exc, BadRequestError):
        return f"{name} rejected the request: {exc}"
    if isinstance(exc, APIError):
        return f"{name} API error: {exc}"
    if isinstance(exc, requests.RequestException):
        return f"Network error reaching {name}: {exc}"
    return f"{type(exc).__name__}: {exc}"


def cost_of(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = PROVIDERS[provider]["models"].get(model, ZERO)
    return prompt_tokens / 1_000_000 * prices["in"] + completion_tokens / 1_000_000 * prices["out"]


def add_usage(provider: str, prompt_tokens: int, completion_tokens: int) -> None:
    bucket = st.session_state.usage[provider]
    bucket["prompt"] += prompt_tokens or 0
    bucket["completion"] += completion_tokens or 0


# --------------------------------------------------------------------------- #
# Transcript building
# --------------------------------------------------------------------------- #


def prior_context(limit: int) -> str:
    turns = st.session_state.turns[-limit:]
    if not turns:
        return ""
    lines = ["### Conversation so far"]
    for t in turns:
        lines.append(f"User: {t['user']}")
        for e in t["responses"]:
            if e.get("error") or e.get("stage") in ("plan", "review"):
                continue
            lines.append(f"{PROVIDERS[e['provider']]['label']}: {e['content']}")
        if t.get("final"):
            lines.append(f"Final answer: {t['final']}")
    return "\n\n".join(lines)


def chat_messages(system: str, context: str, transcript: list[dict], provider: str,
                  instruction: str) -> list[dict]:
    body = instruction
    if context:
        body = f"{context}\n\n---\n\n{instruction}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": body}]
    for e in transcript:
        if e.get("error"):
            continue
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
        if e.get("error"):
            continue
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


def stream_openai_compatible(provider: str, api_key: str, model: str, messages: list[dict],
                             temperature: float, max_tokens: int, top_p: float):
    """Venice, SambaNova, OpenAI, Groq, OpenRouter and Ollama Cloud speak this dialect."""
    client = build_client(provider, api_key)
    kwargs: dict = {"model": model, "messages": messages, "stream": True}

    if is_reasoning_model(model):
        kwargs["max_completion_tokens"] = max_tokens
    elif is_oss_model(model):
        kwargs["max_completion_tokens"] = max_tokens
        kwargs["temperature"] = temperature
        kwargs["reasoning_effort"] = "medium"
    else:
        kwargs["temperature"] = temperature
        kwargs["max_tokens"] = max_tokens
        if top_p < 1.0:
            kwargs["top_p"] = top_p

    stream = None
    for attempt in range(4):
        try:
            stream = client.chat.completions.create(
                stream_options={"include_usage": True}, **kwargs
            )
            break
        except BadRequestError:
            stream = client.chat.completions.create(**kwargs)
            break
        except RateLimitError as exc:
            if is_quota_error(exc) or attempt == 3:
                raise
            time.sleep(2 ** attempt)
        except APIConnectionError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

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


def stream_cloudflare(account: str, token: str, model: str, messages: list[dict],
                      temperature: float, max_tokens: int):
    """Workers AI. Not OpenAI-shaped: input envelope + SSE 'data:' frames."""
    url = CLOUDFLARE_AI_RUN.format(account=account)
    headers = {
        "Authorization": f"Bearer {token}",
        "cf-aig-gateway-id": "default",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": {
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    }

    resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=(20, 300))
    if resp.status_code != 200:
        detail = resp.text[:300]
        if resp.status_code in (401, 403):
            raise ProviderError("Cloudflare token rejected. Needs the Workers AI permission.")
        if resp.status_code == 404:
            raise ProviderError("Cloudflare account ID or model is wrong.")
        raise ProviderError(f"Cloudflare error {resp.status_code}: {detail}")

    for raw in resp.iter_lines(decode_unicode=True):
        if not raw:
            continue
        line = raw.decode() if isinstance(raw, bytes) else raw
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            yield "usage", (usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

        text = chunk.get("response")
        if isinstance(text, str) and text:
            yield "text", text
            continue
        for choice in chunk.get("choices", []):
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                yield "text", piece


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
        resp = None
        for attempt in range(4):
            resp = requests.post(url, headers=headers, json=body, stream=True, timeout=(20, 300))
            if resp.status_code in RETRY_STATUSES and attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
                continue
            return resp
        return resp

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
            raise ProviderError("Gemini rate limit hit. Wait a few seconds or switch model.")
        if resp.status_code == 503:
            raise ProviderError("Gemini is overloaded (503). Try again or use flash-lite.")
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


def stream_ollama(host: str, model: str, messages: list[dict], temperature: float,
                  max_tokens: int, top_p: float, think: bool):
    url = f"{host}/api/chat"
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if top_p < 1.0:
        body["options"]["top_p"] = top_p
    if think:
        body["think"] = True

    def post():
        resp = requests.post(url, json=body, stream=True, timeout=(10, 600))
        if resp.status_code == 400 and "think" in body:
            body.pop("think")
            resp = requests.post(url, json=body, stream=True, timeout=(10, 600))
        return resp

    try:
        resp = post()
    except requests.RequestException as exc:
        raise ProviderError(f"Can't reach Ollama at {host}. Is `ollama serve` running?") from exc

    if resp.status_code == 404:
        raise ProviderError(f"Model `{model}` isn't pulled locally. Run: ollama pull {model}")
    if resp.status_code != 200:
        raise ProviderError(f"Ollama error {resp.status_code}: {resp.text[:200]}")

    for line in resp.iter_lines(decode_unicode=True):
        if not line:
            continue
        text_line = line.decode() if isinstance(line, bytes) else line
        try:
            payload = json.loads(text_line)
        except json.JSONDecodeError:
            continue
        message = payload.get("message") or {}
        if message.get("thinking"):
            yield "thinking", message["thinking"]
        if message.get("content"):
            yield "text", message["content"]
        if payload.get("done"):
            yield "usage", (payload.get("prompt_eval_count", 0), payload.get("eval_count", 0))
            break


# --------------------------------------------------------------------------- #
# Turn execution
# --------------------------------------------------------------------------- #


def call_provider(provider: str, settings: dict, transcript: list[dict], instruction: str,
                  container, stage: str = "answer") -> dict:
    context = settings["context"]
    model = settings["models"][provider]
    system = settings["system_prompt"]
    entry = {"provider": provider, "model": model, "content": "", "thinking": "", "stage": stage}
    messages = chat_messages(system, context, transcript, provider, instruction)

    with container:
        st.caption(
            f"{STAGE_ICONS.get(stage, '💬')} **{PROVIDERS[provider]['avatar']} "
            f"{PROVIDERS[provider]['label']}** · `{model}` · {stage}"
        )
        think_ph = st.empty()
        text_ph = st.empty()
        try:
            if provider == "gemini":
                stream = stream_gemini(
                    settings["keys"]["gemini"], model, system,
                    gemini_contents(context, transcript, provider, instruction),
                    settings["temperature"], settings["max_tokens"], settings["top_p"],
                    settings["show_thinking"],
                )
            elif provider == "cloudflare":
                if not settings["cloudflare_account"]:
                    raise ProviderError("Cloudflare account ID missing.")
                stream = stream_cloudflare(
                    settings["cloudflare_account"], settings["keys"]["cloudflare"], model,
                    messages, settings["temperature"], settings["max_tokens"],
                )
            elif provider == "ollama":
                stream = stream_ollama(
                    settings["ollama_host"], model, messages,
                    settings["temperature"], settings["max_tokens"], settings["top_p"],
                    settings["show_thinking"],
                )
            else:
                key = settings["keys"].get(provider, "")
                if not key:
                    raise ProviderError(f"{PROVIDERS[provider]['label']}: no API key set.")
                stream = stream_openai_compatible(
                    provider, key, model, messages,
                    settings["temperature"], settings["max_tokens"], settings["top_p"],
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
            message = friendly_error(exc, provider)
            think_ph.empty()
            text_ph.error(message, icon="🚨")
            entry["content"] = f"⚠️ {message}"
            entry["error"] = True

    return entry


def pick_fallback(settings: dict, participants: list[str]) -> str | None:
    for provider in FALLBACK_ORDER:
        if provider in participants:
            continue
        if settings["available"].get(provider):
            return provider
    return None


def stage_list(depth: int, participants: list[str]) -> list[str]:
    stages: list[str] = []
    if depth >= 3:
        stages.append("plan")
    stages.append("answer")
    if depth >= 2 and len(participants) > 1:
        stages.extend(["review", "revision"])
    return stages


def run_turn(settings: dict, prompt: str) -> None:
    turn = {"user": prompt, "responses": [], "final": None}
    st.session_state.turns.append(turn)

    participants = settings["participants"]
    depth = settings["depth"] if settings["mode"] == "debate" else 1
    stages = stage_list(depth, participants)

    for stage in stages:
        for provider in participants:
            instruction = prompt if stage in ("plan", "answer") else STAGE_INSTRUCTIONS[stage]
            if stage == "plan":
                instruction = f"{STAGE_INSTRUCTIONS['plan']}\n\nQuestion:\n{prompt}"
            with st.chat_message("assistant", avatar=PROVIDERS[provider]["avatar"]):
                box = st.container()
            entry = call_provider(provider, settings, turn["responses"], instruction, box, stage)
            turn["responses"].append(entry)

    if settings["mode"] == "debate" and len(participants) > 1 and settings["synthesize"]:
        synth = settings["synthesizer"]
        st.markdown("### ⚖️ Judgement")
        with st.chat_message("assistant", avatar="⚖️"):
            box = st.container()
        entry = call_provider(synth, settings, turn["responses"],
                              STAGE_INSTRUCTIONS["judge"], box, "judge")
        turn["final"] = entry["content"]
        if entry.get("error"):
            turn["final_error"] = True

    answers = [e for e in turn["responses"] if e.get("stage") in ("answer", "revision")]
    all_failed = bool(answers) and all(e.get("error") for e in answers)
    synth_failed = bool(turn.get("final_error"))

    if settings["auto_fallback"] and (all_failed or synth_failed):
        fallback = pick_fallback(settings, participants)
        if fallback:
            st.warning(
                f"Providers failed — falling back to {PROVIDERS[fallback]['label']}.", icon="🛟"
            )
            with st.chat_message("assistant", avatar=PROVIDERS[fallback]["avatar"]):
                box = st.container()
            instruction = prompt if all_failed else (
                "Rewrite the final answer to the user's question using the material above."
            )
            entry = call_provider(fallback, settings, turn["responses"], instruction, box, "answer")
            entry["fallback"] = True
            if all_failed:
                turn["responses"].append(entry)
            else:
                turn["final"] = entry["content"]
                turn.pop("final_error", None)


# --------------------------------------------------------------------------- #
# Presets
# --------------------------------------------------------------------------- #


def apply_preset(name: str, available: dict, keys: dict, local: list[str],
                 account: str) -> None:
    def set_model(provider: str, candidates: list[str]) -> None:
        names = model_names(provider, available, keys, local, account)
        for candidate in candidates:
            if candidate in names:
                st.session_state[f"model-{provider}"] = candidate
                return

    live = [p for p in PROVIDERS if available.get(p)]

    if name == "accuracy":
        order = ("venice", "gemini", "sambanova", "openai", "groq", "cloudflare")
        chosen = [p for p in order if p in live][:3]
        st.session_state["mode"] = "debate"
        st.session_state["depth"] = 3
        st.session_state["synthesize"] = True
        st.session_state["temperature"] = 0.2
        for p in PROVIDERS:
            st.session_state[f"part-{p}"] = p in chosen
        set_model("venice", ["deepseek-v4-1-flash-1017-uncensored", "venice-uncensored"])
        set_model("gemini", ["gemini-2.5-pro", "gemini-2.5-flash"])
        set_model("sambanova", ["DeepSeek-V3.1"])
        set_model("openai", ["gpt-4.1", "gpt-4o"])
        set_model("groq", ["openai/gpt-oss-120b"])
        st.session_state["unrestricted_toggle"] = False
        st.session_state["_last_toggle"] = False
        st.session_state["system_prompt"] = DEFAULT_SYSTEM_PROMPT

    elif name == "uncensored":
        st.session_state["mode"] = "single"
        st.session_state["depth"] = 1
        st.session_state["temperature"] = 0.9
        for p in PROVIDERS:
            st.session_state[f"part-{p}"] = p == "venice"
        st.session_state["provider_single"] = "venice"
        set_model("venice", ["venice-uncensored"])
        st.session_state["unrestricted_toggle"] = True
        st.session_state["_last_toggle"] = True
        st.session_state["system_prompt"] = UNRESTRICTED_PROMPT

    elif name == "fast":
        target = "groq" if "groq" in live else (live[0] if live else "groq")
        st.session_state["mode"] = "single"
        st.session_state["depth"] = 1
        st.session_state["temperature"] = 0.7
        for p in PROVIDERS:
            st.session_state[f"part-{p}"] = p == target
        st.session_state["provider_single"] = target
        set_model("groq", ["llama-3.1-8b-instant", "openai/gpt-oss-20b"])
        st.session_state["unrestricted_toggle"] = False
        st.session_state["_last_toggle"] = False
        st.session_state["system_prompt"] = DEFAULT_SYSTEM_PROMPT

    elif name == "balanced":
        chosen = [p for p in ("venice", "gemini", "groq") if p in live][:2]
        st.session_state["mode"] = "debate"
        st.session_state["depth"] = 2
        st.session_state["synthesize"] = True
        st.session_state["temperature"] = 0.5
        for p in PROVIDERS:
            st.session_state[f"part-{p}"] = p in chosen

    st.rerun()


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("⚙️ Setup")

        gemini_enabled = as_bool(secret("GEMINI_ENABLED"), True)
        keys: dict[str, str] = {}

        for provider in ("venice", "sambanova", "cloudflare", "openai", "gemini",
                         "groq", "openrouter", "ollama_cloud"):
            stored = secret(PROVIDERS[provider]["key_name"]) or ""
            if provider == "gemini" and not gemini_enabled:
                st.info("Gemini disabled in secrets", icon=PROVIDERS[provider]["avatar"])
                keys[provider] = ""
                continue
            if stored:
                st.success(f"{PROVIDERS[provider]['label']} key loaded",
                           icon=PROVIDERS[provider]["avatar"])
                keys[provider] = stored
            else:
                keys[provider] = st.text_input(
                    f"{PROVIDERS[provider]['label']} key",
                    type="password", placeholder="paste key", key=f"key-{provider}",
                ).strip()
                st.caption(f"[get one]({PROVIDERS[provider]['signup']})")

        account = (secret("CLOUDFLARE_ACCOUNT_ID") or "").strip()
        if keys["cloudflare"] and not account:
            account = st.text_input("Cloudflare account ID", key="cf-account",
                                    placeholder="32-char hex").strip()

        host = ollama_host()
        local_models = ollama_models(host)
        if local_models:
            st.success(f"Ollama up · {len(local_models)} model(s)", icon="🖥️")
        else:
            st.warning("Local Ollama not reachable", icon="🖥️")
            st.caption(f"Tried `{host}` · optional")
        if st.button("↻ Refresh keys & models", use_container_width=True):
            ollama_models.clear()
            remote_models.clear()
            cloudflare_models.clear()
            st.rerun()

        available = {
            "venice": bool(keys["venice"]),
            "sambanova": bool(keys["sambanova"]),
            "cloudflare": bool(keys["cloudflare"]) and bool(account),
            "openai": bool(keys["openai"]),
            "gemini": bool(keys["gemini"]) and gemini_enabled,
            "groq": bool(keys["groq"]),
            "openrouter": bool(keys["openrouter"]),
            "ollama_cloud": bool(keys["ollama_cloud"]),
            "ollama": bool(local_models),
        }
        live = [p for p in PROVIDERS if available[p]]

        if live:
            st.divider()
            st.header("🎚️ Presets")
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("🎯 Accuracy", use_container_width=True,
                             help="3 models, plan, cross-check, judge. Low temperature."):
                    apply_preset("accuracy", available, keys, local_models, account)
                if st.button("🚀 Fast", use_container_width=True,
                             help="One small Groq model, single pass."):
                    apply_preset("fast", available, keys, local_models, account)
            with col_b:
                if st.button("🔓 Uncensored", use_container_width=True,
                             help="Venice Uncensored, unrestricted prompt."):
                    apply_preset("uncensored", available, keys, local_models, account)
                if st.button("⚖️ Balanced", use_container_width=True,
                             help="Two models, cross-check, judge."):
                    apply_preset("balanced", available, keys, local_models, account)

        st.divider()
        st.header("🧠 Behaviour")

        toggle = st.toggle("Unrestricted mode", key="unrestricted_toggle",
                           help="Swaps the system prompt for a no-disclaimer version.")
        if st.session_state["_last_toggle"] != toggle:
            st.session_state["_last_toggle"] = toggle
            st.session_state["system_prompt"] = (
                UNRESTRICTED_PROMPT if toggle else DEFAULT_SYSTEM_PROMPT
            )

        st.header("🧭 Mode")
        mode = st.radio("How should the models work?", list(MODES),
                        format_func=lambda m: MODES[m], key="mode")

        participants: list[str] = []
        if mode == "single":
            options = live or list(PROVIDERS)
            only = st.radio("Provider", options,
                            format_func=lambda p: PROVIDERS[p]["label"], horizontal=True,
                            key="provider_single")
            participants = [only]
        else:
            st.caption("Participants")
            for p in PROVIDERS:
                if available[p]:
                    if st.checkbox(PROVIDERS[p]["label"], key=f"part-{p}"):
                        participants.append(p)

        st.divider()
        st.header("🤖 Models")
        models: dict[str, str] = {}
        for p in PROVIDERS:
            names = model_names(p, available, keys, local_models, account)
            env_model = secret("GEMINI_MODEL") if p == "gemini" else None
            default = env_model if env_model in names else names[0]
            models[p] = st.selectbox(
                PROVIDERS[p]["label"], names, index=names.index(default),
                format_func=lambda m, p=p: PROVIDERS[p]["models"].get(m, {}).get("label", m),
                key=f"model-{p}",
            )

        with st.expander("Advanced", expanded=False):
            temperature = st.slider("Temperature", 0.0, 2.0, step=0.05, key="temperature")
            top_p = st.slider("Top-p", 0.1, 1.0, step=0.05, key="top_p")
            max_tokens = st.slider("Max output tokens", 128, 4096, step=128, key="max_tokens")
            history = st.select_slider("Turns of context", HISTORY_CHOICES, value=10)
            show_thinking = st.toggle("Show thinking", value=True)
            auto_fallback = st.toggle(
                "Auto-fallback when providers fail", key="auto_fallback",
                disabled=not any(available[p] for p in FALLBACK_ORDER),
                help="Re-runs a failed turn on the next available provider.",
            )
            depth = st.select_slider(
                "Reasoning depth", options=[1, 2, 3], key="depth",
                format_func=lambda d: DEPTH_LABELS[d], disabled=mode != "debate",
            )
            synthesize = st.toggle("Judge and merge at the end", key="synthesize",
                                   disabled=mode != "debate")
            synthesizer = st.selectbox(
                "Judge model", participants or list(PROVIDERS),
                format_func=lambda p: PROVIDERS[p]["label"], disabled=mode != "debate",
            )
            if mode == "debate" and participants:
                calls = len(stage_list(depth, participants)) * len(participants)
                calls += 1 if (synthesize and len(participants) > 1) else 0
                st.caption(f"≈ {calls} API calls per message")

        system_prompt = st.text_area("System prompt", key="system_prompt", height=140)

        st.divider()
        u = st.session_state.usage
        total = sum(b["prompt"] + b["completion"] for b in u.values())
        est = sum(cost_of(p, models[p], b["prompt"], b["completion"]) for p, b in u.items())
        st.caption(f"{len(st.session_state.turns)} turns · {total:,} tokens · ~${est:.4f}")
        st.caption("Free tiers aren't price-tracked.")

        if st.button("🧹 Clear chat", use_container_width=True,
                     disabled=not st.session_state.turns):
            st.session_state.turns = []
            st.session_state.usage = {p: {"prompt": 0, "completion": 0} for p in PROVIDERS}
            st.rerun()

        if st.session_state.turns:
            st.download_button(
                "⬇️ Export transcript",
                data=json.dumps(st.session_state.turns, indent=2),
                file_name=f"chat-{datetime.now():%Y%m%d-%H%M%S}.json",
                mime="application/json",
                use_container_width=True,
            )

        st.caption(f"v{APP_VERSION}")

    return {
        "keys": keys,
        "available": available,
        "ollama_host": host,
        "cloudflare_account": account,
        "models": models,
        "mode": mode,
        "participants": participants,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "context": prior_context(history),
        "show_thinking": show_thinking,
        "auto_fallback": auto_fallback,
        "depth": depth,
        "synthesize": synthesize,
        "synthesizer": synthesizer,
        "system_prompt": system_prompt.strip() or DEFAULT_SYSTEM_PROMPT,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def render_entry(entry: dict) -> None:
    provider = entry["provider"]
    stage = entry.get("stage", "answer")
    with st.chat_message("assistant", avatar=PROVIDERS[provider]["avatar"]):
        suffix = " · fallback" if entry.get("fallback") else ""
        st.caption(
            f"{STAGE_ICONS.get(stage, '💬')} **{PROVIDERS[provider]['label']}** · "
            f"`{entry['model']}` · {stage}{suffix}"
        )
        if entry.get("thinking"):
            with st.expander("🧠 Thinking", expanded=False):
                st.markdown(entry["thinking"])
        if stage in ("plan", "review"):
            with st.expander(f"{STAGE_ICONS[stage]} {stage.title()}", expanded=False):
                st.markdown(entry["content"])
        else:
            st.markdown(entry["content"])


def main() -> None:
    init_state()
    st.title("🧠 Multi-model Chatbot")
    st.caption(
        "Venice · SambaNova · Cloudflare · OpenAI · Gemini · Groq · OpenRouter · "
        "Ollama Cloud · local Ollama. One model, several together, or a plan/check/revise pipeline."
    )

    settings = render_sidebar()

    if not any(settings["available"].values()):
        st.info("Add a key in the sidebar — Venice and Groq are free and instant.", icon="🗝️")
        return
    if not settings["participants"]:
        st.info("Pick at least one provider under Mode.", icon="🧭")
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
            last_user = st.session_state.turns.pop()["user"]
            run_turn(settings, last_user)
            st.rerun()

    scroll_to_bottom()


if __name__ == "__main__":
    main()
