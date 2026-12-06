"""LLM wrapper: one function, any OpenAI-compatible provider, cached, metered.

Configure in .env (project root):

    LLM_PROVIDER=gemini            # or groq
    GEMINI_API_KEY=...             # https://aistudio.google.com/apikey
    GROQ_API_KEY=...               # https://console.groq.com/keys
    LLM_MODEL=...                  # optional override of the provider default

Every call is cached by (model, messages, temperature): re-running an
experiment costs nothing, and results are reproducible.
"""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from .corpus import ROOT, STORE

load_dotenv(ROOT / ".env")

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash-lite"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
}
CACHE = STORE / "llm"


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency: float
    cached: bool


def provider() -> tuple[str, str, str]:
    name = os.getenv("LLM_PROVIDER") or next(
        (p for p, (_, env, _) in PROVIDERS.items() if os.getenv(env)), "gemini")
    base, env, model = PROVIDERS[name]
    return name, os.getenv("LLM_MODEL") or model, os.getenv(env) or ""


def available() -> bool:
    return bool(provider()[2])


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI
    name, _, key = provider()
    if not key:
        raise RuntimeError(f"No API key for {name}: set {PROVIDERS[name][1]} in .env")
    return OpenAI(base_url=PROVIDERS[name][0], api_key=key, max_retries=0)


def generate(messages: list[dict] | str, temperature: float = 0.0, max_tokens: int = 800,
             json_mode: bool = False, model: str | None = None) -> LLMResult:
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    model = model or provider()[1]
    key = hashlib.sha1(json.dumps([model, messages, temperature, max_tokens, json_mode]).encode()).hexdigest()
    path = CACHE / f"{key[:20]}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return LLMResult(d["text"], d["tokens_in"], d["tokens_out"], d["latency"], True)

    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:
        # gpt-oss "thinks" before answering; hidden reasoning tokens count against the
        # rate limit, so keep it short and leave room for them in max_tokens.
        kwargs["reasoning_effort"] = "low"
        kwargs["max_tokens"] = max_tokens + 1000
    attempt = 0
    while True:
        t = time.time()
        try:
            r = _client().chat.completions.create(**kwargs)
            break
        except Exception as e:  # rate limits on free tiers: wait and retry
            msg = str(e)
            if attempt == 7 or not re.search(r"429|rate|quota|503|overloaded|timeout", msg, re.I):
                raise
            wait = _retry_after(msg) or min(60, 5 * 2 ** attempt)
            daily = wait > 300 or re.search(r"per day|TPD|RPD", msg)
            if daily and not os.getenv("LLM_WAIT_DAILY"):
                raise DailyLimit(f"{model}: daily limit reached (retry in {wait / 60:.0f} min). "
                                 "Everything so far is cached; rerun later to continue.") from e
            if not daily:
                attempt += 1  # daily-cap waits (LLM_WAIT_DAILY=1) never count as failures
            print(f"  [llm] {'daily token cap' if daily else 'rate limited'}, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
    res = LLMResult(
        text=r.choices[0].message.content or "",
        tokens_in=r.usage.prompt_tokens if r.usage else 0,
        tokens_out=r.usage.completion_tokens if r.usage else 0,
        latency=time.time() - t,
        cached=False,
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**res.__dict__, "model": model, "messages": messages}, ensure_ascii=False),
                    encoding="utf-8")
    return res


class DailyLimit(RuntimeError):
    pass


def _retry_after(msg: str) -> float | None:
    """Parse waits like 'try again in 7m12.5s', '1.5s', '450ms'."""
    m = re.search(r"(?:try again|retry)\D{0,20}?(\d[\d.hms]*)", msg, re.I)
    if not m or not m.group(1):
        return None
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)(h|ms|m|s)", m.group(1)):
        total += float(val) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total + 1 if total else None


def parse_json(text: str) -> dict:
    """Parse a JSON object from an LLM reply, tolerating ```json fences."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
