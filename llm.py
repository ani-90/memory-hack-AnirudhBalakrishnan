"""The only place that talks to the model. Everything goes through OPENAI_BASE_URL / OPENAI_API_KEY / MODEL."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")


def est_tokens(text: str) -> int:
    """Conservative: the gateway counts non-ASCII characters as one token each."""
    if not text:
        return 0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return non_ascii + (len(text) - non_ascii) // 3 + 1


def est_messages(messages: list[dict], tools: list[dict] | None = None) -> int:
    n = sum(est_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)
    if tools:
        n += est_tokens(json.dumps(tools, ensure_ascii=False))
    return n


class LLMError(Exception):
    pass


def chat(messages: list[dict], *, max_tokens: int = 600, temperature: float = 0.1, tools: list[dict] | None = None,
         timeout: float = 22.0) -> dict:
    """One chat completion. Returns the assistant message dict ({"content", "tool_calls"?})."""
    # the allowed model is a reasoning model: without this it can burn max_tokens on hidden reasoning and return
    # empty content when we talk to OpenRouter directly in dev. The evaluation gateway sets the same value.
    body: dict = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                  "reasoning": {"effort": "none"}}
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    last: Exception | None = None
    t0 = time.time()
    for attempt in range(3):
        if attempt and time.time() - t0 > 14:  # leave room inside the 30 s per-message limit
            break
        req = urllib.request.Request(f"{BASE_URL}/chat/completions", data=data, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            if e.code in (400, 403, 413, 429):  # our fault / budget: retrying cannot help
                raise LLMError(f"HTTP {e.code}: {detail}") from e
            last = LLMError(f"HTTP {e.code}: {detail}")
        except Exception as e:  # network blips, timeouts
            last = e
        time.sleep(1.0 + attempt)  # transient network / 5xx / timeout: back off and try again
    raise LLMError(str(last))


def parse_json(text: str | None) -> dict | None:
    """Pull the first JSON object out of a model reply (tolerates fences and chatter)."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for cand in (t, t[t.find("{"): t.rfind("}") + 1]):
        try:
            v = json.loads(cand)
            return v if isinstance(v, dict) else None
        except Exception:
            continue
    return None


def ask_json(system: str, user: str, *, max_tokens: int = 700, temperature: float = 0.1) -> tuple[dict | None, int]:
    """One call that must return a JSON object. Returns (parsed or None, estimated input tokens)."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    used = est_messages(msgs)
    out = chat(msgs, max_tokens=max_tokens, temperature=temperature)
    return parse_json(out.get("content")), used
