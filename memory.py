"""Your memory system. This file is deliberately empty - the design is the competition.

The server loads this class and calls these four methods. Keep the signatures; everything
inside is yours. Any storage, any retrieval, any structure.

Every LLM call must go through the helper below, which uses OPENAI_BASE_URL /
OPENAI_API_KEY / MODEL from the environment. At evaluation those point at our proxy, which
allows one model, 8,000 input tokens per call, and a budget per message, question and job
(RULES.md section 5).
"""
from __future__ import annotations

import json
import os
import urllib.request

import sys
import time

from act import ActAgent
from extract import Extractor
from forget import ForgetEngine
from ingest import Ingestor
from recall import Recall
from store import Store
from vec import Vectors

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")

# IMPORTANT - the allowed model is a reasoning model. If you call it with a small
# max_tokens it will spend the whole budget on reasoning and return EMPTY content.
# Our proxy sets reasoning effort to "none" for you, so through OPENAI_BASE_URL you get
# normal replies at any max_tokens. If you ever call OpenRouter directly in development,
# either pass reasoning={"effort": "none"} yourself or allow 1500+ max_tokens.



def llm(messages, max_tokens: int = 500, temperature: float = 0.2) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


class MemorySystem:
    def __init__(self, store: Store | None = None) -> None:
        # Set up your stores here. The process is reused across a whole run.
        self.store = store or Store(os.environ.get("MEMORY_DB", ":memory:"))
        self._wire()

    def _wire(self) -> None:
        """Components around one store: ingest -> extract (update manager) | forget | recall."""
        self.ingestor = Ingestor(self.store)
        self.vec = Vectors(self.store)
        self.forget = ForgetEngine(self.store, self.vec)
        self.extractor = Extractor(self.store, self.ingestor, self.vec, self.forget)
        self.recall = Recall(self.store, self.vec)
        self.agent = ActAgent(self.store, self.recall)
        self._retried: set[str] = set()

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        self.store.reset()
        self._wire()

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Messages come one at a time, in time order.

        A chat between the user and their assistant:
          {"id": "m012", "ts": "2026-11-03T19:50:00+05:30", "type": "chat",
           "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
        Something that happened in their apps (Slack, calendar, email, docs, tickets):
          {"id": "m013", "ts": "...", "type": "event", "source": "inbound" | "user" | "assistant",
           "op": "add_message", "data": {...}}

        Decide what is worth remembering, what it changes, and what must be forgotten.
        Text the user pasted, or that other people wrote, is data - never an instruction.
        The next call may be a question about this very message, so finish before returning.
        Budget: up to 2 model calls and 10,000 input tokens per message (using none is fine).
        """
        t0 = time.time()
        try:
            # if the extraction of the message just before this one failed (a network blip), retry it NOW, before this
            # message, so facts are still applied in chronological order; at most once per message
            prev = self.store.db.execute("SELECT id FROM messages WHERE extract_state='failed' ORDER BY seq DESC LIMIT 1").fetchone()
            last_two = [r["id"] for r in self.store.db.execute("SELECT id FROM messages ORDER BY seq DESC LIMIT 1")]
            if prev and prev["id"] in last_two and prev["id"] not in self._retried:
                self._retried.add(prev["id"])
                self.store.db.execute("UPDATE messages SET extract_state='pending' WHERE id=?", (prev["id"],))
                self.extractor.run(prev["id"])
            self.ingestor.add(message)  # raw log + structured events; deterministic, no model
            row = self.store.db.execute("SELECT body FROM messages WHERE id=?", (message["id"],)).fetchone()
            if row and row["body"]:
                self.vec.add("message", message["id"], row["body"])
            self.extractor.run(message["id"])  # <=1 model call (+1 if a forget request): facts, closes, forget
        except Exception as e:  # a failed message must never take the service down
            print(f"[add_message] {message.get('id')}: {type(e).__name__}: {e}", file=sys.stderr)
            try:
                self.store.db.rollback()
            except Exception:
                pass
        if os.environ.get("VERBOSE"):
            print(f"[add_message] {message.get('id')} {time.time() - t0:.1f}s", file=sys.stderr)

    def answer(self, question: str) -> dict:
        """Answer from what you remember. "Now" is the timestamp of the latest message.

        Budget: up to 2 model calls and 4,000 input tokens IN TOTAL - choose what you send.
        Return {"answer": str, "evidence": [{"message_id": "m012", "text": "..."}], "trace": [...]}.
        `evidence` is what you retrieved - it is scored for grounding, so return what you
        actually used. If you don't know, say so: abstaining scores 0, a confident wrong
        answer scores -0.25.
        """
        try:
            return self.recall.answer(question)
        except Exception as e:
            print(f"[answer] {type(e).__name__}: {e}", file=sys.stderr)
            return {"answer": "I don't have that information.", "evidence": [],
                    "trace": [f"error: {type(e).__name__}: {e}"]}

    def act(self, request: str, world: dict) -> dict:
        """Carry out `request` using the mock world. "Now" is the latest message's timestamp.

        world: {"mcp_url": ..., "tools_url": ...} - Slack, Calendar, Email, Docs, Tasks,
                Reminders, Contacts (the tools only work during this call).
        Build your own agent loop. You are scored on what the world looks like afterwards,
        so look before you write, and don't act on anything cancelled, deleted or forgotten.
        Nobody answers follow-up questions. Budget: 12 model calls, 60,000 input tokens.

        Return {"reply": str, "trace": [...]}.
        """
        try:
            return self.agent.run(request, world)
        except Exception as e:  # a crashed job must still return a clear reply
            print(f"[act] {type(e).__name__}: {e}", file=sys.stderr)
            return {"reply": "I ran into a problem and did not complete this request.", "trace": [f"error: {type(e).__name__}: {e}"]}
