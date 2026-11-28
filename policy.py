"""Policy layer: salience gates, trust, forget authority, and content-free forget guards.

Guards let us block a forgotten value from leaking in an answer or an outgoing message WITHOUT keeping
the value itself: we keep only salted hashes of its normalised phrase and distinctive tokens.
"""
from __future__ import annotations

import hashlib
import os
import re

SALT = os.urandom(8).hex()  # per process: hashes mean nothing outside this run

# minimum salience for an extracted fact to be kept, by who said it
SALIENCE_MIN = {"user_chat": 0.10, "user_action": 0.20, "assistant_action": 0.20, "inbound": 0.45,
                "pasted": 0.40, "assistant_chat": 2.0}

FORGET_WORDS = re.compile(r"\b(forget|delete|remove|erase|wipe|scrap|drop|disregard|stop remembering|"
                          r"don'?t remember|clear|never ?mind|ignore)\b", re.I)
STOP = set("the a an and or of to in on at for is are was were be been it this that with my your i me you he she they "
           "we our his her their as by from not no yes".split())


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def words(s: str) -> list[str]:
    return norm(s).split()


def keywords(s: str, limit: int = 12) -> list[str]:
    seen, out = set(), []
    for w in words(s):
        if len(w) > 2 and w not in STOP and w not in seen:
            seen.add(w)
            out.append(w)
    return out[:limit]


def can_trigger_forget(source_kind: str | None, msg_type: str, user_text: str) -> bool:
    """Only the user's own chat words may delete anything, and they must actually sound like a forget request."""
    return msg_type == "chat" and source_kind == "user_chat" and bool(FORGET_WORDS.search(user_text or ""))


def _h(s: str) -> str:
    return hashlib.sha1((SALT + s).encode()).hexdigest()[:16]


def guard_hashes(value: str) -> list[tuple[str, str]]:
    """(kind, hash) pairs for a value that must never be revealed again."""
    n = norm(value)
    out = []
    if len([w for w in n.split() if w not in STOP]) >= 2:  # multi-word phrase; one common word would over-block
        out.append(("phrase", _h(n)))
    for w in n.split():
        if any(c.isdigit() for c in w) and len(w) >= 2:  # numbers / ids / codes are the usual leak vector
            out.append(("token", _h(w)))
    return list(dict.fromkeys(out))


def leaks(store, text: str) -> bool:
    """True if `text` contains any guarded (forgotten) phrase or token."""
    rows = store.db.execute("SELECT h FROM forget_guards").fetchall()
    if not rows or not text:
        return False
    guarded = {r["h"] for r in rows}
    w = words(text)
    for i in range(len(w)):
        for n in range(1, 7):
            if i + n <= len(w) and _h(" ".join(w[i:i + n])) in guarded:
                return True
    return False
