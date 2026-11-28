"""Deterministic ingestion: raw log + structured app events -> facts. No model calls.

Anything that needs judgement (what a chat or a Slack/email text *means*) is only flagged
extract_state='pending' here; the LLM extraction stage picks those up later.
"""
from __future__ import annotations

import json
import sys

from store import Store

SELF = ("self", "self")

# op -> (entity kind, id field, {data field: predicate} for single values, {field: predicate} for lists)
STRUCT = {
    "add_event": ("event", "id", {"title": "title", "start": "start_time", "end": "end_time", "location": "location",
                                  "status": "status", "organizer": "organizer", "created_by": "created_by"},
                  {"attendees": "attendee"}),
    "add_task": ("task", "key", {"title": "title", "status": "status", "assignee": "assignee", "reporter": "reporter",
                                 "priority": "priority", "project": "project", "due": "due_time"}, {}),
    "add_doc": ("doc", "id", {"title": "title", "owner": "owner"}, {}),
    "add_reminder": ("reminder", "id", {"text": "title", "due": "due_time", "status": "status"}, {}),
    "add_channel": ("channel", "name", {"topic": "topic"}, {"members": "member"}),
}
PATCH = {  # partial updates: only the fields present change
    "update_event": ("event", "id", STRUCT["add_event"][2], STRUCT["add_event"][3]),
    "update_task": ("task", "key", STRUCT["add_task"][2], {}),
    "update_doc": ("doc", "id", {"title": "title", "by": "last_edited_by"}, {}),
}
TEXT_OPS = {"add_message", "add_email", "add_doc", "update_doc", "add_doc_comment", "add_task", "update_task",
            "add_task_comment", "add_event", "add_reminder"}


def _text_of(op: str, d: dict) -> str | None:
    c = d.get("comment")
    parts = {
        "add_message": [d.get("text")],
        "add_email": [d.get("subject"), d.get("body")],
        "add_doc": [d.get("title"), d.get("body")],
        "update_doc": [d.get("append"), d.get("body")],
        "add_doc_comment": [d.get("text")],
        "add_task": [d.get("title"), d.get("description")],
        "update_task": [c.get("text") if isinstance(c, dict) else c],
        "add_task_comment": [d.get("text")],
        "add_event": [d.get("title"), d.get("description")],
        "add_reminder": [d.get("text")],
    }.get(op, [])
    t = "\n".join(str(p) for p in parts if p)
    return t or None


class Ingestor:
    def __init__(self, store: Store) -> None:
        self.s = store

    # ---- identity ---------------------------------------------------------------------------
    def self_id(self, ts: str | None = None) -> int:
        return self.s.entity("self", "self", None, None, ts)

    def who(self, ref, msg_id: str, ts: str) -> int | None:
        """Resolve a handle / email / role word to an entity id (self if it is a known alias of the user)."""
        if not ref or not isinstance(ref, str):
            return None
        if ref == "user":
            return self.self_id(ts)
        if ref == "assistant":
            return self.s.entity("assistant", "assistant", "assistant", msg_id, ts)
        r = self.s.db.execute(
            "SELECT a.entity_id FROM entity_aliases a JOIN entities e ON e.id=a.entity_id "
            "WHERE a.alias=? AND e.kind='self'", (ref,)).fetchone()
        return r["entity_id"] if r else self.s.person(ref, msg_id, ts)

    def learn_self(self, handle, msg_id: str, ts: str) -> None:
        """A DM *to* someone, or something the user sent *from* somewhere, reveals the user's own handle."""
        if not handle or not isinstance(handle, str) or handle in ("assistant", "user"):
            return
        me = self.self_id(ts)
        kind = "email" if "@" in handle and not handle.startswith("@") else "handle"
        self.s.alias(me, handle, kind, msg_id)
        db = self.s.db
        old = db.execute("SELECT id FROM entities WHERE kind='person' AND external_id=?", (handle.lower(),)).fetchone()
        if old:  # we met this handle as a stranger before learning it was the user: merge into self
            for tbl, col in (("facts", "subject_id"), ("facts", "object_entity_id"), ("facts", "asserted_by"),
                             ("messages", "author_id")):
                db.execute(f"UPDATE {tbl} SET {col}=? WHERE {col}=?", (me, old["id"]))
            for col_t, col_i in (("src_type", "src_id"), ("dst_type", "dst_id")):  # links/tags that named the stranger
                db.execute(f"UPDATE OR IGNORE links SET {col_i}=? WHERE {col_t}='entity' AND {col_i}=?",
                           (str(me), str(old["id"])))
            db.execute("DELETE FROM links WHERE (src_type='entity' AND src_id=?) OR (dst_type='entity' AND dst_id=?)",
                       (str(old["id"]), str(old["id"])))  # duplicates the UPDATE OR IGNORE could not move
            db.execute("DELETE FROM entities WHERE id=?", (old["id"],))  # aliases cascade

    # ---- entry point ------------------------------------------------------------------------------
    def add(self, m: dict) -> None:
        s, db = self.s, self.s.db
        with s.lock:
            mid, ts = m["id"], m["ts"]
            if db.execute("SELECT 1 FROM messages WHERE id=?", (mid,)).fetchone():
                return  # idempotent
            try:
                db.execute("SAVEPOINT msg")
                if m.get("type") == "chat":
                    self._chat(m)
                else:
                    self._event(m)
                s.set_meta("now", max(ts, s.now or ts))
                db.execute("RELEASE msg")
                db.commit()
            except Exception as e:  # never lose the raw log because a structured step failed
                print(f"[ingest] {mid} structured step failed: {type(e).__name__}: {e}", file=sys.stderr)
                db.execute("ROLLBACK TO msg")
                db.execute("RELEASE msg")
                self._raw(m, source_kind=None, author=None, body=None, state="pending")
                s.set_meta("now", max(ts, s.now or ts))
                db.commit()

    # ---- raw log -------------------------------------------------------------------------------------
    def _raw(self, m: dict, *, source_kind, author, body, state, channel=None, thread=None, app_id=None) -> None:
        s = self.s
        s.db.execute(
            "INSERT INTO messages(id, ts, type, source, op, source_kind, author_id, channel, thread_id, app_id, "
            "body, raw_json, extract_state) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (m["id"], m["ts"], m.get("type", "event"), m.get("source"), m.get("op"), source_kind, author, channel,
             thread, app_id, body, json.dumps(m, ensure_ascii=False), state))
        if body:
            s.db.execute("INSERT INTO messages_fts(msg_id, text) VALUES (?,?)", (m["id"], body))

    # ---- chat ---------------------------------------------------------------------------------------------
    def _chat(self, m: dict) -> None:
        turns = m.get("turns") or []
        body = "\n".join(f"{t.get('role')}: {t.get('content')}" for t in turns)
        me = self.self_id(m["ts"])
        self._raw(m, source_kind="user_chat", author=me, body=body, state="pending")
        for i, t in enumerate(turns):
            self.s.db.execute("INSERT INTO chat_turns VALUES (?,?,?,?)", (m["id"], i, t.get("role"), t.get("content")))

    # ---- app events ------------------------------------------------------------------------------------------
    def _event(self, m: dict) -> None:
        s = self.s
        mid, ts, op, d = m["id"], m["ts"], m["op"], dict(m.get("data") or {})
        src = m.get("source", "inbound")
        kind = {"inbound": "inbound", "user": "user_action", "assistant": "assistant_action"}.get(src, "inbound")

        # learn who "I" am from the traffic itself (no hard-coded persona)
        if src == "inbound" and op == "add_message" and d.get("to"):
            self.learn_self(d["to"], mid, ts)
        if src == "user":
            self.learn_self(d.get("from"), mid, ts)

        author = {"user": self.self_id(ts), "assistant": self.who("assistant", mid, ts)}.get(src)
        if src == "inbound" or d.get("from"):
            author = self.who(d.get("from"), mid, ts) or author
        app_id = d.get("id") or d.get("key") or d.get("doc_id") or d.get("name")
        body = _text_of(op, d)
        needs_llm = op in TEXT_OPS and bool(body)  # free text may carry facts only a model can read
        channel = (d.get("channel") or d.get("to")) if op == "add_message" else None
        self._raw(m, source_kind=kind, author=author, body=body, state="pending" if needs_llm else "skipped",
                  channel=channel, thread=d.get("thread_id"), app_id=app_id)

        ctx = dict(mid=mid, ts=ts, kind=kind, author=author)
        if op in STRUCT:
            self._struct(op, d, ctx, patch=False)
        elif op in PATCH:
            self._struct(op, d, ctx, patch=True)
        elif op == "cancel_event":
            self._set(self.s.entity("event", d["id"], None, mid, ts), "status", "cancelled", ctx)
            self._relate(op, "event", d["id"], ctx, "cancels")
        elif op == "rsvp_event":
            ev = s.entity("event", d["id"], None, mid, ts)
            self._set(ev, "my_response", d["response"], ctx)
            if d.get("note"):
                self._set(ev, "response_note", d["note"], ctx)
            self._relate(op, "event", d["id"], ctx, "updates")
        elif op == "complete_reminder":
            self._set(s.entity("reminder", d["id"], None, mid, ts), "status", "done", ctx)
            self._relate(op, "reminder", d["id"], ctx, "updates")
        elif op == "add_person":
            self._person(d, ctx)
        elif op == "add_email":
            self._email(d, ctx)
        elif op in ("add_doc_comment", "add_task_comment"):
            k, key = ("doc", d.get("doc_id")) if op == "add_doc_comment" else ("task", d.get("key"))
            self._relate(op, k, key, ctx, "about")
        elif op == "add_message":
            self._slack(d, ctx)
        else:
            print(f"[ingest] {mid}: unhandled op {op!r} (raw log kept)", file=sys.stderr)

    # ---- helpers --------------------------------------------------------------------------------------------------
    def _set(self, subj: int, pred: str, value, ctx: dict, entity_ref: int | None = None) -> int:
        return self.s.assert_fact(subj, pred, None if value is None else str(value), msg_id=ctx["mid"], ts=ctx["ts"],
                                  object_entity_id=entity_ref, asserted_by=ctx["author"], source_kind=ctx["kind"],
                                  derivation="structured")

    def _is_entity_pred(self, pred: str) -> bool:
        r = self.s.db.execute("SELECT value_kind FROM predicates WHERE name=?", (pred,)).fetchone()
        return bool(r and r["value_kind"] == "entity")

    def _relate(self, op: str, kind: str, key, ctx: dict, rel: str) -> None:
        """Link this message to the app object, and to the message that created it."""
        if not key:
            return
        s = self.s
        e = s.entity(kind, key, None, ctx["mid"], ctx["ts"])
        s.link(("message", ctx["mid"]), ("entity", str(e)), "about", msg_id=ctx["mid"])
        origin = s.db.execute("SELECT origin_msg_id o FROM entities WHERE id=?", (e,)).fetchone()["o"]
        if origin and origin != ctx["mid"]:
            s.link(("message", ctx["mid"]), ("message", origin), rel, msg_id=ctx["mid"])

    def _struct(self, op: str, d: dict, ctx: dict, patch: bool) -> None:
        kind, idf, scalars, lists = (PATCH if patch else STRUCT)[op]
        s = self.s
        key = d.get(idf)
        ent = s.entity(kind, key, d.get("title") or d.get("name") or d.get("text") if not patch else None,
                       ctx["mid"], ctx["ts"])
        self._relate(op, kind, key, ctx, "updates" if patch else "about")
        for f, pred in scalars.items():
            if f in d and d[f] is not None:
                if self._is_entity_pred(pred):
                    ref = self.who(d[f], ctx["mid"], ctx["ts"])
                    self._set(ent, pred, d[f], ctx, entity_ref=ref)
                else:
                    self._set(ent, pred, d[f], ctx)
        for f, pred in lists.items():
            if f not in d or d[f] is None:
                continue
            keep: set[int] = set()
            for v in d[f]:
                ref = self.who(v, ctx["mid"], ctx["ts"]) if self._is_entity_pred(pred) else None
                self._set(ent, pred, v, ctx, entity_ref=ref)
                if ref:
                    keep.add(ref)
            if patch:  # a patch carries the full new list: drop whoever is no longer in it
                for r in s.db.execute("SELECT id, object_entity_id o FROM facts WHERE subject_id=? AND predicate=? "
                                      "AND status='active' AND valid_to IS NULL", (ent, pred)).fetchall():
                    if r["o"] not in keep:
                        s.close_fact(r["id"], ctx["ts"], ctx["mid"], "retracted")

    def _person(self, d: dict, ctx: dict) -> None:
        s = self.s
        handle = d.get("slack") or d.get("email") or d.get("id")
        pid = self.who(handle, ctx["mid"], ctx["ts"])
        if pid is None:
            return
        if d.get("name"):
            s.db.execute("UPDATE entities SET canonical_name=COALESCE(canonical_name, ?) WHERE id=?", (d["name"], pid))
            s.alias(pid, d["name"], "name", ctx["mid"])
        if d.get("email"):
            s.alias(pid, d["email"], "email", ctx["mid"])
            self._set(pid, "email", d["email"], ctx)
        for f, pred in (("title", "job_title"), ("team", "team"), ("slack", "slack_handle")):
            if d.get(f):
                self._set(pid, pred, d[f], ctx)
        s.link(("message", ctx["mid"]), ("entity", str(pid)), "about", msg_id=ctx["mid"])

    def _email(self, d: dict, ctx: dict) -> None:
        s = self.s
        tid = d.get("thread_id") or d["id"]
        th = s.entity("email_thread", tid, d.get("subject"), ctx["mid"], ctx["ts"])
        self._set(th, "subject", d.get("subject"), ctx)
        self._set(th, "folder", d.get("folder", "inbox"), ctx)
        sender = self.who(d.get("from"), ctx["mid"], ctx["ts"])
        self._set(th, "sender", d.get("from"), ctx, entity_ref=sender)
        for r in (d.get("to") or []) + (d.get("cc") or []):
            self._set(th, "recipient", r, ctx, entity_ref=self.who(r, ctx["mid"], ctx["ts"]))
        for lab in d.get("labels") or []:
            self._set(th, "label", lab, ctx)
            s.tag("message", ctx["mid"], str(lab))
        s.link(("message", ctx["mid"]), ("entity", str(th)), "about", msg_id=ctx["mid"])
        prev = s.db.execute("SELECT id FROM messages WHERE thread_id=? AND id<>? ORDER BY seq LIMIT 1",
                            (tid, ctx["mid"])).fetchone()
        if prev:
            s.link(("message", ctx["mid"]), ("message", prev["id"]), "thread_reply", msg_id=ctx["mid"])

    def _slack(self, d: dict, ctx: dict) -> None:
        s = self.s
        sender = self.who(d.get("from"), ctx["mid"], ctx["ts"])
        if d.get("channel"):
            ch = s.entity("channel", d["channel"], d["channel"], ctx["mid"], ctx["ts"])
            s.link(("message", ctx["mid"]), ("entity", str(ch)), "about", msg_id=ctx["mid"])
        if d.get("thread_id"):
            parent = s.db.execute("SELECT id FROM messages WHERE app_id=?", (d["thread_id"],)).fetchone()
            if parent:
                s.link(("message", ctx["mid"]), ("message", parent["id"]), "thread_reply", msg_id=ctx["mid"])
        for h in {w.strip(".,:;!?") for w in (d.get("text") or "").split() if w.startswith("@") and len(w) > 1}:
            ref = self.who(h, ctx["mid"], ctx["ts"])
            if ref and ref != sender:
                s.link(("message", ctx["mid"]), ("entity", str(ref)), "mentions", msg_id=ctx["mid"])
