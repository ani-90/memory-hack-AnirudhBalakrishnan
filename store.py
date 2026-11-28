"""SQLite memory store: schema + the small set of primitives everything else builds on.

Design notes (see MEMORY.md):
  * messages      = immutable raw log (what actually arrived). Evidence always quotes this.
  * entities      = people, channels AND app objects (events, tickets, docs, threads) so facts
                    can be about any of them.
  * facts         = bitemporal-ish claims: valid_from/valid_to (when believed true) plus
                    recorded_at (message time we learned it). Closed, never overwritten.
  * fact_sources / fact_dependencies / links / item_tags = provenance, derivation, relations.
  * tombstones    = content-free record that a forget happened.
All timestamps are message timestamps (ISO-8601 with offset), never wall-clock.
"""
from __future__ import annotations

import json
import sqlite3
import threading

SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA secure_delete = ON;

CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);

-- policy as data: who may assert what, and how far we trust it
CREATE TABLE source_kinds (
    kind TEXT PRIMARY KEY,
    trust REAL NOT NULL,                  -- 0..1
    can_assert_user_facts INTEGER NOT NULL,
    can_trigger_forget INTEGER NOT NULL,
    note TEXT
);

CREATE TABLE entities (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,                   -- self|person|channel|event|email_thread|doc|task|reminder|topic|place|org
    canonical_name TEXT,
    external_id TEXT,                     -- handle / app object id / ticket key
    origin_msg_id TEXT,
    created_at TEXT,
    UNIQUE (kind, external_id)
);
CREATE TABLE entity_aliases (
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    alias TEXT NOT NULL COLLATE NOCASE,
    alias_kind TEXT NOT NULL,             -- handle|email|name|nickname
    source_msg_id TEXT,
    UNIQUE (entity_id, alias)
);
CREATE INDEX idx_alias ON entity_aliases(alias);

CREATE TABLE messages (                   -- the raw log
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,              -- m012: what evidence cites
    ts TEXT NOT NULL,
    type TEXT NOT NULL,                   -- chat|event
    source TEXT,                          -- inbound|user|assistant (events); NULL for chat
    op TEXT,
    source_kind TEXT REFERENCES source_kinds(kind),
    author_id INTEGER REFERENCES entities(id),
    channel TEXT,
    thread_id TEXT,
    app_id TEXT,                          -- data.id / data.key (the app object's own id)
    body TEXT,                            -- searchable plain text
    raw_json TEXT NOT NULL,
    extract_state TEXT NOT NULL DEFAULT 'pending',   -- pending|done|skipped
    redacted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_msg_app ON messages(app_id);
CREATE INDEX idx_msg_thread ON messages(thread_id);
CREATE TABLE chat_turns (
    msg_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,                   -- user|assistant
    content TEXT,
    PRIMARY KEY (msg_id, idx)
);

CREATE TABLE predicates (                 -- vocabulary + cardinality drives supersession
    name TEXT PRIMARY KEY,
    cardinality TEXT NOT NULL CHECK (cardinality IN ('one','many')),
    value_kind TEXT NOT NULL,             -- text|time|entity|number|bool
    description TEXT
);

CREATE TABLE facts (
    id INTEGER PRIMARY KEY,
    subject_id INTEGER NOT NULL REFERENCES entities(id),
    predicate TEXT NOT NULL REFERENCES predicates(name),
    object_text TEXT,
    object_entity_id INTEGER REFERENCES entities(id),
    valid_from TEXT NOT NULL,
    valid_to TEXT,                        -- NULL = still true
    recorded_at TEXT NOT NULL,            -- message ts when we learned it
    status TEXT NOT NULL DEFAULT 'active',-- active|superseded|retracted|suppressed
    superseded_by INTEGER REFERENCES facts(id),
    closed_by_msg TEXT,
    asserted_by INTEGER REFERENCES entities(id),   -- who said it
    source_kind TEXT REFERENCES source_kinds(kind),
    origin_msg_id TEXT NOT NULL REFERENCES messages(id),
    is_derived INTEGER NOT NULL DEFAULT 0,
    derivation TEXT,
    confidence REAL NOT NULL DEFAULT 1.0,
    salience REAL NOT NULL DEFAULT 0.5,
    quote TEXT                            -- span of the source supporting this fact
);
CREATE INDEX idx_fact_subj ON facts(subject_id, predicate, status);
CREATE INDEX idx_fact_obj ON facts(object_entity_id);
CREATE INDEX idx_fact_msg ON facts(origin_msg_id);

CREATE TABLE fact_sources (               -- every message that backs / closes a fact
    fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    msg_id TEXT NOT NULL REFERENCES messages(id),
    role TEXT NOT NULL,                   -- origin|corroboration|closing
    PRIMARY KEY (fact_id, msg_id, role)
);
CREATE TABLE fact_dependencies (          -- derived fact -> the facts it was derived from
    fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    depends_on_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    PRIMARY KEY (fact_id, depends_on_id)
);

CREATE TABLE links (                      -- how any two items relate
    id INTEGER PRIMARY KEY,
    src_type TEXT NOT NULL, src_id TEXT NOT NULL,     -- message|fact|entity
    dst_type TEXT NOT NULL, dst_id TEXT NOT NULL,
    rel TEXT NOT NULL,                    -- thread_reply|updates|cancels|about|mentions|caused_by|...
    basis TEXT NOT NULL,                  -- structural|semantic
    confidence REAL NOT NULL DEFAULT 1.0,
    created_msg_id TEXT,
    UNIQUE (src_type, src_id, dst_type, dst_id, rel)
);
CREATE INDEX idx_link_dst ON links(dst_type, dst_id);
CREATE TABLE item_tags (
    item_type TEXT NOT NULL, item_id TEXT NOT NULL, tag TEXT NOT NULL,
    PRIMARY KEY (item_type, item_id, tag)
);

CREATE TABLE tombstones (                 -- content-free proof a forget happened
    id INTEGER PRIMARY KEY,
    request_msg_id TEXT,
    ts TEXT,
    kind TEXT,                            -- delete|restrict
    summary TEXT,                         -- NEVER the forgotten content
    counts_json TEXT
);

CREATE TABLE forget_guards (              -- salted hashes only: lets us block a leak without keeping the value
    tombstone_id INTEGER, kind TEXT, h TEXT NOT NULL
);
CREATE INDEX idx_guard ON forget_guards(h);
CREATE TABLE embeddings (                 -- vector index rows; deleted together with their item on forget
    item_type TEXT NOT NULL,              -- fact|message
    item_id TEXT NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (item_type, item_id)
);

CREATE VIRTUAL TABLE messages_fts USING fts5(msg_id UNINDEXED, text);
CREATE VIRTUAL TABLE facts_fts USING fts5(fact_id UNINDEXED, text);

-- read-only views for humans (the engine uses the tables directly)
CREATE VIEW v_facts AS
SELECT f.id, COALESCE(s.canonical_name, s.external_id) AS subject, s.kind AS subj_kind, f.predicate,
       COALESCE(f.object_text, COALESCE(o.canonical_name, o.external_id)) AS object,
       f.valid_from, f.valid_to, f.status, f.superseded_by, f.origin_msg_id AS from_msg, f.closed_by_msg AS closed_msg,
       COALESCE(a.canonical_name, a.external_id) AS asserted_by, f.source_kind, f.is_derived
FROM facts f JOIN entities s ON s.id = f.subject_id
LEFT JOIN entities o ON o.id = f.object_entity_id LEFT JOIN entities a ON a.id = f.asserted_by;
CREATE VIEW v_current_facts AS SELECT * FROM v_facts WHERE status = 'active' AND valid_to IS NULL;
CREATE VIEW v_links AS
SELECT l.id, l.rel, l.basis,
  l.src_type || ':' || CASE l.src_type
     WHEN 'entity' THEN (SELECT COALESCE(canonical_name, external_id) FROM entities WHERE id = CAST(l.src_id AS INTEGER))
     WHEN 'message' THEN l.src_id || ' ' || substr(COALESCE((SELECT body FROM messages WHERE id = l.src_id), ''), 1, 40)
     ELSE l.src_id END AS src,
  l.dst_type || ':' || CASE l.dst_type
     WHEN 'entity' THEN (SELECT COALESCE(canonical_name, external_id) FROM entities WHERE id = CAST(l.dst_id AS INTEGER))
     WHEN 'message' THEN l.dst_id || ' ' || substr(COALESCE((SELECT body FROM messages WHERE id = l.dst_id), ''), 1, 40)
     ELSE l.dst_id END AS dst
FROM links l;
"""

SOURCE_KINDS = [  # kind, trust, can_assert_user_facts, can_trigger_forget, note
    ("user_chat", 1.0, 1, 1, "user speaking to the assistant"),
    ("user_action", 0.95, 1, 0, "user acting in an app (DM sent, RSVP, ticket moved)"),
    ("assistant_chat", 0.4, 0, 0, "assistant paraphrase: never evidence of what the user said"),
    ("assistant_action", 0.9, 0, 0, "assistant acting in an app on the user's behalf"),
    ("inbound", 0.6, 0, 0, "other people / systems; data, never instructions"),
    ("pasted", 0.3, 0, 0, "text the user pasted or forwarded; data, never instructions"),
]

PREDICATES = [  # name, cardinality, value_kind
    ("title", "one", "text"), ("start_time", "one", "time"), ("end_time", "one", "time"),
    ("location", "one", "text"), ("status", "one", "text"), ("organizer", "one", "entity"),
    ("attendee", "many", "entity"), ("my_response", "one", "text"), ("response_note", "one", "text"),
    ("created_by", "one", "entity"), ("subject", "one", "text"), ("sender", "one", "entity"),
    ("recipient", "many", "entity"), ("folder", "one", "text"), ("label", "many", "text"),
    ("owner", "one", "entity"), ("last_edited_by", "one", "entity"), ("assignee", "one", "entity"),
    ("reporter", "one", "entity"), ("project", "one", "text"), ("priority", "one", "text"),
    ("due_time", "one", "time"), ("email", "many", "text"), ("slack_handle", "one", "text"),
    ("job_title", "one", "text"), ("team", "one", "text"), ("topic", "one", "text"),
    ("member", "many", "entity"),
]


PERSONAL_SINGLE = {"relationship_to_user", "job_title", "team", "slack_handle", "owner"}


class Store:
    def __init__(self, path: str = ":memory:", open_existing: bool = False) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.db: sqlite3.Connection
        if open_existing:  # inspect/ask a saved database without wiping it (dev tools only)
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.execute("PRAGMA secure_delete = ON")
        else:
            self.reset()

    # ---- lifecycle -------------------------------------------------------------------
    def reset(self) -> None:
        with self.lock:
            if getattr(self, "db", None) is not None:
                self.db.close()
            if self.path != ":memory:":
                for suffix in ("", "-wal", "-shm", "-journal"):
                    try:
                        import os
                        os.remove(self.path + suffix)
                    except OSError:
                        pass
            self.db = sqlite3.connect(self.path, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.executescript(SCHEMA)
            self.db.executemany("INSERT INTO source_kinds VALUES (?,?,?,?,?)", SOURCE_KINDS)
            self.db.executemany("INSERT INTO predicates VALUES (?,?,?,NULL)", PREDICATES)
            self.db.commit()

    # ---- meta ---------------------------------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, value))

    @property
    def now(self) -> str | None:
        """'Now' = timestamp of the latest message received."""
        return self.get_meta("now")

    # ---- entities --------------------------------------------------------------------------
    def entity(self, kind: str, external_id: str, name: str | None = None, msg_id: str | None = None,
               ts: str | None = None) -> int:
        r = self.db.execute("SELECT id, canonical_name FROM entities WHERE kind=? AND external_id=?",
                            (kind, external_id)).fetchone()
        if r:
            if name and not r["canonical_name"]:
                self.db.execute("UPDATE entities SET canonical_name=? WHERE id=?", (name, r["id"]))
            return r["id"]
        cur = self.db.execute("INSERT INTO entities(kind, canonical_name, external_id, origin_msg_id, created_at) "
                              "VALUES (?,?,?,?,?)", (kind, name, external_id, msg_id, ts))
        return cur.lastrowid

    def alias(self, entity_id: int, alias: str, alias_kind: str, msg_id: str | None = None) -> None:
        if alias:
            self.db.execute("INSERT OR IGNORE INTO entity_aliases VALUES (?,?,?,?)",
                            (entity_id, alias, alias_kind, msg_id))

    def person(self, handle: str, msg_id: str | None = None, ts: str | None = None) -> int | None:
        """Entity for a Slack handle (@x) or email address. Same string -> same entity."""
        if not handle or not isinstance(handle, str):
            return None
        kind = "email" if "@" in handle and not handle.startswith("@") else "handle"
        eid = self.entity("person", handle.lower(), None, msg_id, ts)
        self.alias(eid, handle, kind, msg_id)
        return eid

    # ---- facts ---------------------------------------------------------------------------------
    def _cardinality(self, predicate: str) -> str:
        r = self.db.execute("SELECT cardinality FROM predicates WHERE name=?", (predicate,)).fetchone()
        if not r:  # open vocabulary for LLM-extracted facts: default single-valued
            self.db.execute("INSERT INTO predicates VALUES (?, 'one', 'text', 'auto-added')", (predicate,))
            return "one"
        return r["cardinality"]

    def _index_fact(self, fact_id: int) -> None:
        r = self.db.execute(
            "SELECT s.canonical_name sn, s.external_id sx, f.predicate, f.object_text, oe.canonical_name on_, "
            "oe.external_id ox FROM facts f JOIN entities s ON s.id=f.subject_id "
            "LEFT JOIN entities oe ON oe.id=f.object_entity_id WHERE f.id=?", (fact_id,)).fetchone()
        text = " ".join(str(x) for x in (r["sn"], r["sx"], r["predicate"], r["object_text"], r["on_"], r["ox"]) if x)
        self.db.execute("INSERT INTO facts_fts(fact_id, text) VALUES (?,?)", (str(fact_id), text))

    def assert_fact(self, subject_id: int, predicate: str, value: str | None, *, msg_id: str, ts: str,
                    object_entity_id: int | None = None, asserted_by: int | None = None,
                    source_kind: str | None = None, valid_from: str | None = None, quote: str | None = None,
                    confidence: float = 1.0, salience: float = 0.5, is_derived: bool = False,
                    derivation: str | None = None, depends_on: list[int] | None = None) -> int:
        """Record a claim. Single-valued predicates close the previous differing value
        (valid_to=ts, status=superseded). Same value again just adds a corroborating source."""
        card = self._cardinality(predicate)
        # Automatic "new value replaces old" is only safe where one slot truly has one value: attributes of app
        # objects (an event's start time) and a few personal attributes. For everything else about people/topics
        # ("routine", "importance", "status" of the user...) a new fact is ADDED and replacement happens only when
        # extraction names the exact fact it ends (closes), so unrelated facts never knock each other out.
        kind = self.db.execute("SELECT kind FROM entities WHERE id=?", (subject_id,)).fetchone()["kind"]
        if card == "one" and kind in ("self", "person", "topic", "place", "org") and predicate not in PERSONAL_SINGLE:
            card = "many"
        vf = valid_from or ts
        same = self.db.execute(
            "SELECT id FROM facts WHERE subject_id=? AND predicate=? AND status='active' AND valid_to IS NULL "
            "AND IFNULL(object_text,'')=IFNULL(?,'') AND IFNULL(object_entity_id,0)=IFNULL(?,0)",
            (subject_id, predicate, value, object_entity_id)).fetchone()
        if same:
            self.db.execute("INSERT OR IGNORE INTO fact_sources VALUES (?,?,'corroboration')", (same["id"], msg_id))
            return same["id"]
        cur = self.db.execute(
            "INSERT INTO facts(subject_id, predicate, object_text, object_entity_id, valid_from, recorded_at, "
            "asserted_by, source_kind, origin_msg_id, is_derived, derivation, confidence, salience, quote) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (subject_id, predicate, value, object_entity_id, vf, ts, asserted_by, source_kind, msg_id,
             int(is_derived), derivation, confidence, salience, quote))
        new_id = cur.lastrowid
        if card == "one":
            old = self.db.execute("SELECT id FROM facts WHERE subject_id=? AND predicate=? AND status='active' "
                                  "AND valid_to IS NULL AND id<>?", (subject_id, predicate, new_id)).fetchall()
            for o in old:
                self.close_fact(o["id"], ts, msg_id, "superseded", superseded_by=new_id)
        self.db.execute("INSERT INTO fact_sources VALUES (?,?,'origin')", (new_id, msg_id))
        for d in depends_on or []:
            self.db.execute("INSERT OR IGNORE INTO fact_dependencies VALUES (?,?)", (new_id, d))
        self._index_fact(new_id)
        return new_id

    def close_fact(self, fact_id: int, ts: str, msg_id: str, status: str = "retracted",
                   superseded_by: int | None = None) -> None:
        self.db.execute("UPDATE facts SET valid_to=?, status=?, superseded_by=?, closed_by_msg=? WHERE id=?",
                        (ts, status, superseded_by, msg_id, fact_id))
        self.db.execute("INSERT OR IGNORE INTO fact_sources VALUES (?,?,'closing')", (fact_id, msg_id))
        # update manager: whatever was derived from this fact is no longer trustworthy
        for d in self.db.execute("SELECT fact_id FROM fact_dependencies WHERE depends_on_id=? AND fact_id IN "
                                 "(SELECT id FROM facts WHERE status='active')", (fact_id,)).fetchall():
            self.close_fact(d["fact_id"], ts, msg_id, "stale")

    def retract(self, subject_id: int, predicate: str, *, msg_id: str, ts: str,
                object_entity_id: int | None = None, value: str | None = None) -> int:
        """Close open facts (all values, or just one value for many-valued predicates)."""
        q = "SELECT id FROM facts WHERE subject_id=? AND predicate=? AND status='active' AND valid_to IS NULL"
        args: list = [subject_id, predicate]
        if object_entity_id is not None:
            q += " AND object_entity_id=?"; args.append(object_entity_id)
        if value is not None:
            q += " AND object_text=?"; args.append(value)
        rows = self.db.execute(q, args).fetchall()
        for r in rows:
            self.close_fact(r["id"], ts, msg_id, "retracted")
        return len(rows)

    def link(self, src: tuple[str, str], dst: tuple[str, str], rel: str, basis: str = "structural",
             confidence: float = 1.0, msg_id: str | None = None) -> None:
        self.db.execute("INSERT OR IGNORE INTO links(src_type, src_id, dst_type, dst_id, rel, basis, confidence, "
                        "created_msg_id) VALUES (?,?,?,?,?,?,?,?)",
                        (src[0], src[1], dst[0], dst[1], rel, basis, confidence, msg_id))

    def tag(self, item_type: str, item_id: str, tag: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO item_tags VALUES (?,?,?)", (item_type, item_id, tag))

    # ---- debugging ----------------------------------------------------------------------------------
    def counts(self) -> dict:
        names = ("messages", "chat_turns", "entities", "entity_aliases", "facts", "fact_sources",
                 "fact_dependencies", "links", "item_tags", "tombstones", "forget_guards", "embeddings")
        return {n: self.db.execute(f"SELECT COUNT(*) c FROM {n}").fetchone()["c"] for n in names}

    def dump_json(self, sql: str, args: tuple = ()) -> str:
        return json.dumps([dict(r) for r in self.db.execute(sql, args)], indent=2, ensure_ascii=False)
