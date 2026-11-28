"""Entity resolution + compact renderings of facts, shared by extraction, recall, forget and act."""
from __future__ import annotations

SELF_REFS = {"user", "me", "i", "myself", "self", "my"}  # the user's own handles are learned from traffic (aliases)


def find(store, ref: str) -> list[int]:
    """Candidate entity ids for a name/handle/email/object id, best (most connected) first."""
    r = (ref or "").strip()
    if not r:
        return []
    db = store.db
    if r.lower() in SELF_REFS:
        row = db.execute("SELECT id FROM entities WHERE kind='self'").fetchone()
        return [row["id"]] if row else []
    ids: list[int] = []

    def add(rows):
        for x in rows:
            if x[0] not in ids:
                ids.append(x[0])

    add(db.execute("SELECT entity_id FROM entity_aliases WHERE alias=?", (r,)).fetchall())
    add(db.execute("SELECT id FROM entities WHERE lower(external_id)=lower(?) OR lower(canonical_name)=lower(?)",
                   (r, r)).fetchall())
    if not ids:  # first-name / prefix match for people ("Kavya" -> @kavya, @kavya.m)
        like = r.lower().lstrip("@") + "%"
        add(db.execute("SELECT id FROM entities WHERE kind IN ('person','self') AND (lower(external_id) LIKE ? OR "
                       "lower(external_id) LIKE ? OR lower(canonical_name) LIKE ?)", (like, "@" + like, like)).fetchall())
        add(db.execute("SELECT entity_id FROM entity_aliases WHERE alias LIKE ? OR alias LIKE ?",
                       (r + " %", "% " + r)).fetchall())
    if not ids:  # app objects by title words ("dentist" -> Dentist - Dr. Shah)
        add(db.execute("SELECT id FROM entities WHERE kind NOT IN ('person','self','channel') AND "
                       "lower(canonical_name) LIKE ?", ("%" + r.lower() + "%",)).fetchall())

    def weight(eid):
        n = db.execute("SELECT (SELECT COUNT(*) FROM facts WHERE subject_id=? OR object_entity_id=?) + "
                       "(SELECT COUNT(*) FROM links WHERE (dst_type='entity' AND dst_id=?))", (eid, eid, str(eid))).fetchone()[0]
        return -n
    return sorted(ids, key=weight)


def resolve(store, ing, ref: str | None, ts: str, msg_id: str, kind: str = "topic") -> int | None:
    """Entity id for a reference, creating a new entity if it is genuinely new."""
    if not ref or not isinstance(ref, str):
        return None
    r = ref.strip()
    if not r:
        return None
    hit = find(store, r)
    if hit:
        return hit[0]
    if r.startswith("@") or ("@" in r and " " not in r):
        return ing.who(r, msg_id, ts)
    return store.entity(kind, r.lower(), r, msg_id, ts)


def name_of(store, eid: int | None) -> str:
    if eid is None:
        return "?"
    r = store.db.execute("SELECT kind, canonical_name, external_id FROM entities WHERE id=?", (eid,)).fetchone()
    if not r:
        return "?"
    if r["kind"] == "self":
        return "user"
    return r["canonical_name"] or r["external_id"] or "?"


def roster(store, limit: int = 30) -> list[str]:
    """One line per known person: handle = name (relationship)."""
    db = store.db
    rows = db.execute("SELECT id, external_id, canonical_name FROM entities WHERE kind='person' ORDER BY id DESC "
                      "LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        rel = db.execute("SELECT object_text FROM facts WHERE subject_id=? AND predicate='relationship_to_user' AND "
                         "status='active' LIMIT 1", (r["id"],)).fetchone()
        nm = f" = {r['canonical_name']}" if r["canonical_name"] and r["canonical_name"] != r["external_id"] else ""
        out.append(f"{r['external_id']}{nm}" + (f" ({rel['object_text']})" if rel else ""))
    return out


def fact_text(store, f) -> str:
    """Human-readable claim for a facts row (sqlite Row)."""
    subj = name_of(store, f["subject_id"])
    obj = f["object_text"] if f["object_text"] is not None else name_of(store, f["object_entity_id"])
    return f"{subj} | {f['predicate']} = {obj}"


def fact_line(store, f, with_prior: bool = True) -> str:
    """Context line for the LLM: id, claim, validity, who/where it came from, and what it replaced."""
    db = store.db
    who = name_of(store, f["asserted_by"]) if f["asserted_by"] else "?"
    span = f"{f['valid_from'][:16]} -> {f['valid_to'][:16] if f['valid_to'] else 'now'}"
    line = f"[F{f['id']}] {fact_text(store, f)} | {span} | {f['status']} | by {who} ({f['source_kind']}) in {f['origin_msg_id']}"
    if with_prior and f["status"] == "active":
        prev = db.execute("SELECT object_text, valid_to, closed_by_msg, origin_msg_id FROM facts WHERE superseded_by=? "
                          "ORDER BY valid_to DESC LIMIT 2", (f["id"],)).fetchall()
        if prev:
            line += " | previously: " + "; ".join(f"{p['object_text']} (until {(p['valid_to'] or '')[:16]}, {p['origin_msg_id']})"
                                                  for p in prev)
    return line
