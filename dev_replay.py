"""Dev helper (not used by the service): replay a persona stream through ingestion and inspect the tables.

  python dev_replay.py data/dev/persona_a            # summary
  python dev_replay.py data/dev/persona_a --db x.db  # also keep the sqlite file to open in a viewer
"""
import argparse
import json
import os
import sys
import time

if os.path.exists(".env"):  # same convention as server.py: read .env before anything imports llm
    for _l in open(".env", encoding="utf-8"):
        _k, _s, _v = _l.strip().partition("=")
        if _s and _k and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
os.environ.setdefault("EMBED_CACHE", ".models")

from extract import Extractor
from forget import ForgetEngine
from ingest import Ingestor
from store import Store
from vec import Vectors

ap = argparse.ArgumentParser()
ap.add_argument("persona")
ap.add_argument("--db", default=":memory:")
ap.add_argument("--upto", help="stop after this message id, e.g. m028")
ap.add_argument("--extract", action="store_true", help="also run LLM extraction (costs model calls)")
a = ap.parse_args()

st = Store(a.db)
ing = Ingestor(st)
vec = Vectors(st)
ext = Extractor(st, ing, vec, ForgetEngine(st, vec))
for line in open(f"{a.persona}/stream.jsonl", encoding="utf-8"):
    m = json.loads(line)
    ing.add(m)
    if a.extract:
        before = st.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        t = time.time()
        r = st.db.execute("SELECT body FROM messages WHERE id=?", (m["id"],)).fetchone()
        if r and r["body"]:
            vec.add("message", m["id"], r["body"])
        ext.run(m["id"])
        st.db.commit()
        n = st.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] - before
        state = st.db.execute("SELECT extract_state FROM messages WHERE id=?", (m["id"],)).fetchone()[0]
        print(f"  {m['id']} {m['type']:5} -> {state:7} +{n} facts ({time.time()-t:.1f}s)", file=sys.stderr)
    if a.upto and m["id"] == a.upto:
        break

out = sys.stdout
if hasattr(out, "reconfigure"):
    out.reconfigure(encoding="utf-8")
print("row counts:", st.counts(), "| now =", st.now)


def show(title, sql, args=()):
    print(f"\n--- {title}")
    for r in st.db.execute(sql, args):
        print("  ", " | ".join("" if v is None else str(v) for v in tuple(r)))


show("entities by kind", "SELECT kind, COUNT(*) n, GROUP_CONCAT(COALESCE(canonical_name, external_id), ', ') "
                         "FROM entities GROUP BY kind")
show("self aliases (learned from traffic, not hard-coded)",
     "SELECT a.alias, a.alias_kind, a.source_msg_id FROM entity_aliases a JOIN entities e ON e.id=a.entity_id "
     "WHERE e.kind='self'")
show("history of single-valued facts that changed (supersession)",
     "SELECT e.external_id, f.predicate, f.object_text, f.valid_from, f.valid_to, f.status, f.origin_msg_id, "
     "f.closed_by_msg FROM facts f JOIN entities e ON e.id=f.subject_id WHERE f.id IN "
     "(SELECT id FROM facts WHERE status<>'active') OR f.superseded_by IS NOT NULL ORDER BY e.external_id, f.valid_from")
show("current facts for event evt_dentist",
     "SELECT f.predicate, f.object_text, f.valid_from, f.status FROM facts f JOIN entities e ON e.id=f.subject_id "
     "WHERE e.external_id='evt_dentist' ORDER BY f.predicate, f.valid_from")
show("links", "SELECT src_id, rel, dst_type, dst_id, basis FROM links WHERE rel<>'about' ORDER BY id")
show("extract_state of raw log", "SELECT type, extract_state, COUNT(*) FROM messages GROUP BY 1,2")
show("sources by kind", "SELECT source_kind, COUNT(*) FROM messages GROUP BY 1")
show("INTEGRITY: dangling links (expect none)",
     "SELECT id, src_type, src_id, dst_type, dst_id FROM links l WHERE "
     "(src_type='entity' AND NOT EXISTS (SELECT 1 FROM entities WHERE id=CAST(src_id AS INT))) OR "
     "(dst_type='entity' AND NOT EXISTS (SELECT 1 FROM entities WHERE id=CAST(dst_id AS INT))) OR "
     "(src_type='message' AND NOT EXISTS (SELECT 1 FROM messages WHERE id=src_id)) OR "
     "(dst_type='message' AND NOT EXISTS (SELECT 1 FROM messages WHERE id=dst_id))")
show("INTEGRITY: facts whose subject/object entity is missing (expect none)",
     "SELECT id FROM facts f WHERE NOT EXISTS (SELECT 1 FROM entities WHERE id=f.subject_id) OR "
     "(object_entity_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM entities WHERE id=f.object_entity_id))")
show("INTEGRITY: single-valued predicates with >1 open value (expect none)",
     "SELECT subject_id, predicate, COUNT(*) FROM facts f JOIN predicates p ON p.name=f.predicate "
     "WHERE p.cardinality='one' AND f.status='active' AND f.valid_to IS NULL GROUP BY 1,2 HAVING COUNT(*)>1")
show("FTS check: 'peanut' / 'fever'",
     "SELECT msg_id, substr(text,1,70) FROM messages_fts WHERE messages_fts MATCH 'peanut OR fever'")
