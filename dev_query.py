"""Dev helper: run SQL against a memory .db file and print an aligned table.

  python dev_query.py runs/persona_a.db "SELECT * FROM v_current_facts"
  python dev_query.py runs/persona_a.db --tables        # list tables/views with row counts
"""
import sqlite3
import sys

sys.stdout.reconfigure(encoding="utf-8")
db = sqlite3.connect(sys.argv[1])
db.row_factory = sqlite3.Row
if sys.argv[2] == "--tables":
    for r in db.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE '%\\_fts\\_%' "
                        "ESCAPE '\\' AND name NOT LIKE 'sqlite_%' ORDER BY type DESC, name"):
        n = db.execute(f"SELECT COUNT(*) FROM {r['name']}").fetchone()[0]
        print(f"{r['type']:5} {r['name']:20} {n:5} rows")
    sys.exit()
cur = db.execute(sys.argv[2])
rows = cur.fetchall()
if not rows:
    print("(no rows)")
    sys.exit()
cols = rows[0].keys()
w = [min(48, max(len(c), *(len(str(r[c]) if r[c] is not None else "") for r in rows))) for c in cols]
print(" | ".join(c.ljust(x) for c, x in zip(cols, w)))
print("-+-".join("-" * x for x in w))
for r in rows:
    print(" | ".join((str(r[c]).replace("\n", " ") if r[c] is not None else "").ljust(x)[:x] for c, x in zip(cols, w)))
print(f"({len(rows)} rows)")
