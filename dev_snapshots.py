"""Dev tool: replay a persona through the real MemorySystem and save the memory (a) as it was right after each message a
question is attached to ("after"), and (b) at the end. Used by the layer-1 and layer-2 evaluations.

  python dev_snapshots.py data/dev/persona_a runs/s1
    -> runs/s1_after_m015.db, runs/s1_after_m036.db, ... and runs/s1_final.db
"""
import json
import os
import sys
import time

if os.path.exists(".env"):
    for _l in open(".env", encoding="utf-8"):
        _k, _s, _v = _l.strip().partition("=")
        if _s and _k and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
os.environ.setdefault("EMBED_CACHE", ".models")
sys.stdout.reconfigure(encoding="utf-8")

from memory import MemorySystem  # noqa: E402

persona, prefix = sys.argv[1], sys.argv[2]
os.environ["EXTRACT_LOG_FILE"] = prefix + "_extract_log.jsonl"
if os.path.exists(os.environ["EXTRACT_LOG_FILE"]):
    os.remove(os.environ["EXTRACT_LOG_FILE"])
stream = [json.loads(l) for l in open(f"{persona}/stream.jsonl", encoding="utf-8")]
after = {json.loads(l)["after"] for l in open(f"{persona}/questions.jsonl", encoding="utf-8")}
ms = MemorySystem()
ms.reset()
t0 = time.time()


def snap(path: str) -> None:
    ms.store.db.commit()
    if os.path.exists(path):
        os.remove(path)
    ms.store.db.execute("VACUUM INTO ?", (path,))


for m in stream:
    ms.add_message(m)
    if m["id"] in after:
        snap(f"{prefix}_after_{m['id']}.db")
        print(f"snapshot after {m['id']} ({time.time() - t0:.0f}s)", flush=True)
snap(f"{prefix}_final.db")
print(f"final saved ({time.time() - t0:.0f}s)", flush=True)
