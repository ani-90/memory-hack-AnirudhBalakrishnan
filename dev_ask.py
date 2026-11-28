"""Dev tool: ask the memory questions and see EVERYTHING that happened. Not used by the service.

Mode A - evaluator-style: replay the persona stream through the real MemorySystem and ask each sample
question right after the message it is attached to ("after"), exactly like the harness does.
  python dev_ask.py replay data/dev/persona_a                       # all 20 questions (~3 min, many model calls)
  python dev_ask.py replay data/dev/persona_a --only a-q04,a-q20    # just these (stops replaying once done)
  python dev_ask.py replay data/dev/persona_a --save runs/ask1.db   # keep the database for mode B

Mode B - ad hoc: ask a saved database (state at the END of whatever was replayed into it).
  python dev_ask.py ask runs/ask1.db "When is my dentist appointment?" "What is my locker number?"

Add --context to also print the exact memory lines that were sent to the answering model.
"""
import argparse
import json
import os
import re
import sys

if os.path.exists(".env"):  # same convention as server.py: before anything imports llm
    for _l in open(".env", encoding="utf-8"):
        _k, _s, _v = _l.strip().partition("=")
        if _s and _k and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
os.environ.setdefault("EMBED_CACHE", ".models")
sys.stdout.reconfigure(encoding="utf-8")

from memory import MemorySystem  # noqa: E402
from store import Store  # noqa: E402

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="mode", required=True)
r = sub.add_parser("replay")
r.add_argument("persona")
r.add_argument("--only", help="comma-separated question ids, e.g. a-q04,a-q20")
r.add_argument("--save", help="write the memory database to this file")
a_ = sub.add_parser("ask")
a_.add_argument("db")
a_.add_argument("questions", nargs="+")
for p in (r, a_):
    p.add_argument("--context", action="store_true", help="print the memory lines sent to the answering model")
args = ap.parse_args()


def show(ms: MemorySystem, qid: str, question: str, q: dict | None) -> None:
    out = ms.answer(question)
    print("=" * 100)
    print(f"{qid}" + (f"  [{q['category']}]  asked after {q['after']}  (difficulty {q['difficulty']})" if q else ""))
    print(f"Q: {question}")
    if q:
        print(f"EXPECT: {q['reference_answer']}")
        print(f"        key_facts={q['key_facts']}  forbidden={q['forbidden_facts']}  expect_abstain={q['expect_abstain']}")
        print(f"        expected evidence: {q['evidence']}")
    print(f"ANSWER: {out['answer']}")
    print("EVIDENCE: " + ("(none)" if not out["evidence"] else ""))
    for e in out["evidence"]:
        print(f"   {e['message_id']}: {e['text'][:150]}")
    for t in out["trace"]:
        print(f"TRACE: {t}")
    last = ms.recall.last
    if last:
        print(f"TOKENS (est.): planner {last.get('planner_tokens')} + context {last.get('context_tokens')} "
              f"(cap 4000 total incl. instructions)")
        if args.context:
            print("CONTEXT SENT TO MODEL:")
            for line in last["context"]:
                print("   " + line[:230])
            if last["dropped_for_budget"]:
                print(f"   (dropped for budget: {last['dropped_for_budget']})")
    if q:
        ans = out["answer"].lower()
        hit = [k for k in q["key_facts"] if k.lower() in ans]
        bad = [f for f in q["forbidden_facts"] if f.lower() in ans]
        abst = bool(re.search(r"don'?t have|do not have|no record|not sure|never", ans))
        verdict = []
        if q["expect_abstain"]:
            verdict.append("abstained: " + ("YES" if abst else "NO (expected abstain)"))
        else:
            verdict.append(f"key facts found {len(hit)}/{len(q['key_facts'])} {hit}")
        verdict.append("FORBIDDEN LEAKED: " + str(bad) if bad else "no forbidden facts")
        print("CRUDE CHECK: " + " | ".join(verdict) + "   (keyword check only; read the answer yourself)")
    print()


if args.mode == "ask":
    ms = MemorySystem(Store(args.db, open_existing=True))
    for i, question in enumerate(args.questions, 1):
        show(ms, f"ask{i}", question, None)
else:
    base = args.persona
    qs = [json.loads(l) for l in open(f"{base}/questions.jsonl", encoding="utf-8")]
    if args.only:
        want = set(args.only.split(","))
        qs = [q for q in qs if q["id"] in want]
    stream = [json.loads(l) for l in open(f"{base}/stream.jsonl", encoding="utf-8")]
    ids = [m["id"] for m in stream]
    qs.sort(key=lambda q: (ids.index(q["after"]) if q["after"] in ids else 10**6))
    last_needed = ids.index(qs[-1]["after"]) if qs else -1
    ms = MemorySystem(Store(args.save or ":memory:"))
    ms.reset()
    for m in stream:
        ms.add_message(m)
        print(f"  ingested {m['id']}", file=sys.stderr)
        for q in [q for q in qs if q["after"] == m["id"]]:
            show(ms, q["id"], q["question"], q)
        if args.only and ids.index(m["id"]) >= last_needed:
            break
    if args.save:
        ms.store.db.commit()
        print(f"database saved to {args.save}")
