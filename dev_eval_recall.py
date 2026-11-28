"""Layer-2 evaluation: for each question, was the right material in the context sent to the ANSWERING model?
(dev tool; one planner model call per question, no answer call)

  python dev_eval_recall.py data/dev/persona_a eval/gold_recall_persona_a.json runs/s1 runs/s2 runs/s3
needs the snapshots written by:  python dev_snapshots.py data/dev/persona_a runs/s1
"""
import json
import os
import re
import statistics
import sys
import time

if os.path.exists(".env"):
    for _l in open(".env", encoding="utf-8"):
        _k, _s, _v = _l.strip().partition("=")
        if _s and _k and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
os.environ.setdefault("EMBED_CACHE", ".models")
sys.stdout.reconfigure(encoding="utf-8")

from recall import Recall  # noqa: E402
from store import Store  # noqa: E402
from vec import Vectors  # noqa: E402

persona, goldp, prefixes = sys.argv[1], sys.argv[2], sys.argv[3:]
gold = json.load(open(goldp, encoding="utf-8"))["questions"]
questions = [json.loads(l) for l in open(f"{persona}/questions.jsonl", encoding="utf-8")]
questions.sort(key=lambda q: q["id"])


def match(spec, text):
    return not any(n in text for n in spec.get("none_of", [])) and all(any(a in text for a in g) for g in spec["keys"])


def fact_rows(store, keys):
    rows = []
    for k in keys:
        if k.startswith("F") and k[1:].isdigit():
            r = store.db.execute("SELECT subject, predicate, object, status, valid_to FROM v_facts WHERE id=?", (int(k[1:]),)).fetchone()
            if r:
                rows.append((k, f"{r['subject']} {r['predicate']} {r['object']}".lower(), r["status"] == "active" and r["valid_to"] is None))
    return rows


results = []  # one dict per (run, question)
for pre in prefixes:
    for q in questions:
        path = f"{pre}_after_{q['after']}.db"
        store = Store(path, open_existing=True)
        rc = Recall(store, Vectors(store))
        t0 = time.time()
        c = rc.build_context(q["question"])
        dt_ = time.time() - t0
        g = gold.get(q["id"], {})
        facts = fact_rows(store, c["keys"])
        msg_lines = [(k, line.lower()) for k, line in zip(c["keys"], c["ctx"]) if not (k.startswith("F") and k[1:].isdigit())]
        need_res, first_rank = [], None
        needed_keys = set()
        for spec in g.get("need", []):
            hit_f = [k for k, t, act in facts if match(spec, t) and (spec.get("status") == "any" or act)]
            hit_m = [k for k, t in msg_lines if match(spec, t)]
            need_res.append({"name": spec["name"], "fact": bool(hit_f), "msg": bool(hit_m), "ok": bool(hit_f or hit_m)})
            needed_keys |= set(hit_f) | set(hit_m)
        for i, k in enumerate(c["keys"], 1):
            if k in needed_keys:
                first_rank = i
                break
        stale = [spec["name"] for spec in g.get("stale", []) if any(match(spec, t) and act for _, t, act in facts)]
        blob = " ".join(c["ctx"]).lower()
        forb = [w for w in g.get("forbidden", []) if w in blob]
        n_lines = len(c["ctx"])
        results.append({"pre": pre, "q": q, "need": need_res, "stale": stale, "forb": forb, "lines": n_lines,
                        "needed_lines": len(needed_keys), "tokens": c["used1"] + c["spent"], "rank": first_rank,
                        "planner_failed": c["planner_failed"], "sec": dt_, "plan": c["plan"], "missing": [n["name"] for n in need_res if not n["ok"]]})
        print(f"  {pre} {q['id']} done", file=sys.stderr)

R = len(prefixes)
byrun = {p: [r for r in results if r["pre"] == p] for p in prefixes}


def cov(rs, key="ok"):
    tot = sum(len(r["need"]) for r in rs)
    return 100 * sum(sum(n[key] for n in r["need"]) for r in rs) / max(1, tot)


def fmt(vals, f="{:5.1f}"):
    return "".join(f"{f.format(v):>9}" for v in vals) + f"{f.format(statistics.mean(vals)):>9}"


print(f"\nLAYER 2 - RETRIEVAL QUALITY   ({R} run(s) x {len(questions)} questions; scores the context sent to the answerer)\n")
print(f"{'metric':58}" + "".join(f"{'run' + str(i + 1):>9}" for i in range(R)) + f"{'mean':>9}")
print(f"{'R1 need coverage % (fact OR raw message in context)':58}" + fmt([cov(byrun[p]) for p in prefixes]))
print(f"{'R1b   ... from stored facts only %':58}" + fmt([cov(byrun[p], 'fact') for p in prefixes]))
print(f"{'R2 questions with ALL needs covered %':58}" + fmt([100 * sum(all(n['ok'] for n in r['need']) for r in byrun[p] if r['need']) / max(1, sum(1 for r in byrun[p] if r['need'])) for p in prefixes]))
print(f"{'R3 stale exposure: questions where an old value shows as current':58}" + fmt([sum(bool(r['stale']) for r in byrun[p]) for p in prefixes], "{:5.0f}"))
print(f"{'R4 forbidden exposure (forgotten / never-said text in context)':58}" + fmt([sum(bool(r['forb']) for r in byrun[p]) for p in prefixes], "{:5.0f}"))
print(f"{'R5 context precision % (needed lines / lines sent)':58}" + fmt([100 * sum(r['needed_lines'] for r in byrun[p] if r['need']) / max(1, sum(r['lines'] for r in byrun[p] if r['need'])) for p in prefixes]))
print(f"{'R5b   mean lines sent per question':58}" + fmt([statistics.mean(r['lines'] for r in byrun[p]) for p in prefixes]))
print(f"{'R6 first needed item at position (mean, lower=better)':58}" + fmt([statistics.mean([r['rank'] for r in byrun[p] if r['rank']] or [0]) for p in prefixes]))
print(f"{'R7 tokens: planner + context (mean est.; cap 4000 incl. answer)':58}" + fmt([statistics.mean(r['tokens'] for r in byrun[p]) for p in prefixes], "{:5.0f}"))
print(f"{'R7b   max tokens in any question':58}" + fmt([max(r['tokens'] for r in byrun[p]) for p in prefixes], "{:5.0f}"))
print(f"{'R8 planner failures (no usable plan)':58}" + fmt([sum(r['planner_failed'] for r in byrun[p]) for p in prefixes], "{:5.0f}"))
print(f"{'R9 retrieval + planner time per question, seconds':58}" + fmt([statistics.mean(r['sec'] for r in byrun[p]) for p in prefixes], "{:5.1f}"))

# repeatability of coverage
same = 0
for q in questions:
    sig = {(tuple(n["ok"] for n in r["need"]), bool(r["stale"]), bool(r["forb"])) for r in results if r["q"]["id"] == q["id"]}
    same += len(sig) == 1
print(f"\nR10 repeatability: {same}/{len(questions)} questions had the same coverage/stale/forbidden result in every run")

print("\nPER-QUESTION (need covered / needs; S=stale shown as current; F=forbidden text)   per run")
print(f"{'id':7}{'after':6}{'category':20}" + "".join(f"{'run' + str(i + 1):>12}" for i in range(R)) + "   lines")
for q in questions:
    cells, ls = [], []
    for p in prefixes:
        r = next(x for x in byrun[p] if x["q"]["id"] == q["id"])
        n = len(r["need"])
        c_ = f"{sum(x['ok'] for x in r['need'])}/{n}" if n else "-"
        c_ += (" S" if r["stale"] else "") + (" F" if r["forb"] else "")
        cells.append(c_)
        ls.append(str(r["lines"]))
    print(f"{q['id']:7}{q['after']:6}{q['category']:20}" + "".join(f"{c:>12}" for c in cells) + "   " + "/".join(ls))

print("\nFAILURE DETAIL (every run where a need is missing, a stale value shows, or forbidden text appears)")
for r in results:
    if r["missing"] or r["stale"] or r["forb"]:
        ent = (r["plan"] or {}).get("entities")
        print(f"  {r['pre']} {r['q']['id']} [{r['q']['category']}] missing={r['missing']} stale={r['stale']} forbidden={r['forb']} lines={r['lines']} planner_entities={ent}")
