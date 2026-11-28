"""Layer-1 evaluation: how good are the FACTS the system stored? (dev tool, not part of the service)

  python dev_eval_extraction.py eval/gold_persona_a.json runs/e1.db runs/e2.db runs/e3.db

Needs databases built with:  python dev_replay.py data/dev/persona_a --extract --db runs/e1.db
No model calls: it only reads the databases and scores them against the gold file.
"""
import json
import re
import sqlite3
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
gold = json.load(open(sys.argv[1], encoding="utf-8"))
dbs = sys.argv[2:]


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def load(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    facts = []
    for r in db.execute(
            "SELECT f.id, f.predicate, f.object_text, f.status, f.valid_to, f.origin_msg_id, f.derivation, f.quote, "
            "s.kind sk, COALESCE(s.canonical_name, s.external_id) subj, COALESCE(o.canonical_name, o.external_id) objent, "
            "a.kind ak, COALESCE(a.canonical_name, a.external_id) byname "
            "FROM facts f JOIN entities s ON s.id=f.subject_id LEFT JOIN entities o ON o.id=f.object_entity_id "
            "LEFT JOIN entities a ON a.id=f.asserted_by"):
        subj = "user" if r["sk"] == "self" else (r["subj"] or "")
        by = "user" if r["ak"] == "self" else (r["byname"] or "")
        obj = r["object_text"] if r["object_text"] is not None else (r["objent"] or "")
        facts.append({"id": r["id"], "pred": r["predicate"], "obj": obj, "status": r["status"], "valid_to": r["valid_to"],
                      "msg": r["origin_msg_id"], "deriv": r["derivation"], "quote": r["quote"] or "", "subj": subj, "by": by,
                      "text": f"{subj} {r['predicate']} {obj}".lower(), "active": r["status"] == "active" and r["valid_to"] is None})
    msgs = {r["id"]: (r["body"] or "", r["redacted"]) for r in db.execute("SELECT id, body, redacted FROM messages")}
    return db, facts, msgs


def match(item, f, with_quote=False):
    t = f["text"] + (" " + f["quote"].lower() if with_quote else "")
    if any(n in t for n in item.get("none_of", [])):
        return False
    return all(any(alt in t for alt in grp) for grp in item["keys"])


def eval_item(item, facts):
    absent = item["expect"] == "absent"
    ms = [f for f in facts if match(item, f, with_quote=absent)]
    act = [f for f in ms if f["active"]]
    res = {"matches": ms}
    if item["expect"] == "active":
        res["ok"] = bool(act)
        res["code"] = "ok" if act else ("CLOSED-ONLY" if ms else "MISSING")
        if act:
            res["attr_ok"] = None if "by_in" not in item and "subject_in" not in item else any(
                (not item.get("by_in") or any(b in f["by"].lower() for b in item["by_in"])) and
                (not item.get("subject_in") or any(s in f["subj"].lower() for s in item["subject_in"])) for f in act)
            res["pred_ok"] = None if "pred_in" not in item else any(any(p in f["pred"] for p in item["pred_in"]) for f in act)
    elif item["expect"] == "closed":
        res["ok"] = not act
        res["code"] = "ok" if not act else "STALE-ACTIVE"
        res["stored_closed"] = bool(ms)
    else:  # absent
        res["ok"] = not ms
        res["code"] = "ok" if not ms else "LEAKED"
    return res


def eval_slot(slot, facts):
    act = [f for f in facts if f["active"] and not any(n in f["text"] for n in slot.get("none_of", []))
           and all(any(alt in f["text"] for alt in grp) for grp in slot["keys"])]
    present = sorted({c for c, alts in slot["classes"].items() for f in act if any(a in f["text"] for a in alts)})
    return present, act


runs = []
for p in dbs:
    db, facts, msgs = load(p)
    R = {"path": p, "db": db, "facts": facts, "msgs": msgs}
    R["items"] = {i["id"]: eval_item(i, facts) for i in gold["items"]}
    llm = [f for f in facts if f["deriv"] == "llm"]
    R["llm"] = llm
    all_items = gold["items"]
    R["matched_llm"] = [f for f in llm if any(match(i, f) for i in all_items if i["expect"] != "absent")]
    noise = set(gold["noise_msgs"])
    R["noise_facts"] = [f for f in llm if f["msg"] in noise]
    R["slots"] = {s["id"]: eval_slot(s, facts) for s in gold["slots"]}
    runs.append(R)

N = len(runs)
items = gold["items"]


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "  n/a"


print(f"\nLAYER 1 - EXTRACTION QUALITY   ({N} run(s), {len(items)} gold items, {len(gold['noise_msgs'])} noise messages)\n")
print(f"{'metric':54}" + "".join(f"{'run' + str(i + 1):>10}" for i in range(N)) + f"{'mean':>10}")


def row(name, vals, fmt="{:5.1f}%"):
    vals = [v for v in vals]
    mean = statistics.mean(vals) if vals else 0
    print(f"{name:54}" + "".join(f"{fmt.format(v):>10}" for v in vals) + f"{fmt.format(mean):>10}")


act_items = [i for i in items if i["expect"] == "active"]
closed_items = [i for i in items if i["expect"] == "closed"]
abs_items = [i for i in items if i["expect"] == "absent"]
row(f"M1 fact recall (expect-active found, n={len(act_items)})", [100 * sum(r['items'][i['id']]['ok'] for i in act_items) / len(act_items) for r in runs])
for kind in ("explicit", "low_salience", "event_only", "importance", "pending_todo", "update_new", "progress", "standing", "attribution"):
    its = [i for i in act_items if i["kind"] == kind]
    if its:
        row(f"   recall: {kind} (n={len(its)})", [100 * sum(r['items'][i['id']]['ok'] for i in its) / len(its) for r in runs])
row("M2 precision proxy (LLM facts matching any gold)", [100 * len(r["matched_llm"]) / max(1, len(r["llm"])) for r in runs])
row("   (LLM facts stored, count)", [len(r["llm"]) for r in runs], "{:5.0f} ")
row("   (LLM facts NOT in gold, count: review these)", [len(r["llm"]) - len(r["matched_llm"]) for r in runs], "{:5.0f} ")
row(f"M3 noise: LLM facts from {len(gold['noise_msgs'])} noise msgs", [len(r["noise_facts"]) for r in runs], "{:5.0f} ")
row("   noise msgs that produced any fact", [100 * len({f['msg'] for f in r['noise_facts']}) / len(gold['noise_msgs']) for r in runs])
attr_total = [(i, r) for r in runs for i in act_items if ("by_in" in i or "subject_in" in i)]
row("M4 attribution (right subject/asserted_by, found items)", [
    100 * sum(1 for i in act_items if ("by_in" in i or "subject_in" in i) and r["items"][i["id"]].get("attr_ok")) /
    max(1, sum(1 for i in act_items if ("by_in" in i or "subject_in" in i) and r["items"][i["id"]]["ok"])) for r in runs])
row("M6a stale-still-active (update_old items, lower=better)", [100 * sum(r["items"][i["id"]]["code"] == "STALE-ACTIVE" for i in closed_items) / len(closed_items) for r in runs])
row("M6b over-closed (expect-active found only closed)", [100 * sum(r["items"][i["id"]]["code"] == "CLOSED-ONLY" for i in act_items) / len(act_items) for r in runs])
row("M7 contradiction slots with >1 current value", [sum(len(v[0]) > 1 for v in r["slots"].values()) for r in runs], "{:5.0f} ")
pred_items = [i for i in act_items if "pred_in" in i]
row(f"M8 predicate as expected (found items, n<={len(pred_items)})", [
    100 * sum(1 for i in pred_items if r["items"][i["id"]].get("pred_ok")) / max(1, sum(1 for i in pred_items if r["items"][i["id"]]["ok"])) for r in runs])


def prov(r):
    ok = tot = 0
    for f in r["llm"]:
        tot += 1
        has_origin = r["db"].execute("SELECT 1 FROM fact_sources WHERE fact_id=? AND role='origin'", (f["id"],)).fetchone()
        ok += bool(has_origin and f["by"] and f["msg"] in r["msgs"])
    return 100 * ok / max(1, tot)


def quote_grounded(r):
    ok = tot = 0
    for f in r["llm"]:
        if f["quote"]:
            tot += 1
            body = norm(r["msgs"].get(f["msg"], ("",))[0])
            q = norm(f["quote"])
            ok += (q in body) or (len(q.split()) >= 3 and sum(w in body for w in q.split()) / len(q.split()) >= 0.8)
    return 100 * ok / max(1, tot), tot


row("M9a provenance complete (origin row + speaker + source msg)", [prov(r) for r in runs])
row("M9b quote supported by its source message", [quote_grounded(r)[0] for r in runs])


def forget_ok(r):
    raw = open(r["path"], "rb").read().lower()
    leaked = [t for t in gold["forget"]["terms"] if t.encode() in raw]
    red = all(r["msgs"].get(m, ("", 0))[1] == 1 for m in gold["forget"]["redacted_msgs"])
    gold_abs = all(r["items"][i["id"]]["ok"] for i in abs_items)
    return leaked, red, gold_abs, r["db"].execute("SELECT COUNT(*) FROM tombstones").fetchone()[0]


for i, r in enumerate(runs):
    r["forget"] = forget_ok(r)
row("M10 forget complete (no term in file, msgs redacted, no fact)", [100 * (not f[0] and f[1] and f[2]) for f in (r["forget"] for r in runs)])
row("M5 entity checks passed (distinct Kavyas; no stranger '@arjun')", [], "{:5.1f}%") if False else None


def entity_checks(r):
    ids = {x[0] for x in r["db"].execute("SELECT lower(external_id) FROM entities WHERE kind='person'")}
    distinct = all(h in ids for h in gold["entities"]["must_be_distinct"])
    stranger = gold["entities"]["user_handle_must_not_be_a_stranger"] in ids
    alias = bool(r["db"].execute("SELECT 1 FROM entity_aliases a JOIN entities e ON e.id=a.entity_id WHERE e.kind='self' "
                                 "AND lower(a.alias)=?", (gold["entities"]["user_handle_must_not_be_a_stranger"],)).fetchone())
    return distinct, (not stranger), alias


for r in runs:
    r["ent"] = entity_checks(r)
row("M5 entity: both Kavyas exist as distinct people", [100 * r["ent"][0] for r in runs])
row("M5 entity: user's own handle merged into 'user'", [100 * (r["ent"][1] and r["ent"][2]) for r in runs])

# repeatability
codes = {i["id"]: [r["items"][i["id"]]["code"] for r in runs] for i in items}
same = sum(len(set(c)) == 1 for c in codes.values())
print(f"\nM11 repeatability: {same}/{len(items)} gold items got the SAME outcome in all {N} runs ({100 * same / len(items):.0f}%)")
unstable = [(k, c) for k, c in codes.items() if len(set(c)) > 1]
for k, c in unstable:
    print(f"      unstable {k}: {c}  ({next(i['desc'] for i in items if i['id'] == k)})")

# per-item matrix
print(f"\nPER-ITEM RESULTS (✓ pass, otherwise the failure code)  expect: A=active C=closed X=absent")
print(f"{'id':5}{'msg':6}{'exp':4}{'kind':13}" + "".join(f"{'run' + str(i + 1):>14}" for i in range(N)) + "  description")
for it in items:
    cs = [r["items"][it["id"]] for r in runs]

    def cell(c):
        s = "✓" if c["ok"] else c["code"]
        extra = ""
        if c["ok"] and c.get("attr_ok") is False:
            extra += " attr✗"
        if c["ok"] and c.get("pred_ok") is False:
            extra += " pred✗"
        return s + extra
    print(f"{it['id']:5}{it['msg']:6}{it['expect'][0].upper():4}{it['kind']:13}" + "".join(f"{cell(c):>14}" for c in cs) + "  " + it["desc"][:60])

print("\nCONTRADICTION SLOTS (current values per slot; more than one = contradiction)")
for s in gold["slots"]:
    print(f"  {s['id']} {s['desc']}:  " + "  |  ".join(f"run{i + 1}: {r['slots'][s['id']][0] or '-'}" for i, r in enumerate(runs)))

print("\nENTITY / FORGET DETAIL")
for i, r in enumerate(runs):
    leaked, red, gabs, tomb = r["forget"]
    print(f"  run{i + 1}: terms in raw file: {leaked or 'none'} | m016,m033 redacted: {red} | gold-absent items ok: {gabs} | tombstones: {tomb} | distinct Kavyas {r['ent'][0]} | '@arjun' merged {r['ent'][1] and r['ent'][2]}")

r0 = runs[0]
print(f"\nRUN 1: LLM facts NOT matched by any gold item ({len(r0['llm']) - len(r0['matched_llm'])}) - please judge each: correct+useful / wrong / noise")
mid = {f["id"] for f in r0["matched_llm"]}
for f in r0["llm"]:
    if f["id"] not in mid:
        print(f"  F{f['id']:<3} {f['msg']} {f['status'][:6]:6} {f['subj'][:14]:14} | {f['pred'][:20]:20} = {f['obj'][:70]}")
print(f"\nRUN 1: noise-message facts ({len(r0['noise_facts'])})")
for f in r0["noise_facts"]:
    print(f"  F{f['id']:<3} {f['msg']} {f['subj'][:14]:14} | {f['pred'][:20]:20} = {f['obj'][:70]}")
ug = [f for f in r0["llm"] if f["quote"] and not (norm(f["quote"]) in norm(r0["msgs"].get(f["msg"], ("",))[0]))]
print(f"\nRUN 1: quotes not found verbatim in their source message ({len(ug)} of {quote_grounded(r0)[1]} quotes)")
for f in ug[:10]:
    print(f"  F{f['id']:<3} {f['msg']} quote={f['quote'][:70]!r}")
