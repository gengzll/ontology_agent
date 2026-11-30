"""Per-case side-by-side comparisons for the three lighthouse experiments.

For every case (client / event / question) this produces what the *without
ontology* approach (today's process) and the *with ontology* graph agent
returned, the hidden ground truth, a hit/miss verdict per item, and the
evidence subgraph.  Used by the three lighthouse tabs of the web UI.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date
from difflib import SequenceMatcher
from functools import lru_cache

from ..agent import offline
from ..engines import analytics as A
from ..kg.build import load_graph, read_csv
from ..ontology import PRODUCT_BY_CODE
from . import run as R

SOURCE_RELATIONS = {
    "payments": "PAYS x HOLDS (payment flows joined to holdings via entity resolution)",
    "payments+ownership": "SUBSIDIARY_OF x PAYS x HOLDS (parent funds a subsidiary banked elsewhere)",
    "holdings+ownership": "BELONGS_TO_GROUP x HOLDS x INCORPORATED_IN (accounts per country)",
    "holdings": "HOLDS (term loan held, no hedge)",
    "wallet": "HAS_WALLET (share of wallet by family)",
    "call reports": "CallReport -EXPRESSES-> Intent (extracted from text)",
    "pipeline": "HAS_OPPORTUNITY (CRM pipeline)",
    "peers": "IN_INDUSTRY / HOLDS across clients",
}

WHERE_FACTS_LIVE = {
    "T1_entities_with_product": "Product-holdings table, keyed by legal entity. Documents rarely list which entity "
                                "holds which product.",
    "T2_connection": "Payments (free-text beneficiary names), JV register, CRM contact history (prior employers, "
                     "board seats). Almost never written in one document.",
    "T3_contacts_not_met": "CRM interaction log. The answer is an *absence* of touchpoints, which text retrieval "
                           "cannot find.",
    "T4_strongest_banker_cfo": "CRM interaction log (count of touchpoints per banker). Call reports only cover "
                               "a sample of meetings.",
    "T5_deals_for_jv_and_suppliers": "JV register + payments (who is a supplier) + deal history. Needs a 3-hop "
                                     "join: client -> partner -> deals.",
}


def _subgraph(ids):
    from ..web.server import focus_subgraph
    return focus_subgraph(ids)


def _verdict(code, truth, declined=()):
    if code in declined:
        return "declined"
    return "hit" if code in truth else "miss"


# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def lh1(k: int = 3) -> dict:
    g, _ = load_graph()
    rows = list(csv.DictReader(open(R.GT / "nba_realised_next12m.csv")))
    cohort = sorted({r["group_id"] for r in rows} | {f"G{i:03d}" for i in range(1, 26)})
    truth, declined, drivers = defaultdict(set), defaultdict(set), defaultdict(dict)
    for r in rows:
        if r["realised"] == "1":
            truth[r["group_id"]].add(r["product_code"])
        if r["driver"] == "DECLINED":
            declined[r["group_id"]].add(r["product_code"])
        drivers[r["group_id"]][r["product_code"]] = {"driver": r["driver"], "realised": r["realised"] == "1"}
    pipeline = defaultdict(set)
    for o in read_csv("crm_pipeline.csv"):
        pipeline[o["group_id"]].add(o["product_code"])
    abl = {"payments only": {"payments", "payments+ownership"}, "call reports only": {"call reports"},
           "holdings + wallet + pipeline only": {"holdings", "holdings+ownership", "wallet", "pipeline", "peers"}}
    cases = []
    for gid in cohort:
        t = truth[gid]
        graph = A.next_best_actions(g, gid, k)
        base = A.baseline_nba_explained(g, gid, k)
        for x in graph:
            x["verdict"] = _verdict(x["product_code"], t, declined[gid])
            x["relations_used"] = [SOURCE_RELATIONS.get(s, s) for s in x["sources"]]
        for x in base:
            x["verdict"] = _verdict(x["product_code"], t, declined[gid])
        gcodes, bcodes = {x["product_code"] for x in graph}, {x["product_code"] for x in base}
        # free-text payment names the ontology had to resolve to join payments with holdings
        er = []
        for e in A.entities(g, gid):
            for p in g.outs(e, "PAYS"):
                for raw in p.props.get("raw_names", []):
                    if raw != g.name(p.dst) and not p.dst.startswith("UNRES:"):
                        er.append({"raw": raw, "resolved_to": g.name(p.dst), "id": p.dst})
        cases.append({
            "group_id": gid, "client": g.name(gid), "industry": g.node(gid)["props"]["industry"],
            "truth": [{"product_code": c, "product": A.pname(c), **drivers[gid].get(c, {})} for c in sorted(t)],
            "declined": sorted(declined[gid]), "pipeline": sorted(pipeline[gid]),
            "held": sorted(A.held_codes(g, gid)),
            "without": {"recs": base, "hits": len(bcodes & t), "missed": [A.pname(c) for c in sorted(t - bcodes)]},
            "with": {"recs": graph, "hits": len(gcodes & t), "missed": [A.pname(c) for c in sorted(t - gcodes)],
                     "suppressed": [{"product": A.pname(s["product"]), "why": s["evidence"][0]}
                                    for s in A.suppressed_products(g, gid)]},
            "ablation": {name: [{"product_code": r["product_code"], "verdict": _verdict(r["product_code"], t)}
                                for r in A.next_best_actions(g, gid, k, srcs)] for name, srcs in abl.items()},
            "entity_resolution_examples": sorted(
                er, key=lambda x: SequenceMatcher(None, x["raw"].upper(), x["resolved_to"].upper()).ratio())[:5],
            "subgraph": _subgraph([gid] + [n for x in graph for n in x.get("node_ids", [])] + A.entities(g, gid)),
        })
    m = R.exp1_nba(k)
    return {"summary": {"without": m["baseline_today"], "with": m["graph_nba"], "ablations": m["ablations"],
                        "cohort_size": m["cohort_size"], "k": k}, "cases": cases}


# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def lh2() -> dict:
    g, _ = load_graph()
    truth, events = defaultdict(set), []
    for r in csv.DictReader(open(R.GT / "event_outcomes.csv")):
        if r["event_id"] not in events:
            events.append(r["event_id"])
        if r["product_code"]:
            truth[r["event_id"]].add(r["product_code"])
    cases = []
    for eid in sorted(events):
        res = A.event_opportunities(g, eid)
        ev = res["event"]
        t = truth[eid]
        at = date.fromisoformat(ev["date"])
        gid = ev["group_id"]
        deals = []
        for d in g.ins(eid, "ORIGINATED_FROM"):
            p = g.node(d.src)["props"]
            deals.append({"deal_id": d.src, "date": p["date"], "product_code": p["product_code"],
                          "product": A.pname(p["product_code"]),
                          "entity": g.name(g.outs(d.src, "EXECUTED_FOR")[0].dst)})
        base = [{"product_code": c, "product": A.pname(c), "family": PRODUCT_BY_CODE[c]["family"],
                 "reason": f"Generic rule for {ev['event_type']} news", "verdict": _verdict(c, t)}
                for c in A.baseline_event_opportunities(g, eid)]
        rec = [{**x, "verdict": _verdict(x["product_code"], t) if x["product_code"] else "action"}
               for x in res["recommended"]]
        rej = [{**x, "verdict": "wrongly filtered" if x["product_code"] in t else "correctly filtered"}
               for x in res["rejected_by_context"]]
        held_then = A.holdings(g, gid, at)
        context = {"as_of": ev["date"], "risk_rating": g.node(gid)["props"]["risk_rating"],
                   "functional_ccy": g.node(gid)["props"]["functional_ccy"],
                   "leverage": round(A.leverage(g, gid, at), 2),
                   "products_held_then": sorted({h["product"] for h in held_then}),
                   "cash_mgmt_countries_then": sorted({h["country"] for h in held_then
                                                       if h["product_code"] == "CASH_MGMT"})}
        gcodes = {x["product_code"] for x in rec if x["product_code"]}
        bcodes = {x["product_code"] for x in base}
        unpredicted = sorted(t - gcodes - {x["product_code"] for x in rej})
        cases.append({
            "event_id": eid, "event": ev, "client": g.name(gid), "actual": sorted(t), "actual_deals": deals,
            "context": context, "unpredictable": [A.pname(c) for c in unpredicted],
            "without": {"recs": base, "tp": len(bcodes & t), "fp": len(bcodes - t), "fn": len(t - bcodes)},
            "with": {"recs": rec, "rejected": rej, "relationship_context": res["relationship_context"],
                     "tp": len(gcodes & t), "fp": len(gcodes - t), "fn": len(t - gcodes)},
            "subgraph": _subgraph([eid, gid] + [d["deal_id"] for d in deals]
                                  + [e.dst for e in g.outs(eid, "INVOLVES")]),
        })
    m = R.exp2_events()
    return {"summary": {"without": m["baseline_news_alert"], "with": m["graph"], "by_event_type": m["by_event_type"],
                        "events": m["events_evaluated"]}, "cases": cases}


def acceptance() -> dict:
    return R.feedback_acceptance()


# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def lh3() -> dict:
    g, _ = load_graph()
    cases = []
    for q in R._gold_relationship():
        tpl = q["template"]
        is_conn = tpl == "T2_connection"
        gold = [tuple(x) for x in q["gold"]] if is_conn else list(q["gold"])
        res = offline.answer(q["question"])
        gi = res["answer_items"]
        if is_conn:
            gi = [tuple(x) for x in gi if x[0] in {"SUPPLIER", "SHARED_DIRECTOR", "FORMER_EMPLOYEE", "JV"}]
        bi, hits = R.baseline_rag(q, g)
        gs = set(gold)

        def score(items):
            s = set(items)
            p = R.prf(len(s & gs), len(s - gs), len(gs - s))
            return {**p, "exact": s == gs}

        def fmt(x):
            return f"{x[0]}: {x[1]}" if isinstance(x, tuple) else x

        cases.append({
            "id": f"{q['group_id']}-{tpl[:2]}", "group_id": q["group_id"], "client": g.name(q["group_id"]),
            "template": tpl, "question": q["question"], "gold": [fmt(x) for x in gold],
            "where_facts_live": WHERE_FACTS_LIVE[tpl],
            "without": {"items": [{"value": fmt(x), "ok": x in gs} for x in bi],
                        "missed": [fmt(x) for x in gold if x not in set(bi)], "score": score(bi),
                        "retrieved": [{"doc_id": h["doc_id"], "doc_type": h["doc_type"], "title": h["title"],
                                       "score": h["score"], "snippet": h["text"][:220]} for h in hits]},
            "with": {"items": [{"value": fmt(x), "ok": x in gs} for x in gi],
                     "missed": [fmt(x) for x in gold if x not in set(gi)], "score": score(gi),
                     "route": res["route"], "technology": res["technology"], "answer": res["answer"],
                     "steps": [{"tool": s["tool"], "args": s["args"]} for s in res["steps"]]},
            "subgraph": _subgraph(res.get("highlight", [])),
        })
    m = R.exp3_relationship()
    return {"summary": {"without": m["baseline_doc_rag"], "with": m["graph_agent"], "questions": m["questions"],
                        "client_groups": m["client_groups"]}, "cases": cases}


def get(n: int) -> dict:
    data = {1: lh1, 2: lh2, 3: lh3}[n]()
    return {**data, "acceptance": acceptance()} if n == 2 else data


if __name__ == "__main__":
    for i in (1, 2, 3):
        d = get(i)
        print(i, len(d["cases"]), len(json.dumps(d, default=str)) // 1024, "KB")
