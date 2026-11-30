"""Recorded agent loops for every lighthouse case, with and without the ontology.

Each case is answered by two agents that differ only in what they can reach:

  without  "Client Advisor" (today): document RAG only - search_documents / get_document.
  with     ontology agent: the knowledge-graph tools (LH2 restricted to tools that are
           safe to evaluate *as of the event date*).

The loop is the same one llm.py runs (system prompt -> user turn -> tool calls ->
tool results -> final answer). It can be driven two ways, producing identical
transcript files under data/transcripts/:

  * a model acting step by step through this CLI (used to build the shipped
    transcripts: a Claude session plays the agent's LLM turn by turn), or
  * the Anthropic API:  python -m ontology_agent.agent.transcripts run-api

CLI
  list   [--lh N] [--arm with|without] [--pending]
  start  <CASE> <arm>                      print system prompt, tools and user turn
  call   <CASE> <arm> <tool> '<json>' [--say TEXT]
  final  <CASE> <arm>          (answer markdown on stdin)
  score                         score all transcripts -> data/transcripts/summary.json
  run-api [--lh N] [--arm A] [--limit K]
CASE is e.g. LH1:G013, LH2:EV007, LH3:G003-T2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from functools import lru_cache

from .. import AS_OF, DATA_DIR
from ..ontology import PRODUCTS
from . import tools as T

TDIR = DATA_DIR / "transcripts"
MAX_CALLS = 10
STORE_CHARS = 15000
PRINT_CHARS = 6000

TEMPLATE_FORMAT = {
    "T1": "Finish with one line: ITEMS: <legal entity name> | <legal entity name> | ...  (ITEMS: NONE if none)",
    "T2": "Finish with one line: ITEMS: <TYPE>: <via> | ...  listing only DIRECT connections, where TYPE is one of "
          "SUPPLIER (via = the client's paying legal entity), SHARED_DIRECTOR (via = person), FORMER_EMPLOYEE "
          "(via = person) or JV (via = joint-venture name). ITEMS: NONE if you cannot establish any.",
    "T3": "Finish with one line: ITEMS: <contact name> | <contact name> | ...  (ITEMS: NONE if none)",
    "T4": "Finish with one line: ITEMS: <banker name>  (ITEMS: NONE if unknown)",
    "T5": "Finish with one line: ITEMS: <deal id> | <deal id> | ...  (ITEMS: NONE if none)",
}

LH2_WITH_TOOLS = ["event_opportunities", "list_events", "search_documents", "get_document", "resolve_entity",
                  "ontology_schema"]
WITHOUT_TOOLS = ["search_documents", "get_document"]


def catalogue() -> str:
    return "\n".join(f"- {p['code']}: {p['name']} ({p['family']})" for p in PRODUCTS)


# ---------------------------------------------------------------------------
# Case specifications
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def cases() -> dict[str, dict]:
    from ..experiments.cases import get
    out = {}
    for c in get(1)["cases"]:
        out[f"LH1:{c['group_id']}"] = {
            "lh": 1, "id": c["group_id"], "as_of": AS_OF, "client": c["client"],
            "question": f"What are the next best cross-sell opportunities for {c['client']}? Recommend up to 3 "
                        f"products we should pitch now, most promising first, with the evidence for each.",
            "format": "Finish with one line: RECOMMENDED: CODE, CODE, CODE  (product codes from the catalogue)."}
    for c in get(2)["cases"]:
        e = c["event"]
        out[f"LH2:{c['event_id']}"] = {
            "lh": 2, "id": c["event_id"], "as_of": e["date"], "client": c["client"],
            "question": f"Today is {e['date']}. News about our client {c['client']}: \"{e['headline']}\" "
                        f"[{c['event_id']}]. Which GB / TB / Markets products should we pitch as a result? Only "
                        f"recommend products this client plausibly needs given its situation, and explain why.",
            "format": "Finish with one line: RECOMMENDED: CODE, CODE, ...  (product codes from the catalogue, or "
                      "RECOMMENDED: NONE)."}
    for c in get(3)["cases"]:
        out[f"LH3:{c['id']}"] = {
            "lh": 3, "id": c["id"], "as_of": AS_OF, "client": c["client"], "template": c["template"],
            "question": c["question"], "format": TEMPLATE_FORMAT[c["template"][:2]]}
    return out


def allowed_tools(spec: dict, arm: str) -> list[str]:
    if arm == "without":
        return WITHOUT_TOOLS
    if spec["lh"] == 2:
        return LH2_WITH_TOOLS
    return list(T.TOOLS)


def system_prompt(spec: dict, arm: str) -> str:
    if arm == "with":
        from .llm import system_prompt as sp
        s = sp().replace(f"today's date is {AS_OF}", f"today's date is {spec['as_of']}")
    else:
        s = f"""You are Client Advisor, the bank's current GenAI assistant for frontline bankers in Corporate &
Investment Banking. You can search and read unstructured documents only: call reports, annual credit papers,
deal tombstones and news headlines. You have NO access to structured systems (payments, product holdings,
CRM interaction logs, legal-entity ownership, wallet estimates, pipeline) and no client knowledge graph.
All data is synthetic demo data; today's date is {spec['as_of']}.

Rules:
- Ground every statement in retrieved documents and cite document ids in square brackets, e.g. [CR0012].
- If the documents do not contain the answer, say so plainly instead of guessing.
- Be concise: a short answer first, then evidence bullets. Use Markdown."""
    return (s + f"\n- Never use information dated after {spec['as_of']}.\n\nProduct catalogue (codes):\n"
            + catalogue())


def user_turn(spec: dict, arm: str) -> str:
    msg = spec["question"] + "\n\n" + spec["format"]
    if arm == "with":
        from .router import route
        r = route(spec["question"])
        msg += (f"\n\n[Router hint] route={r.route} technology=\"{r.technology}\"; linked entities="
                + json.dumps([{k: v for k, v in e.items() if k != 'pos'} for e in r.entities]))
    return msg


# ---------------------------------------------------------------------------
# Tool execution with arm / date guards
# ---------------------------------------------------------------------------
def run_tool(spec: dict, arm: str, name: str, args: dict) -> dict:
    if name not in allowed_tools(spec, arm):
        raise PermissionError(f"Tool '{name}' is not available to this agent. Available: "
                              f"{', '.join(allowed_tools(spec, arm))}")
    as_of = spec["as_of"]
    if name == "search_documents":
        k = int(args.get("k", 5) or 5)
        res = T.call_tool(name, {**args, "k": 60})
        res["hits"] = [h for h in res["hits"] if h["date"] <= as_of][:k]
        if as_of != AS_OF:
            res["note"] = f"only documents dated on or before {as_of} are visible"
        return res
    if name == "get_document":
        res = T.call_tool(name, args)
        if res["date"] > as_of:
            raise ValueError(f"Document {args.get('doc_id')} is dated after {as_of} and is not visible.")
        if arm == "without":  # intents are extracted by the ontology pipeline - not available today
            res.pop("extracted_intents", None)
            res.pop("extractive_summary", None)
        return res
    if name == "list_events":
        res = T.call_tool(name, args)
        res["events"] = [e for e in res["events"] if e["date"] <= as_of]
        return res
    return T.call_tool(name, args)


# ---------------------------------------------------------------------------
# Transcript storage
# ---------------------------------------------------------------------------
def path(case: str, arm: str):
    lh, cid = case.split(":")
    return TDIR / lh / f"{cid}.{arm}.json"


def load(case: str, arm: str) -> dict:
    return json.loads(path(case, arm).read_text())


def save(tr: dict):
    p = path(tr["case"], tr["arm"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(tr, indent=1, default=str))


def start(case: str, arm: str, driver: str) -> dict:
    spec = cases()[case]
    tr = {"case": case, "lh": spec["lh"], "arm": arm, "driver": driver, "as_of": spec["as_of"],
          "system": system_prompt(spec, arm), "tools": allowed_tools(spec, arm),
          "messages": [{"role": "user", "content": user_turn(spec, arm)}], "status": "running",
          "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    save(tr)
    return tr


def record_call(case: str, arm: str, name: str, args: dict, say: str = "") -> tuple[str, bool]:
    tr = load(case, arm)
    if tr["status"] != "running":
        raise RuntimeError("transcript already finished; run start again to redo it")
    n_calls = sum(1 for m in tr["messages"] if m["role"] == "assistant" and m.get("tool_use"))
    if n_calls >= MAX_CALLS:
        raise RuntimeError(f"tool-call budget of {MAX_CALLS} used up; write the final answer now")
    spec = cases()[case]
    t0 = time.perf_counter()
    try:
        out, err = json.dumps(run_tool(spec, arm, name, args), default=str), False
    except Exception as e:  # returned to the model as an error tool_result, like llm.py
        out, err = f"Error: {e}", True
    ms = round((time.perf_counter() - t0) * 1000, 1)
    stored = out if len(out) <= STORE_CHARS else out[:STORE_CHARS] + '..."[truncated]'
    tr["messages"].append({"role": "assistant", "text": say, "tool_use": {"name": name, "input": args}})
    tr["messages"].append({"role": "tool", "name": name, "content": stored, "is_error": err, "ms": ms})
    save(tr)
    return stored, err


def finish(case: str, arm: str, answer: str):
    tr = load(case, arm)
    prev = [m for m in tr["messages"] if m.get("final")]
    if prev:  # a re-submitted final answer replaces the earlier one; keep a count for transparency
        tr["messages"] = [m for m in tr["messages"] if not m.get("final")]
        tr["final_revisions"] = tr.get("final_revisions", 0) + len(prev)
    tr["messages"].append({"role": "assistant", "text": answer.strip(), "final": True})
    tr["status"] = "done"
    tr["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tr.update(score_one(tr))
    save(tr)
    return tr


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_final(text: str, lh: int) -> list[str] | None:
    key = "RECOMMENDED" if lh in (1, 2) else "ITEMS"
    m = None
    for m in re.finditer(rf"^\W*{key}\W*:\s*(.*)$", text, re.M | re.I):
        pass
    if not m:
        return None
    body = m.group(1).strip().strip("*` ")
    if re.fullmatch(r"none\.?", body, re.I) or not body:
        return []
    sep = "|" if lh == 3 else ","
    items = [x.strip().strip("*`[]. ") for x in body.split(sep)]
    if lh in (1, 2):
        items = [x.upper().replace(" ", "_") for x in items]
    return [x for x in items if x]


def score_one(tr: dict) -> dict:
    from ..experiments.cases import get
    from ..experiments.run import prf
    lh, cid = tr["lh"], tr["case"].split(":")[1]
    final = next((m["text"] for m in reversed(tr["messages"]) if m.get("final")), "")
    items = parse_final(final, lh)
    if items is None:
        return {"parsed": None, "score": {"error": "no machine-readable final line"}}
    if lh == 1:
        c = next(x for x in get(1)["cases"] if x["group_id"] == cid)
        gold = {t["product_code"] for t in c["truth"]}
        pred = set(items[:3])
        return {"parsed": items, "score": {**prf(len(pred & gold), len(pred - gold), len(gold - pred)),
                                           "hits": len(pred & gold), "truth": sorted(gold),
                                           "declined_pushed": len(pred & set(c["declined"]))}}
    if lh == 2:
        c = next(x for x in get(2)["cases"] if x["event_id"] == cid)
        gold, pred = set(c["actual"]), set(items)
        return {"parsed": items, "score": {**prf(len(pred & gold), len(pred - gold), len(gold - pred)),
                                           "truth": sorted(gold)}}
    c = next(x for x in get(3)["cases"] if x["id"] == cid)
    gold = {_norm(g): g for g in c["gold"]}
    pred = {_norm(i) for i in items}
    s = prf(len(pred & set(gold)), len(pred - set(gold)), len(set(gold) - pred))
    return {"parsed": items, "score": {**s, "exact": pred == set(gold), "truth": c["gold"]}}


def score_all() -> dict:
    from ..experiments.run import prf
    summary = {}
    for lh in (1, 2, 3):
        for arm in ("without", "with"):
            files = sorted((TDIR / f"LH{lh}").glob(f"*.{arm}.json")) if (TDIR / f"LH{lh}").exists() else []
            trs = [json.loads(f.read_text()) for f in files]
            done = [t for t in trs if t.get("status") == "done"]
            for t in done:
                t.update(score_one(t))
                save(t)
            ok = [t for t in done if "tp" in t.get("score", {})]
            tp, fp, fn = (sum(t["score"][k] for t in ok) for k in ("tp", "fp", "fn"))
            calls = [sum(1 for m in t["messages"] if m.get("tool_use")) for t in done]
            s = {"done": len(done), "total": len(cases_for(lh)), "unparsed": len(done) - len(ok), **prf(tp, fp, fn),
                 "avg_tool_calls": round(sum(calls) / max(1, len(calls)), 2)}
            if lh == 1:
                s["precision_at_3"] = round(tp / max(1, 3 * len(ok)), 3)
                s["declined_pushed"] = sum(t["score"].get("declined_pushed", 0) for t in ok)
            if lh == 3:
                s["exact"] = f"{sum(1 for t in ok if t['score'].get('exact'))}/{len(ok)}"
            summary[f"LH{lh}.{arm}"] = s
    TDIR.mkdir(parents=True, exist_ok=True)
    (TDIR / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def cases_for(lh: int) -> list[str]:
    return [k for k, v in cases().items() if v["lh"] == lh]


# ---------------------------------------------------------------------------
# Anthropic API driver (same loop, same files)
# ---------------------------------------------------------------------------
def run_api(case: str, arm: str, client=None):
    import anthropic
    from .llm import MODEL
    client = client or anthropic.Anthropic()
    tr = start(case, arm, driver=f"anthropic-api:{MODEL}")
    tools = [{"name": n, "description": T.TOOLS[n]["desc"], "input_schema": T.TOOLS[n]["schema"]}
             for n in tr["tools"]]
    messages = [{"role": "user", "content": tr["messages"][0]["content"]}]
    for _ in range(MAX_CALLS + 2):
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=tr["system"], tools=tools, messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        messages.append({"role": "assistant", "content": resp.content})
        text = "".join(b.text for b in resp.content if b.type == "text")
        uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason != "tool_use" or not uses:
            return finish(case, arm, text or f"(stopped: {resp.stop_reason})")
        results = []
        for i, tu in enumerate(uses):
            out, err = record_call(case, arm, tu.name, tu.input if isinstance(tu.input, dict) else {},
                                   say=text if i == 0 else "")
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": out, "is_error": err})
        messages.append({"role": "user", "content": results})
    return finish(case, arm, "(stopped: turn limit)")


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="transcripts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("list")
    a.add_argument("--lh", type=int)
    a.add_argument("--arm")
    a.add_argument("--pending", action="store_true")
    a = sub.add_parser("start")
    a.add_argument("case")
    a.add_argument("arm", choices=["with", "without"])
    a.add_argument("--driver", default="claude-session")
    a = sub.add_parser("call")
    a.add_argument("case")
    a.add_argument("arm", choices=["with", "without"])
    a.add_argument("tool")
    a.add_argument("args", nargs="?", default="{}")
    a.add_argument("--say", default="")
    a = sub.add_parser("final")
    a.add_argument("case")
    a.add_argument("arm", choices=["with", "without"])
    sub.add_parser("score")
    a = sub.add_parser("run-api")
    a.add_argument("--lh", type=int)
    a.add_argument("--arm", choices=["with", "without"])
    a.add_argument("--limit", type=int, default=0)
    x = ap.parse_args(argv)

    if x.cmd == "list":
        for k, v in cases().items():
            if x.lh and v["lh"] != x.lh:
                continue
            for arm in ([x.arm] if x.arm else ["without", "with"]):
                p = path(k, arm)
                st = json.loads(p.read_text())["status"] if p.exists() else "missing"
                if not x.pending or st != "done":
                    print(k, arm, st)
    elif x.cmd == "start":
        tr = start(x.case, x.arm, x.driver)
        print("=== SYSTEM PROMPT ===\n" + tr["system"])
        print("\n=== TOOLS AVAILABLE ===")
        for n in tr["tools"]:
            print(f"- {n}{json.dumps(T.TOOLS[n]['schema']['properties'])}: {T.TOOLS[n]['desc']}")
        print("\n=== USER ===\n" + tr["messages"][0]["content"])
    elif x.cmd == "call":
        try:
            args = json.loads(x.args)
        except json.JSONDecodeError as e:
            sys.exit(f"invalid JSON args: {e}")
        out, err = record_call(x.case, x.arm, x.tool, args, x.say)
        print(("TOOL ERROR: " if err else "") + (out if len(out) <= PRINT_CHARS else out[:PRINT_CHARS] +
                                                  f"... [{len(out) - PRINT_CHARS} more chars]"))
    elif x.cmd == "final":
        tr = finish(x.case, x.arm, sys.stdin.read())
        print("recorded. parsed final line:", tr.get("parsed"))
    elif x.cmd == "score":
        print(json.dumps(score_all(), indent=1))
    elif x.cmd == "run-api":
        todo = [(k, a) for k, v in cases().items() if not x.lh or v["lh"] == x.lh
                for a in ([x.arm] if x.arm else ["without", "with"])]
        for i, (k, a) in enumerate(todo):
            if x.limit and i >= x.limit:
                break
            tr = run_api(k, a)
            print(k, a, tr.get("parsed"), json.dumps(tr.get("score")))
        print(json.dumps(score_all(), indent=1))


if __name__ == "__main__":
    main()
