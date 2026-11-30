"""Grounding audit for recorded agent transcripts.

Every node id an agent cites in its final answer (G001, E0012, X003, C0042, BK07,
EV012, D0021, CR0012, CP003, OP001) must appear in the user turn or in a tool result
of the *same* transcript. Anything else is either invented or leaked from outside
the loop, and is reported.

Run:  python -m ontology_agent.agent.audit
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from .transcripts import TDIR

ID_RE = re.compile(r"\b(G\d{3}|E\d{4}|X\d{3}|C\d{4}|BK\d{2}|EV\d{3}|D\d{4}|CR\d{4}|CP\d{3}|OP\d{3})\b")


@lru_cache(maxsize=1)
def known_names() -> list[str]:
    """Names of people and organisations in the graph (anything an agent could leak across cases)."""
    from ..kg.build import load_graph
    g, _ = load_graph()
    names = set()
    for t in ("LegalEntity", "ExternalCompany", "Contact", "Banker"):
        for n in g.of_type(t):
            if not n.startswith("UNRES:"):
                names.add(g.name(n))
    for r in g.of_type("LegalEntity"):
        for e in g.outs(r, "JV_PARTNER_WITH"):
            names.add(e.props.get("jv_name", ""))
    return sorted(x for x in names if len(x) > 5)


def audit_one(tr: dict) -> list[str]:
    seen = " ".join(m.get("content", "") for m in tr["messages"] if m["role"] in ("user", "tool"))
    seen_ids = set(ID_RE.findall(seen))
    final = next((m["text"] for m in reversed(tr["messages"]) if m.get("final")), "")
    bad = set(ID_RE.findall(final)) - seen_ids
    low_seen, low_final = seen.lower(), final.lower()
    for nm in known_names():
        if nm.lower() in low_final and nm.lower() not in low_seen:
            bad.add(nm)
    return sorted(bad)


def audit_all() -> dict:
    out, n = {}, 0
    for f in sorted(TDIR.glob("LH*/*.json")):
        tr = json.loads(f.read_text())
        if tr.get("status") != "done":
            continue
        n += 1
        bad = audit_one(tr)
        if bad:
            out[f"{tr['case']}.{tr['arm']}"] = bad
    return {"transcripts_checked": n, "with_ungrounded_ids": len(out), "details": out}


if __name__ == "__main__":
    print(json.dumps(audit_all(), indent=1))
