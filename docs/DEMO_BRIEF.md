# Frontline Client Intelligence Graph — Demo Brief

**Audience.** Product owners, frontline bankers, and technology stakeholders reviewing the ontology-agent demo.

**Purpose.** This demo tests the original lighthouse hypothesis:

> Can a **shared CIB client ontology + knowledge graph** materially improve the quality of frontline opportunity intelligence by connecting client, relationship, transaction, product and event signals that today’s RAG and analytics solutions treat separately?

It is a working prototype on **synthetic CIB data** (fictional companies and people). Every data type named in the original brief is present. The UI walks through the ontology, the graph, an agent that answers banker questions, and the three lighthouse experiments.

**How to read the numbers.** Hidden ground truth was generated from the same *kinds* of signals the graph uses (with noise). The results prove the pipeline and evaluation protocol work end-to-end. They are **not** evidence that the business hypothesis is true on real books. The same protocol is meant to be re-run on bank data.

**How to open the demo.** Double-click `demo_offline.html` in the repo root (no Python required), or run `python -m ontology_agent serve` and open http://127.0.0.1:8000.

---

## Why an ontology (not “just a graph” or “just RAG”)

An **ontology** is a shared contract for meaning: which things exist, how they may relate, and which inferences are allowed. In this demo it is the contract between source systems, the knowledge graph, and the agent.

It has three layers:

1. **Schema** — classes (`ClientGroup`, `LegalEntity`, `Contact`, `Product`, `CorporateEvent`, …) and relations (`BELONGS_TO_GROUP`, `HOLDS`, `PAYS`, `JV_PARTNER_WITH`, …) with domain/range checks. Nothing is loaded into the graph unless it fits this schema.
2. **Axioms** — inference that materialises facts bankers need but source systems do not store: transitive ownership (`ULTIMATE_PARENT`), supplier-from-payments (`SUPPLIER_OF`), group-level contact (`CONTACT_OF` as `WORKS_AT ∘ BELONGS_TO_GROUP`), and client-to-client trade (`TRADES_WITH`).
3. **Playbooks** — domain knowledge: event type → GB / TB / Markets need, plus cross-sell signal rules (unhedged FX flows, supplier concentration, wallet gap, call-report intent, …), each evaluated against the client’s graph context.

That is why the original routing table is not “always use a graph.” The ontology tells the agent **which questions need which technology**, and gives the graph **typed, checkable joins** that RAG cannot do.

The schema lives in `ontology_agent/ontology.py` and can be exported as OWL/Turtle (`ontology/cib_client_ontology.ttl`).

---

## Original requirement: question type → best technology

The original routing table is implemented as the **router**. Not every banker question should hit the graph.

| Banker question | Best technology | What the ontology / demo actually does |
|---|---|---|
| “Find the latest call report” | Search / vector RAG | Document search; unstructured retrieval is enough. |
| “Summarise this credit paper” | LLM + RAG | Fetch the paper; Claude (or extractive fallback) summarises. |
| “What’s Client X’s revenue?” | SQL / semantic layer | Governed metric (`query_metric`); SQL is shown in the answer. |
| “What products does Client X have?” | SQL / graph | Walk `ClientGroup ← LegalEntity —HOLDS→ Product`. |
| **“What opportunity is implied by Client X’s subsidiaries, flows, wallet and recent events?”** | **Graph + analytics + LLM** | Join ownership, payments, wallet, pipeline, events and playbook. |
| **“How are Client A and Company B connected?”** | **Graph** | Multi-hop paths (JV, supplier payments, shared director, former employer, deals). |
| **“What similar deals have we executed for related clients?”** | **GraphRAG** | Expand related parties on the graph, then retrieve their deals. |
| **“What changed across my portfolio and what should I do?”** | **Graph + analytics + agent** | Events, flow shocks, intents, pipeline and coverage gaps, ranked actions. |

The original brief already marked the last four as graph-shaped. The demo’s extra routes (**Event → opportunity**, **relationship multi-hop**) map to Lighthouse 2 and 3.

---

## Demo parts (what each tab is for)

### 1. Ask the agent

The live banker surface. Pick a persona, type a question (English or Chinese), or click an example from the original table.

Look at four things on every answer:

- **Routing highlight** — which row of the original table this question matched, so stakeholders see that RAG/SQL still win on lookup and metrics.
- **Answer with evidence** — product codes, paths, SQL, or document snippets; node ids are cited for audit.
- **Evidence subgraph** — the slice of the ontology graph that actually supported the answer; click a node to inspect, double-click to expand.
- **Agent trace + banker feedback** — tool calls (offline planner or Claude); thumbs up/down feed **banker acceptance** for the pilot.

Suggested 10-minute path:

1. “What opportunity is implied by Aurora Logistics' subsidiaries, flows, wallet and recent events?”
2. “How are Aurora Logistics and Harrowgate Steel Trading connected?”
3. Select banker Sarah Lim, then “What changed across my portfolio and what should I do?”
4. Click through the eight original questions to watch routing change.

### 2. Explore graph

Neighbourhood view of a client group (depth 1 or 2). This is the ontology *instantiated*: legal entities, products, counterparties, events, contacts, bankers.

It shows why RAG fails on the original “complex client group” requirement: facts live in **typed edges** (ownership %, payment purpose, board seats), not in a single document. Interaction nodes are hidden by default so the picture stays readable.

### 3. Ontology

The contract itself, not the instance data.

- **Classes** — the shared CIB vocabulary (organisation hierarchy, people, products, wallet, pipeline, deals, events, documents, intents).
- **Relations** — including inferred ones (`SUPPLIER_OF`, `ULTIMATE_PARENT`, `TRADES_WITH`, `CONTACT_OF`).
- **Event playbook** — e.g. `ACQUISITION` → M&A if no recent mandate, acquisition finance only if leverage &lt; 3.5x, FX hedge if currencies differ, cash management if no TB in the target country.
- **OWL / Turtle export** — the same schema as an OWL ontology for SHACL / triple-store use later.

This tab answers “what is an ontology here?”: a **governed language** for client intelligence, not a slide of boxes.

### 4. Lighthouse experiments (summary)

Aggregate scores for the three experiments named in the original brief, plus graph-build quality (nodes/edges, inferred relations, payment entity-resolution precision/recall).

Use this tab for the one-slide result; use LH1–LH3 to **open a case** and show *why* with vs without ontology differs.

---

## The three lighthouse experiments (original brief → demo)

Each LH tab is the same layout: **without ontology (today)** vs **with ontology (graph agent)**, case list, side-by-side recommendations, hidden ground truth, relations used, filters, evidence subgraph, and **actual LLM tool-use transcripts** (document RAG only vs ontology/graph tools).

### LH1 — Cross-sell / Next Best Action

**Original design.** 20–30 clients; payments + product holdings + wallet + pipeline + call reports; benchmark against today’s opportunity identification.

**Demo.** 25 clients. Today = CRM pipeline + product-gap list, each source on its own. Ontology = graph NBA joining those sources plus ownership and peers. Ground truth = products taken up in the next 12 months (hidden). Declined products and credit gates (e.g. leverage ≥ 3.5x) suppress bad asks.

**What the ontology adds.** Entity resolution on messy payment names so `PAYS` can join `HOLDS`; `SUBSIDIARY_OF` so a parent funding a subsidiary banked elsewhere is visible; `EXPRESSES → Intent` from call reports (including negatives such as “not interested in FX”); `HAS_WALLET` for share-of-wallet. Ablations show **no single source** matches the connected graph.

On synthetic data (illustrative only): graph NBA Precision@3 **0.35** / recall **0.81** vs today’s **0.24** / **0.56**; 18 net-new hits vs 10; 0 declined products recommended vs 1.

### LH2 — Event → Opportunity

**Original design.** 30–50 historical corporate events; reconstruct whether the graph could identify resulting GB/TB/Markets opportunities; measure precision and banker acceptance.

**Demo.** 42 historical events. Today = news alert → generic product list by event type. Ontology = playbook evaluated **as of the event date** (holdings, countries, leverage, rating, recent M&A mandate). Ground truth = deals that actually followed. Thumbs on each recommendation record banker acceptance (not fabricated).

**What the ontology adds.** Event types are first-class (`CorporateEvent` `AFFECTS` a group, `INVOLVES` a target, `IN_COUNTRY`). Playbook conditions are queries on the graph, not keywords. That is why precision rises: e.g. drop acquisition finance at 5.0x leverage; skip cash management if already banked in-country; skip IRS if a hedge is already held. Recall stays similar; the lift is **fewer wrong products**, with a context reason on every recommendation.

On synthetic data (illustrative only): precision **0.81** vs **0.59**, F1 **0.85** vs **0.71**.

### LH3 — Relationship intelligence

**Original design.** 10–20 complex client groups; legal entities + contacts + banker interactions + historical deals; test multi-hop questions that existing Client Advisor cannot reliably answer.

**Demo.** 15 complex groups × 5 templates (75 questions). Today = document RAG (Client Advisor). Ontology = graph agent. Gold answers are computed from source systems, not from text.

The five templates are the original “multi-hop” requirement made concrete:

1. Which entities hold product P?
2. How are Client A and Company B connected?
3. Which contacts have we not met in six months? *(absence — RAG cannot retrieve a missing meeting)*
4. Which banker has the strongest relationship with the CFO?
5. What deals have we done for JV partners and suppliers? *(three-hop: client → partner → deals)*

**What the ontology adds.** Facts sit in holdings, payments, interaction logs, JV register and employment history. RAG retrieves call reports; it does not join them. That is the point of a **shared client ontology**: one traversal language across systems that never shared keys or documents.

On synthetic data (illustrative only): graph agent **72/75** exact vs Client Advisor **11/75**.

---

## How the pieces fit

```
Fragmented sources (CRM, payments, holdings, wallet, financials, deals, news, call reports)
        → ontology-constrained ETL (entity resolution + mapping + intent extract + reasoner)
        → knowledge graph
Banker question → router (original “best technology” table)
        → SQL / vector RAG / graph / analytics / GraphRAG / playbook
        → agent (offline planner or Claude) → answer + evidence subgraph + feedback
```

Scale in the demo (synthetic): ~30 groups, 139 legal entities, 189 contacts, 3k+ payment rows with messy beneficiary names, 42+8 events, ~1.9k graph nodes / ~5.8k edges, **0 ontology violations**.

---

## What to say in the room

1. The original hypothesis is unchanged: **connect signals that RAG and analytics treat separately**.
2. The ontology is the **shared CIB language** (schema + inferences + playbooks), not a visualisation.
3. The routing table is implemented: **graph only where the question is graph-shaped**.
4. The three lighthouses match the brief (cohort sizes, sources, baselines, banker acceptance hook).
5. Open LH1–LH3 case-by-case so people see **joins and filters**, not a leaderboard.
6. Re-run the same protocol on real data before claiming business impact.

---

## Related files

| Item | Location |
|---|---|
| Chinese README / run instructions | `README.md` |
| Ontology (classes, relations, playbooks) | `ontology_agent/ontology.py` |
| OWL export | `ontology/cib_client_ontology.ttl` |
| Experiment numbers | `reports/experiment_results.md` |
| Web UI | `ontology_agent/web/static/index.html` |
| Single-file offline demo | `demo_offline.html` |
