#!/usr/bin/env python
"""Compare COMPUTED results with the numbers printed in the manuscript. Never edits either side.
Exit code 1 if anything is MISMATCH/MISSING. Mock/smoke outputs are refused."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config

paper = json.loads((Path(__file__).resolve().parent.parent / "paper_reported_values.json").read_text())
R = config.OUT / "results"
rows = []


def load(name):
    p = R / f"{name}.json"
    if not p.exists(): return None, "MISSING"
    j = json.loads(p.read_text())
    return (None, "MOCK") if j["_provenance"]["mock_or_smoke_output"] else (j, "ok")


def cmp(label, paper_v, got, tol=0.0, rng=None):
    if got is None: rows.append((label, paper_v, "-", "MISSING")); return
    ok = (rng[0] - tol <= got <= rng[1] + tol) if rng else abs(got - paper_v) <= tol
    rows.append((label, rng or paper_v, round(got, 4) if isinstance(got, float) else got, "MATCH" if ok else "MISMATCH"))


j, st = load("table1_dataset_stats")
for k, v in paper["table1"].items(): cmp(f"Table1 {k}", v, j and j.get(k), 0)
j, st2 = load("cohort_summary")
for k, v in paper["cohort"].items(): cmp(f"Cohort {k}", v, j and j.get(k), 0)
j, st3 = load("main_auc")
for s, v in paper["auc_macro"].items():
    sect = "eval_llm_sample" if s == "hybrid" else "eval_full_test"
    cmp(f"AUC {s} ({sect})", v, j and j.get(sect, {}).get(s, {}).get("macro_auc"), tol=0.02, rng=paper["auc_ci"][s])
j, st4 = load("hallucination_stats")
cmp("Hallucination rate (hybrid, claim-level)", None, j and j.get("claim_level_rate_typeI_II"), tol=0.005, rng=paper["hallucination"]["hybrid_rate"])
cmp("Wilson half-width", paper["hallucination"]["wilson_margin"], j and j.get("wilson_half_width_response_level"), tol=0.005)
j, st5 = load("latency_benchmark")
cmp("Latency total median (s)", None, j and j["stages"]["total_s"]["median"], rng=paper["latency_s"]["total"])
cmp("Latency non-LLM median (s)", paper["latency_s"]["non_llm_cumulative"],
    j and sum(j["stages"][k]["median"] for k in j["stages"] if k not in ("llm_reasoning_s", "total_s")), tol=0.3)
w = max(len(r[0]) for r in rows)
for r in rows: print(f"{r[0]:<{w}}  paper={str(r[1]):<14} computed={str(r[2]):<10} {r[3]}")
print("\nStatus of source files:", dict(table1=st, cohort=st2, auc=st3, halluc=st4, latency=st5))
sys.exit(0 if all(r[3] == "MATCH" for r in rows) else 1)
