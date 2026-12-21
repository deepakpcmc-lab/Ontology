#!/usr/bin/env python
"""Latency benchmark (Tables 9/11): wall-clock per stage over N queries, CPU only. Real LLM latency needs the API (no --mock-llm)."""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.common import write_result
from kgrag.foldctx import FoldContext
from kgrag.llm import Claude, user_message
from kgrag.retrieval import ground_query
from kgrag.scoring import admission_summary

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--mock-llm", action="store_true"); ap.add_argument("--model", default=config.LLM_MODEL)
a = ap.parse_args()
X = FoldContext(a.fold); claude = Claude(a.model, mock=a.mock_llm)
tasks = [t for t in X.tasks if X.usable(t)]
rows = []
for i in range(a.n):
    t = tasks[i % len(tasks)]
    t0 = time.perf_counter(); seed = ground_query(f"Patient with {t['name']} - what labs are abnormal?", X.titles); tg = time.perf_counter() - t0
    ret, _ = X.run_task({**t, "seed_code": t["seed_code"]})
    h = int(X.test["hadm_id"].iloc[i % len(X.test)])
    msg = user_message(ret.context, admission_summary(h, X.labs_by_hadm, X.labitems), t["name"])
    rows.append({"query_grounding_s": tg, **ret.timings, "llm_reasoning_s": claude.time_call(msg)})
D = pd.DataFrame(rows); D["total_s"] = D.sum(axis=1)
res = {c: {"median": float(D[c].median()), "p5": float(D[c].quantile(.05)), "p95": float(D[c].quantile(.95))} for c in D}
print(D.describe().T[["mean", "50%", "max"]])
write_result("latency_benchmark", {"n_queries": a.n, "stages": res, "hardware_note": "record CPU/RAM of this machine in the paper"},
             mock=a.mock_llm)
