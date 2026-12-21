#!/usr/bin/env python
"""Hallucination protocol (Section 5). Two modes:
  make-sheet : sample 500 cached (non-mock) LLM responses, proportional across tasks, write a blank annotation CSV
  stats      : read the completed sheet -> Cohen's kappa, hallucination rate, Wilson intervals (computed, not assumed)
Annotation itself is human work; this script never invents labels."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.common import write_result
from kgrag.stats import kappa, wilson

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["make-sheet", "stats"]); ap.add_argument("--n", type=int, default=500)
ap.add_argument("--sheet", default=str(config.OUT / "annotation" / "annotation_sheet.csv"))
a = ap.parse_args()
LABELS = ["none", "I", "II", "III"]

if a.mode == "make-sheet":
    recs = []
    for p in (config.OUT / "llm_cache").glob("*.jsonl"):
        if p.name.startswith("MOCK_"): continue
        recs += [json.loads(l) for l in p.read_text().splitlines()]
    recs = [r for r in recs if r.get("meta")]
    if not recs: sys.exit("No real, metadata-tagged LLM responses in the cache.")
    df = pd.DataFrame([{"task_id": r["meta"]["task_id"], "fold": r["meta"]["fold"], "hadm_id": r["meta"]["hadm_id"],
                        "input": r["user"], "response": r["raw"]} for r in recs])
    rng = np.random.default_rng(config.SEED); tasks = sorted(df["task_id"].unique())
    quota = {t: a.n // len(tasks) for t in tasks}
    for t in rng.permutation(tasks)[: a.n - sum(quota.values())]: quota[t] += 1
    pick = pd.concat([g.sample(min(quota[t], len(g)), random_state=config.SEED) for t, g in df.groupby("task_id")])
    pick.insert(0, "response_id", range(len(pick)))
    for c in ["r1_label", "r2_label", "consensus_label", "n_verifiable_claims", "n_typeI", "n_typeII", "n_typeIII"]:
        pick[c] = ""
    Path(a.sheet).parent.mkdir(parents=True, exist_ok=True); pick.to_csv(a.sheet, index=False)
    print(f"Wrote {len(pick)} rows -> {a.sheet}. Labels: {LABELS} (worst claim per response); counts are consensus claim counts.")
else:
    d = pd.read_csv(a.sheet)
    d = d[d["r1_label"].isin(LABELS) & d["r2_label"].isin(LABELS)]
    n = len(d); k = kappa(d["r1_label"], d["r2_label"])
    num = d[["n_typeI", "n_typeII"]].astype(float).sum().sum(); den = d["n_verifiable_claims"].astype(float).sum()
    claim = wilson(num, den); resp = wilson(int(d["consensus_label"].isin(["I", "II"]).sum()), n)
    res = {"n_responses": n, "cohens_kappa": k, "claim_level_rate_typeI_II": claim[0], "claim_level_wilson95": claim[1:],
           "response_level_rate": resp[0], "response_level_wilson95": resp[1:],
           "wilson_half_width_response_level": (resp[2] - resp[1]) / 2,
           "typeIII_claims": float(d["n_typeIII"].astype(float).sum()),
           "note": "The manuscript's '+-4.4% for a rate of 8-9%' equals the worst-case (p=0.5) margin for n=500; "
                   "the value above is what the Wilson interval actually gives for the observed rate."}
    print(res); write_result("hallucination_stats", res, inputs=[a.sheet])
