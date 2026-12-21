#!/usr/bin/env python
"""Threshold sweep (Table 14), embedding-type comparison (Table 13), alpha grid. These use KG-evidence scoring (no LLM),
except --what alpha which reuses cached LLM scores. Operational definitions are stated in the output JSON."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.common import write_result
from kgrag.foldctx import FoldContext
from kgrag.scoring import hybrid_score

ap = argparse.ArgumentParser()
ap.add_argument("--what", choices=["threshold", "embedding", "alpha"], required=True)
ap.add_argument("--folds", type=int, nargs="+", default=[0])
a = ap.parse_args()
smoke = any(__import__("json").loads(p.read_text())["_provenance"]["mock_or_smoke_output"]
            for p in (config.OUT / "results").glob("embeddings_fold*.json"))


def cooccur_ok(X, seed, cand, min_n=10):
    h = lambda c: set(X.dxd.loc[X.dxd["icd_code"] == c, "hadm_id"])
    return len(h(seed) & h(cand)) >= min_n


def sweep(X, values, kw):
    out = {}
    for v in values:
        recs = []
        for t in X.tasks:
            if not X.usable(t): continue
            ret, s = X.run_task(t, **kw(v))
            rel = ret.related[ret.related["icd_code"] != t["seed_code"]]
            fp = np.mean([not (X.block_of.get(c) == t["block_id"] or cooccur_ok(X, t["seed_code"], c)) for c in rel["icd_code"]]) if len(rel) else np.nan
            y = X.y_te[t["task_id"]]
            recs.append({"n_related": len(rel), "fp_rate": fp, "retrieval_s": ret.timings["semantic_expansion_s"] + ret.timings["graph_traversal_s"],
                         "auc_kg_only": roc_auc_score(y, s) if len(set(y)) == 2 else np.nan,
                         "sim_var": float(np.var(rel["sim"])) if len(rel) > 1 else np.nan})
        out[str(v)] = pd.DataFrame(recs).mean().to_dict()
    return out


res = {}
if a.what in ("threshold", "embedding"):
    for f in a.folds:
        X = FoldContext(f)
        if a.what == "threshold":
            res[f"fold{f}"] = sweep(X, [0.50, 0.65, 0.75, 0.85], lambda v: {"threshold": v})
        else:
            res[f"fold{f}"] = sweep(X, ["n2v", "text", "hybrid"], lambda v: {"kind": v})
    res["definitions"] = {"fp_rate": "share of retrieved related diagnoses that are neither in the seed's ICDBlock nor co-occur "
                          "with it in >=10 dev admissions (the manuscript does not define 'false positives')",
                          "auc_kg_only": "macro AUC of the KG-evidence score on the full test partition, NO LLM - not the "
                          "full-system AUC shown in the paper's Table 13", "sim_var": "variance of cosine similarity among retrieved related diagnoses"}
else:
    P = pd.concat([pd.read_csv(f, dtype={"task_id": str}) for f in sorted((config.OUT / "predictions").glob("fold*.csv.gz"))])
    S = P[P["in_sample"]]
    for al in config.ALPHA_GRID:
        aucs = []
        for _, g in S.groupby(["fold", "task_id"]):
            if g["y"].nunique() == 2:
                aucs.append(roc_auc_score(g["y"], hybrid_score(g["s_adm"].values, g["s_llm"].values, al)))
        res[str(al)] = float(np.mean(aucs))
    res["note"] = "Evaluated on the TEST sample for transparency only; this is NOT the development-partition grid search the paper describes."
print(res)
write_result(f"sensitivity_{a.what}", res, mock=smoke)
