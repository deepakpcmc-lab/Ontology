#!/usr/bin/env python
"""AUC-ROC per (fold,task), macro-average, DeLong / cluster-bootstrap CIs, paired DeLong tests (Table 5 analogue).
Hybrid = Eq. 4 with admission-level terms, evaluated on the LLM-scored sample; B1-B3 are reported on the SAME sample
(fair comparison) and on the full test partitions."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.common import write_result
from kgrag.scoring import hybrid_score
from kgrag.stats import cluster_bootstrap_macro, delong_paired_test, delong_ci

ap = argparse.ArgumentParser()
ap.add_argument("--alpha", type=float, default=config.ALPHA); ap.add_argument("--n-boot", type=int, default=500)
a = ap.parse_args()

files = sorted((config.OUT / "predictions").glob("fold*.csv.gz"))
P = pd.concat([pd.read_csv(f, dtype={"task_id": str}) for f in files], ignore_index=True)
P["b3"] = P["s_adm"]; P["hybrid"] = np.nan
have_llm = P["s_llm"].notna().any()
if have_llm:
    for (f, t), g in P[P["in_sample"]].groupby(["fold", "task_id"]):
        P.loc[g.index, "hybrid"] = hybrid_score(g["s_adm"].values, g["s_llm"].values, a.alpha)


def auc(g, col):
    ok = g[col].notna()
    return roc_auc_score(g.loc[ok, "y"], g.loc[ok, col]) if g.loc[ok, "y"].nunique() == 2 else np.nan


rows = []
for (f, t), g in P.groupby(["fold", "task_id"]):
    s = g[g["in_sample"]]
    r = {"fold": f, "task_id": t}
    for c in ("b1", "b2", "b3"):
        r[f"{c}_full"] = auc(g, c); r[f"{c}_sample"] = auc(s, c)
    r["hybrid_sample"] = auc(s, "hybrid") if have_llm else np.nan
    if have_llm and s["y"].nunique() == 2:
        for c in ("b1", "b2", "b3"):
            d, p = delong_paired_test(s["y"].values, s["hybrid"].values, s[c].values); r[f"delta_vs_{c}"] = d; r[f"p_vs_{c}"] = p
    rows.append(r)
T = pd.DataFrame(rows)
tdir = config.OUT / "tables"; tdir.mkdir(parents=True, exist_ok=True); T.to_csv(tdir / "auc_per_fold_task.csv", index=False)

S = P[P["in_sample"]]
res = {"alpha": a.alpha, "n_groups": int(len(T)), "llm_scored": bool(have_llm), "eval_full_test": {}, "eval_llm_sample": {}}
for c in ("b1", "b2", "b3"):
    res["eval_full_test"][c] = {"macro_auc": float(T[f"{c}_full"].mean())}
for c in ("b1", "b2", "b3", "hybrid"):
    col = f"{c}_sample"
    if c == "hybrid" and not have_llm: continue
    pt, lo, hi = cluster_bootstrap_macro(S.rename(columns={}), ["fold", "task_id"], c, a.n_boot)
    res["eval_llm_sample"][c] = {"macro_auc": float(T[col].mean()), "bootstrap_ci95": [lo, hi]}
if have_llm:
    for c in ("b1", "b2", "b3"):
        p = T[f"p_vs_{c}"].dropna()
        res[f"hybrid_vs_{c}"] = {"mean_delta_auc": float(T[f"delta_vs_{c}"].mean()),
                                 "frac_groups_p_lt_0.05": float((p < 0.05).mean()), "n_groups": int(len(p))}
prim = T[T["task_id"].isin(config.PRIMARY_TASKS)].groupby("task_id").mean(numeric_only=True).drop(columns="fold")
res["primary_tasks_mean_auc"] = prim.to_dict("index")
res["note_chi2"] = ("The manuscript's chi-square statistic (18.4) has no defined computation for AUC comparisons; "
                    "paired DeLong tests are reported instead.")
print(pd.json_normalize(res).T.to_string()[:3000])
smoke = any(__import__("json").loads(Path(f).read_text())["_provenance"]["mock_or_smoke_output"]
            for f in (config.OUT / "results").glob("predict_fold*.json"))
write_result("main_auc", res, mock=smoke, inputs=files)
