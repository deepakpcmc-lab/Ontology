#!/usr/bin/env python
"""Stages 1-5 + baselines for one or all folds. Writes outputs/predictions/fold{f}.csv.gz (raw scores, no AUC yet).
LLM responses are cached on disk, so re-running never changes a score and never re-bills."""
import argparse, sys, zlib, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.common import write_result
from kgrag.foldctx import FoldContext
from kgrag.llm import Claude, user_message
from kgrag.scoring import b1_logreg, b2_cosine, admission_summary

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, help="omit to run all folds")
ap.add_argument("--backend", choices=["pandas", "neo4j"], default="pandas")
ap.add_argument("--llm-per-task", type=int, default=40, help="admissions per (fold,task) sent to the LLM (balanced pos/neg)")
ap.add_argument("--no-llm", action="store_true"); ap.add_argument("--mock-llm", action="store_true")
ap.add_argument("--model", default=config.LLM_MODEL)
ap.add_argument("--threshold", type=float, default=config.SIM_THRESHOLD)
ap.add_argument("--no-ontology", action="store_true")
a = ap.parse_args()

claude = None if a.no_llm else Claude(a.model, mock=a.mock_llm)
driver = None
if a.backend == "neo4j":
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
out = config.OUT / "predictions"; out.mkdir(parents=True, exist_ok=True)

for f in ([a.fold] if a.fold is not None else range(config.K_FOLDS)):
    emb_meta = json.loads((config.OUT / "results" / f"embeddings_fold{f}.json").read_text())["_provenance"]
    smoke = a.mock_llm or emb_meta["mock_or_smoke_output"]
    X = FoldContext(f, backend=a.backend, driver=driver)
    rows, stats = [], {"llm_calls": 0, "llm_cached": 0, "llm_parse_failures": 0, "skipped_tasks": []}
    for t in X.tasks:
        if not X.usable(t):
            stats["skipped_tasks"].append(t["task_id"]); continue
        y = X.y_te[t["task_id"]]
        ret, s_adm = X.run_task(t, threshold=a.threshold, ontology=not a.no_ontology)
        b1 = b1_logreg(X.Xdev, X.y_dev[t["task_id"]], X.Xte)
        b2 = b2_cosine(X.store.T[X.store.idx[t["seed_code"]]], X.Ms_te, X.lab_text)
        rng = np.random.default_rng([config.SEED, f, zlib.crc32(t["task_id"].encode())])
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        n_neg = min(len(neg), a.llm_per_task - min(len(pos), a.llm_per_task // 2)); n_pos = min(len(pos), a.llm_per_task - n_neg)
        sel = np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]))
        s_llm = np.full(len(y), np.nan); lat = np.full(len(y), np.nan)
        if claude is not None:
            for i in sel:
                h = int(X.test["hadm_id"].iloc[i])
                msg = user_message(ret.context, admission_summary(h, X.labs_by_hadm, X.labitems), t["name"])
                conf, l, cached = claude.score(msg, {"fold": f, "task_id": t["task_id"], "hadm_id": h})
                stats["llm_calls"] += 1; stats["llm_cached"] += int(cached)
                if conf is None: stats["llm_parse_failures"] += 1
                else: s_llm[i] = conf
                if not cached: lat[i] = l
        in_sample = np.zeros(len(y), bool); in_sample[sel] = True
        rows.append(pd.DataFrame({"fold": f, "task_id": t["task_id"], "hadm_id": X.test["hadm_id"].values,
                                  "subject_id": X.test["subject_id"].values, "y": y, "b1": b1, "b2": b2, "s_adm": s_adm,
                                  "s_llm": s_llm, "llm_latency_s": lat, "in_sample": in_sample,
                                  "n_related": len(ret.related) - 1, "n_evidence_rows": len(ret.evidence),
                                  **{k: v for k, v in ret.timings.items()}}))
        print(f"fold {f} task {t['task_id']:>6}: pos={int(y.sum())}/{len(y)} related={len(ret.related)-1} sample={len(sel)}")
    pd.concat(rows).to_csv(out / f"fold{f}.csv.gz", index=False)
    write_result(f"predict_fold{f}", {**stats, "alpha_used_downstream": config.ALPHA, "threshold": a.threshold,
                 "ontology_filter": not a.no_ontology, "model": a.model, "llm_per_task": a.llm_per_task,
                 "llm_enabled": claude is not None}, mock=smoke)
