#!/usr/bin/env python
"""Hybrid embeddings (Eq. 1) for fold f. Node2Vec is fitted on the DEV graph only; SBERT needs no fitting."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.cohort import load_cohort
from kgrag.common import write_result
from kgrag.embeddings import (EmbeddingStore, hybrid, node2vec_gensim, node2vec_gds, text_embeddings, l2)

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--graph-backend", choices=["gensim", "gds", "none"], default="gensim")
ap.add_argument("--text-backend", choices=["sbert", "hash"], default="sbert",
                help="'hash' is a smoke-test stand-in, never use for reported results")
a = ap.parse_args()

adm, dx, labs, titles, labitems, tasks = load_cohort()
dev = adm[adm["fold"] != a.fold]["hadm_id"]
dxd, labd = dx[dx["hadm_id"].isin(dev)], labs[labs["hadm_id"].isin(dev)]
codes = sorted(dx["icd_code"].unique())

if a.graph_backend == "gensim":
    edges = pd.concat([
        pd.DataFrame({"u": "adm:" + dxd["hadm_id"].astype(str), "v": "dx:" + dxd["icd_code"]}),
        pd.DataFrame({"u": "adm:" + labd["hadm_id"].astype(str), "v": "lab:" + labd["itemid"].astype(str)}),
        pd.DataFrame({"u": "dx:" + dxd["icd_code"], "v": "blk:" + dxd["block_id"].astype(str)}).dropna().drop_duplicates()])
    n2v = node2vec_gensim(edges)
elif a.graph_backend == "gds":
    from neo4j import GraphDatabase
    n2v = node2vec_gds(GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)))
else:
    n2v = {}
N = np.stack([n2v.get("dx:" + c, np.zeros(config.N2V["dim"])) for c in codes])
lab_ids = labitems.index.values
T_all = text_embeddings([str(titles.get(c, c)) for c in codes] + [str(x) for x in labitems.values], a.text_backend)
T, lab_text = T_all[:len(codes)], T_all[len(codes):]
H = hybrid(N, T)
d = config.OUT / "embeddings"; d.mkdir(parents=True, exist_ok=True)
EmbeddingStore(codes, H, N, T, lab_ids, lab_text).save(d / f"fold{a.fold}.npz")
smoke = a.text_backend == "hash" or a.graph_backend == "none"
write_result(f"embeddings_fold{a.fold}", {"diagnoses": len(codes), "with_node2vec_vector": int((np.linalg.norm(N, axis=1) > 0).sum()),
             "graph_backend": a.graph_backend, "text_backend": a.text_backend,
             "mean_hybrid_norm": float(np.linalg.norm(H, axis=1).mean())}, mock=smoke)
