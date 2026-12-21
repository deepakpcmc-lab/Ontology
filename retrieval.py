"""Stages 1-4: query grounding, semantic expansion (Eq. 2), graph traversal, evidence aggregation / context."""
from __future__ import annotations
import re, time
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from . import config


def ground_query(query: str, titles: pd.Series) -> str:
    """Stage 1: keyword matching against ICD-9 long titles (token overlap, deterministic)."""
    q = set(re.findall(r"[a-z]{3,}", query.lower()))
    best, best_score = None, 0.0
    for code, t in titles.items():
        toks = set(re.findall(r"[a-z]{3,}", str(t).lower()))
        s = len(q & toks) / (len(toks) ** 0.5 or 1)
        if s > best_score:
            best, best_score = code, s
    if best is None:
        raise ValueError("query could not be grounded to a diagnosis")
    return best


def expand(seed_code: str, store, kind="hybrid", threshold=config.SIM_THRESHOLD) -> pd.DataFrame:
    """Stage 2, Eq. 2: diagnoses with cos(e_q, e_d) >= threshold. Seed itself is kept (sim = 1)."""
    M = store.matrix(kind)
    v = M[store.idx[seed_code]]
    nv = np.linalg.norm(v)
    sims = (M @ v) / (np.linalg.norm(M, axis=1) * nv + 1e-12) if nv > 0 else np.zeros(len(M))
    df = pd.DataFrame({"icd_code": store.codes, "sim": sims})
    df = df[(df["sim"] >= threshold) | (df["icd_code"] == seed_code)]
    df.loc[df["icd_code"] == seed_code, "sim"] = 1.0
    return df.sort_values("sim", ascending=False).reset_index(drop=True)


def ontology_filter(ev: pd.DataFrame, block_of: dict, valid_lab_ids: set) -> pd.DataFrame:
    """valid_O(c) (Eq. 6). The manuscript does not define this operationally. Here: domain/range validity --
    the diagnosis must be mapped to an ICDBlock (BELONGS_TO exists) and the lab must be a defined LabTest.
    Replace with your original rule if it was stricter; the ablation numbers depend on it."""
    ok = ev["icd_code"].map(lambda c: block_of.get(c) is not None) & ev["itemid"].isin(valid_lab_ids)
    return ev[ok].reset_index(drop=True)


@dataclass
class Retrieval:
    seed: str
    related: pd.DataFrame            # icd_code, sim, n_patients, s_evidence
    evidence: pd.DataFrame           # icd_code, itemid, lab, prevalence, ..., w (relevance weight)
    context: dict
    timings: dict = field(default_factory=dict)


def retrieve(seed_code, backend, store, titles, block_of, valid_lab_ids, *, kind="hybrid",
             threshold=config.SIM_THRESHOLD, ontology=True) -> Retrieval:
    t = {}
    t0 = time.perf_counter()
    rel = expand(seed_code, store, kind, threshold)
    t["semantic_expansion_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ev = backend.lab_evidence(list(rel["icd_code"]))
    if ontology:
        ev = ontology_filter(ev, block_of, valid_lab_ids)
    t["graph_traversal_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rel["n_patients"] = rel["icd_code"].map(backend.patients_per_dx).fillna(0).astype(int)
    rel["s_evidence"] = rel["sim"] * np.log1p(rel["n_patients"])               # Eq. 3
    mx = rel["s_evidence"].max()
    rel["w"] = rel["s_evidence"] / mx if mx > 0 else 0.0                        # normalised to [0,1] over candidates
    ev = ev.merge(rel[["icd_code", "w"]], on="icd_code", how="left")
    ctx = build_context(seed_code, rel, ev, titles)
    t["context_building_s"] = time.perf_counter() - t0
    return Retrieval(seed_code, rel, ev, ctx, t)


def build_context(seed, rel, ev, titles) -> dict:
    """Stage 4: structured JSON evidence object (capped to keep the prompt bounded)."""
    top = rel.head(config.PROMPT_TOP_DX)
    ctx = {"seed_diagnosis": {"code": seed, "name": str(titles.get(seed, seed))},
           "related_diagnoses": [{"code": r.icd_code, "name": str(titles.get(r.icd_code, r.icd_code)),
                                  "similarity": round(float(r.sim), 3)} for r in top.itertuples() if r.icd_code != seed],
           "clinical_evidence": {}}
    for r in top.itertuples():
        e = ev[ev["icd_code"] == r.icd_code].sort_values("prevalence", ascending=False).head(config.PROMPT_TOP_LABS)
        ctx["clinical_evidence"][r.icd_code] = {
            "diagnosis": str(titles.get(r.icd_code, r.icd_code)), "patients": int(r.n_patients),
            "labs": [{"test": str(x.lab), "patients_abnormal": int(x.n_abnormal),
                      "prevalence_abnormal": round(float(x.prevalence), 3), "avg_value": round(float(x.mean), 2),
                      "range": f"{x.vmin:.2f}-{x.vmax:.2f}"} for x in e.itertuples()]}
    return ctx
