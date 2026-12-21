"""Admission-level scoring. IMPORTANT: Eq. 4 in the manuscript, y(a,d)=alpha*s_evidence(d)+(1-alpha)*s_LLM(d),
has no admission index, so every admission in a task would get the same score and AUC would be exactly 0.5.
Here both terms are made admission-specific (s_adm and a per-admission LLM confidence). See README."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from .embeddings import l2


def lab_matrices(labs: pd.DataFrame, hadm_ids, item_ids):
    """Sparse abnormal / measured matrices and a dense matrix of per-admission mean values (NaN if not measured)."""
    hrow = pd.Series(np.arange(len(hadm_ids)), index=hadm_ids)
    icol = pd.Series(np.arange(len(item_ids)), index=item_ids)
    l = labs[labs["hadm_id"].isin(hrow.index) & labs["itemid"].isin(icol.index)]
    r, c = hrow[l["hadm_id"]].values, icol[l["itemid"]].values
    shape = (len(hadm_ids), len(item_ids))
    A = sparse.csr_matrix((l["abnormal_any"].astype(float).values, (r, c)), shape=shape)
    Ms = sparse.csr_matrix((np.ones(len(l)), (r, c)), shape=shape)
    V = np.full(shape, np.nan); V[r, c] = l["mean"].values
    return A, Ms, V


def minmax(x):
    x = np.asarray(x, float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def admission_evidence_score(A, item_ids, ev: pd.DataFrame) -> np.ndarray:
    """s_adm(a,d) = sum_r w(d'_r) * prevalence_r * 1[a abnormal on lab_r] / sum_r w(d'_r) * prevalence_r  in [0,1]."""
    if ev.empty:
        return np.zeros(A.shape[0])
    x = (ev["w"].fillna(0) * ev["prevalence"]).groupby(ev["itemid"]).sum()
    vec = np.zeros(len(item_ids)); idx = pd.Series(np.arange(len(item_ids)), index=item_ids)
    ok = x.index.isin(idx.index)
    vec[idx[x.index[ok]].values] = x[ok].values
    tot = vec.sum()
    return (A @ vec) / tot if tot > 0 else np.zeros(A.shape[0])


def b1_logreg(Xdev, ydev, Xtest):
    if ydev.min() == ydev.max():
        return np.full(len(Xtest), float(ydev[0]))
    return LogisticRegression(max_iter=500).fit(Xdev, ydev).predict_proba(Xtest)[:, 1]


def b2_cosine(query_text_vec, Ms, lab_text_matrix):
    """Cosine between the query text embedding and the mean text embedding of the labs measured in the admission."""
    cnt = np.asarray(Ms.sum(1)).ravel(); cnt[cnt == 0] = 1
    mean = (Ms @ lab_text_matrix) / cnt[:, None]
    return l2(mean) @ l2(query_text_vec[None, :])[0]


def admission_summary(hadm_id, labs_by_hadm, labitems, cap=30):
    g = labs_by_hadm.get(hadm_id)
    if g is None:
        return {"n_labs_measured": 0, "abnormal_labs": []}
    ab = g[g["abnormal_any"].astype(bool)].sort_values("itemid").head(cap)
    return {"n_labs_measured": int(len(g)),
            "abnormal_labs": [{"test": str(labitems.get(r.itemid, r.itemid)), "mean_value": round(float(r.mean), 2)}
                              for r in ab.itertuples()]}


def hybrid_score(s_adm, s_llm, alpha):
    """Eq. 4 with both terms min-max normalised across the evaluation batch (one task of one fold)."""
    s_llm = np.where(np.isnan(s_llm), np.nanmedian(s_llm) if np.isfinite(s_llm).any() else 0.5, s_llm)
    return alpha * minmax(s_adm) + (1 - alpha) * minmax(s_llm)
