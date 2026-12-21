"""DeLong AUC variance / paired test, cluster bootstrap, Wilson interval, Cohen's kappa."""
from __future__ import annotations
import numpy as np
from scipy import stats as sps
from sklearn.metrics import cohen_kappa_score, roc_auc_score


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]: k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, scores):
    """Fast DeLong (Sun & Xu 2014). scores: (n_models, n). Returns aucs (m,), covariance (m,m)."""
    y = np.asarray(y).astype(bool); S = np.atleast_2d(scores)
    pos, neg = S[:, y], S[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(p) for p in pos]); ty = np.array([_midrank(q) for q in neg])
    tz = np.array([_midrank(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_ci(y, s, level=0.95):
    a, c = delong(y, np.asarray(s)[None, :])
    se = float(np.sqrt(c[0, 0])); z = sps.norm.ppf(0.5 + level / 2)
    return float(a[0]), float(max(0, a[0] - z * se)), float(min(1, a[0] + z * se))


def delong_paired_test(y, s1, s2):
    a, c = delong(y, np.vstack([s1, s2]))
    var = c[0, 0] + c[1, 1] - 2 * c[0, 1]
    if var <= 0: return float(a[0] - a[1]), 1.0
    z = (a[0] - a[1]) / np.sqrt(var)
    return float(a[0] - a[1]), float(2 * sps.norm.sf(abs(z)))


def cluster_bootstrap_macro(df, group_cols, score_col, n_boot=1000, seed=0, level=0.95):
    """Macro AUC (mean over (fold,task) groups) with a patient-level cluster bootstrap CI.
    df needs: subject_id, y, <score_col>, plus group_cols."""
    rng = np.random.default_rng(seed)
    subj = df["subject_id"].unique()
    by_subj = {s: g for s, g in df.groupby("subject_id")}
    def macro(frame):
        aucs = [roc_auc_score(g["y"], g[score_col]) for _, g in frame.groupby(group_cols)
                if g["y"].nunique() == 2 and g[score_col].notna().all()]
        return float(np.mean(aucs)) if aucs else np.nan
    point = macro(df); boots = []
    import pandas as pd
    for _ in range(n_boot):
        pick = rng.choice(subj, size=len(subj), replace=True)
        boots.append(macro(pd.concat([by_subj[s] for s in pick], ignore_index=True)))
    lo, hi = np.nanpercentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return point, float(lo), float(hi)


def wilson(k, n, level=0.95):
    if n == 0: return (np.nan, np.nan, np.nan)
    z = sps.norm.ppf(0.5 + level / 2); p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(p), float(centre - half), float(centre + half)


def kappa(r1, r2):
    return float(cohen_kappa_score(r1, r2))
