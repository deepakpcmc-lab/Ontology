"""Algorithm 1 (steps 1-9): cohort, ICD-9 blocks, abnormality flags, patient-level GroupKFold, 43 tasks."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from . import config
from .common import read_mimic, normalize_icd, load_icd_blocks, map_to_blocks, set_seed


def abnormal_flag(df: pd.DataFrame) -> pd.Series:
    """Step 8: recorded abnormal flag OR value outside recorded reference range."""
    flag = df["flag"].astype(str).str.lower().eq("abnormal")
    lo, hi, v = df["ref_range_lower"], df["ref_range_upper"], df["valuenum"]
    return flag | (lo.notna() & (v < lo)) | (hi.notna() & (v > hi))


def stream_labs(hadm_ids: set, chunksize=2_000_000) -> pd.DataFrame:
    """Steps 6-7: numeric, valid, de-duplicated labs for cohort admissions, aggregated per (hadm_id, itemid)."""
    from .common import mimic_path
    use = ["hadm_id", "itemid", "charttime", "valuenum", "flag", "ref_range_lower", "ref_range_upper"]
    parts = []
    for ch in pd.read_csv(mimic_path("labevents"), usecols=use, chunksize=chunksize):
        ch = ch[ch["hadm_id"].isin(hadm_ids) & ch["valuenum"].notna() & np.isfinite(ch["valuenum"])]
        if ch.empty:
            continue
        ch = ch.drop_duplicates(["hadm_id", "itemid", "charttime", "valuenum"])
        ch["abn"] = abnormal_flag(ch)
        parts.append(ch[["hadm_id", "itemid", "valuenum", "abn"]])
    labs = pd.concat(parts, ignore_index=True)
    g = labs.groupby(["hadm_id", "itemid"])
    agg = g.agg(n=("valuenum", "size"), mean=("valuenum", "mean"), abnormal_any=("abn", "max")).reset_index()
    agg["hadm_id"] = agg["hadm_id"].astype(int)
    return agg


def build_cohort(max_patients=None, seed=config.SEED, cohort_hadm_file=None, blocks_path=None):
    rng = set_seed(seed)
    blocks = load_icd_blocks(blocks_path)
    pat = read_mimic("patients", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    adm = read_mimic("admissions", usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
    dx = read_mimic("diagnoses_icd")
    ttl = read_mimic("d_icd_diagnoses")

    # Step 2: ICD-9 only, standardise codes
    dx = dx[dx["icd_version"] == 9].copy()
    dx["icd_code"] = dx["icd_code"].map(normalize_icd)
    ttl = ttl[ttl["icd_version"] == 9].copy()
    ttl["icd_code"] = ttl["icd_code"].map(normalize_icd)
    # Steps 3-4: join, drop missing ids and duplicate (hadm_id, icd_code)
    dx = dx.dropna(subset=["subject_id", "hadm_id"]).drop_duplicates(["hadm_id", "icd_code"])
    a = adm.merge(pat, on="subject_id", how="inner")
    a["age"] = a["anchor_age"] + (a["admittime"].dt.year - a["anchor_year"])
    a = a[a["age"] >= 18]                                   # inclusion: adults
    a = a[a["hadm_id"].isin(dx["hadm_id"])]                 # complete diagnosis records
    if cohort_hadm_file:                                    # reuse the ORIGINAL cohort -> numbers do not drift
        keep = set(pd.read_csv(cohort_hadm_file)["hadm_id"].astype(int))
        a = a[a["hadm_id"].isin(keep)]
    elif max_patients:
        subj = np.sort(a["subject_id"].unique())
        pick = set(rng.choice(subj, size=min(max_patients, len(subj)), replace=False))
        a = a[a["subject_id"].isin(pick)]

    labs = stream_labs(set(a["hadm_id"]))
    a = a[a["hadm_id"].isin(labs["hadm_id"])]               # >=1 lab per admission
    labs = labs[labs["hadm_id"].isin(a["hadm_id"])]
    dx = dx[dx["hadm_id"].isin(a["hadm_id"])]
    dx["block_id"] = dx["icd_code"].map(map_to_blocks(dx["icd_code"].unique(), blocks))
    titles = ttl.drop_duplicates("icd_code").set_index("icd_code")["long_title"]
    return a[["subject_id", "hadm_id", "gender", "age"]].reset_index(drop=True), \
           dx[["subject_id", "hadm_id", "icd_code", "block_id"]].reset_index(drop=True), labs, titles, blocks


def make_folds(adm: pd.DataFrame, k=config.K_FOLDS, seed=config.SEED) -> pd.DataFrame:
    """Step 9: patient-level GroupKFold on subject_id (rows shuffled by seed so ties are not order-dependent)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(adm))
    shuffled = adm.iloc[order].reset_index(drop=True)
    fold = np.full(len(shuffled), -1)
    for f, (_, te) in enumerate(GroupKFold(n_splits=k).split(shuffled, groups=shuffled["subject_id"])):
        fold[te] = f
    shuffled["fold"] = fold
    out = shuffled.groupby("subject_id")["fold"].first().reset_index()
    assert shuffled.groupby("subject_id")["fold"].nunique().max() == 1, "patient split across folds"
    return out


def resolve_seed_code(code: str, dx: pd.DataFrame) -> str:
    """'401' is a category prefix, not a billable code: fall back to the most frequent code with that prefix."""
    counts = dx.groupby("icd_code")["hadm_id"].nunique()
    if code in counts.index:
        return code
    cand = counts[counts.index.str.startswith(code)]
    if cand.empty:
        raise ValueError(f"No ICD-9 code matches task seed {code}")
    return cand.idxmax()


def select_tasks(dx, titles, n_tasks=config.N_TASKS, min_support=config.MIN_TASK_SUPPORT, seed=config.SEED):
    """4 primary tasks + (n_tasks-4) random tasks, at most one per remaining ICDBlock (stratified over blocks)."""
    rng = np.random.default_rng(seed)
    tasks, used_blocks = [], set()
    for code, name in config.PRIMARY_TASKS.items():
        seed_code = resolve_seed_code(code, dx)
        blk = dx.loc[dx["icd_code"] == seed_code, "block_id"].iloc[0]
        tasks.append(dict(task_id=code, name=name, seed_code=seed_code, block_id=blk, primary=True))
        used_blocks.add(blk)
    blk_support = dx.dropna(subset=["block_id"]).groupby("block_id")["hadm_id"].nunique()
    eligible = sorted(b for b, n in blk_support.items() if n >= min_support and b not in used_blocks)
    need = n_tasks - len(tasks)
    if len(eligible) < need:
        raise ValueError(f"Only {len(eligible)} eligible blocks (<{need}); lower MIN_TASK_SUPPORT or pass --n-tasks")
    for blk in rng.choice(eligible, size=need, replace=False):
        codes = dx[dx["block_id"] == blk].groupby("icd_code")["hadm_id"].nunique()
        codes = sorted(codes[codes >= max(20, min_support // 10)].index) or sorted(codes.index)
        sc = str(rng.choice(codes))
        tasks.append(dict(task_id=sc, name=str(titles.get(sc, sc)), seed_code=sc, block_id=blk, primary=False))
    return tasks


def label_vector(task: dict, dx: pd.DataFrame, hadm_ids: np.ndarray) -> np.ndarray:
    """y=1 if ANY code in the seed's ICDBlock occurs in the admission (Section 4.1)."""
    pos = set(dx.loc[dx["block_id"] == task["block_id"], "hadm_id"])
    return np.fromiter((h in pos for h in hadm_ids), dtype=np.int8, count=len(hadm_ids))


# ---------------- persisted cohort I/O ----------------
def cohort_dir():
    d = config.OUT / "cohort"; d.mkdir(parents=True, exist_ok=True); return d


def load_cohort():
    d = cohort_dir()
    rd = lambda n, **k: pd.read_csv(d / n, **k)
    adm = rd("admissions.csv.gz"); dx = rd("diagnoses.csv.gz", dtype={"icd_code": str})
    labs = rd("labs.csv.gz"); folds = rd("folds.csv")
    titles = rd("icd_titles.csv.gz", dtype={"icd_code": str}).set_index("icd_code")["long_title"]
    labitems = rd("labitems.csv.gz").set_index("itemid")["label"]
    tasks = json.loads((d / "tasks.json").read_text())
    return adm.merge(folds, on="subject_id"), dx, labs, titles, labitems, tasks
