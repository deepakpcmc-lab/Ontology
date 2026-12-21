"""I/O, ICD-9 handling and result provenance."""
from __future__ import annotations
import datetime as dt, hashlib, json, platform, sys
from pathlib import Path
import numpy as np, pandas as pd
from . import config


def set_seed(seed: int = config.SEED):
    np.random.seed(seed)
    return np.random.default_rng(seed)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_icd(code) -> str:
    """Strip whitespace, remove decimal point (Algorithm 1, step 2)."""
    return str(code).strip().replace(".", "").upper()


def mimic_path(name: str) -> Path:
    for suffix in (".csv.gz", ".csv"):
        p = config.MIMIC_DIR / "hosp" / f"{name}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{name}.csv(.gz) not found under {config.MIMIC_DIR / 'hosp'} (set MIMIC_DIR)")


def read_mimic(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(mimic_path(name), **kw)


# ---------------- ICD-9 blocks ----------------
def _cat_key(code: str):
    c = normalize_icd(code)
    if c.startswith("V"):
        letter, digits = "V", c[1:3]
    elif c.startswith("E"):
        letter, digits = "E", c[1:4]
    else:
        letter, digits = "", c[:3]
    try:
        return letter, int(digits)
    except ValueError:
        return None


def load_icd_blocks(path=None) -> list[tuple]:
    """CSV columns: block_id,name,start,end  (start/end are 3-char categories, e.g. 480,488,V01,E800)."""
    path = Path(path or config.ICD9_BLOCKS_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Supply the ICD-9 block table used in the paper (185 blocks); "
            "see resources/icd9_blocks.FORMAT_EXAMPLE.csv for the format. It is NOT guessed here.")
    df = pd.read_csv(path, dtype=str)
    out = []
    for r in df.itertuples():
        ks, ke = _cat_key(r.start), _cat_key(r.end)
        out.append((ks[0], ks[1], ke[1], r.block_id, r.name))
    return out


def map_to_blocks(codes, blocks) -> dict[str, str | None]:
    res = {}
    for c in pd.unique(pd.Series(list(codes)).astype(str)):
        k = _cat_key(c)
        res[c] = None
        if k is None:
            continue
        for letter, lo, hi, bid, _ in blocks:
            if letter == k[0] and lo <= k[1] <= hi:
                res[c] = bid
                break
    return res


# ---------------- results with provenance ----------------
def results_dir() -> Path:
    d = config.OUT / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_result(name: str, payload: dict, *, mock: bool = False, inputs: list | None = None) -> Path:
    import sklearn
    meta = {
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "script": Path(sys.argv[0]).name, "argv": sys.argv[1:],
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "seed": config.SEED, "mock_or_smoke_output": bool(mock),
        "input_sha256": {str(p): sha256_file(p) for p in (inputs or []) if Path(p).exists()},
    }
    p = results_dir() / f"{name}.json"
    p.write_text(json.dumps({"_provenance": meta, **payload}, indent=2, default=_jsonable))
    print(f"[result] {p}" + ("   (MOCK/SMOKE - not a real result)" if mock else ""))
    return p


def _jsonable(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)
