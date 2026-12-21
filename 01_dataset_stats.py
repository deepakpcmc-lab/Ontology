#!/usr/bin/env python
"""Table 1 / Table 2 counts computed from the RAW MIMIC-IV tables (not typed in)."""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag.common import mimic_path, read_mimic, write_result

ap = argparse.ArgumentParser(); ap.parse_args()
pat = read_mimic("patients", usecols=["subject_id"])
adm = read_mimic("admissions", usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
dx = read_mimic("diagnoses_icd", usecols=["hadm_id", "icd_code", "icd_version"])
n_labs, items = 0, set()
for ch in pd.read_csv(mimic_path("labevents"), usecols=["itemid", "valuenum"], chunksize=2_000_000):
    n_labs += len(ch); items.update(ch["itemid"].unique())
dx9 = dx[dx["icd_version"] == 9]
res = {"unique_patients": int(pat["subject_id"].nunique()), "hospital_admissions": int(adm["hadm_id"].nunique()),
       "admission_year_min": int(adm["admittime"].dt.year.min()), "admission_year_max": int(adm["admittime"].dt.year.max()),
       "laboratory_measurements_rows": int(n_labs), "unique_laboratory_tests": len(items),
       "unique_icd9_codes": int(dx9["icd_code"].nunique()),
       "diagnosis_admission_associations_icd9": int(len(dx9.drop_duplicates(["hadm_id", "icd_code"])))}
print(res)
write_result("table1_dataset_stats", res, inputs=[mimic_path(n) for n in ("patients", "admissions", "diagnoses_icd")])
