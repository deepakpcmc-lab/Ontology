#!/usr/bin/env python
"""Algorithm 1 steps 1-9. To keep numbers identical to an earlier run, pass that run's files:
   --cohort-file (csv with hadm_id), --folds-file (subject_id,fold), --tasks-file (tasks.json)."""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kgrag import config
from kgrag.cohort import build_cohort, make_folds, select_tasks, label_vector, cohort_dir
from kgrag.common import read_mimic, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--max-patients", type=int, default=None, help="seeded random subset of eligible patients")
ap.add_argument("--cohort-file"); ap.add_argument("--folds-file"); ap.add_argument("--tasks-file")
ap.add_argument("--blocks"); ap.add_argument("--n-tasks", type=int, default=config.N_TASKS)
ap.add_argument("--min-task-support", type=int, default=config.MIN_TASK_SUPPORT)
a = ap.parse_args()

adm, dx, labs, titles, blocks = build_cohort(a.max_patients, config.SEED, a.cohort_file, a.blocks)
folds = pd.read_csv(a.folds_file)[["subject_id", "fold"]] if a.folds_file else make_folds(adm)
adm_f = adm.merge(folds, on="subject_id")
assert len(adm_f) == len(adm), "folds file does not cover every cohort patient"
if a.tasks_file:
    tasks = json.loads(Path(a.tasks_file).read_text())
else:
    tasks = select_tasks(dx, titles, a.n_tasks, a.min_task_support)

d = cohort_dir()
labitems = read_mimic("d_labitems", usecols=["itemid", "label"])
labitems = labitems[labitems["itemid"].isin(labs["itemid"].unique())]
used_codes = dx["icd_code"].unique()
adm.to_csv(d / "admissions.csv.gz", index=False); dx.to_csv(d / "diagnoses.csv.gz", index=False)
labs.to_csv(d / "labs.csv.gz", index=False); folds.to_csv(d / "folds.csv", index=False)
labitems.to_csv(d / "labitems.csv.gz", index=False)
titles[titles.index.isin(used_codes)].rename("long_title").reset_index().to_csv(d / "icd_titles.csv.gz", index=False)
(d / "tasks.json").write_text(json.dumps(tasks, indent=2))

per_fold = adm_f.groupby("fold").agg(admissions=("hadm_id", "size"), patients=("subject_id", "nunique"))
prev = {t["task_id"]: float(label_vector(t, dx, adm["hadm_id"].values).mean()) for t in tasks}
res = {"admissions": int(len(adm)), "patients": int(adm["subject_id"].nunique()),
       "diagnosis_rows": int(len(dx)), "lab_admission_pairs": int(len(labs)),
       "per_fold": per_fold.reset_index().to_dict("records"), "n_tasks": len(tasks),
       "task_prevalence": prev, "tasks": tasks,
       "patient_level_split_verified": bool(adm_f.groupby("subject_id")["fold"].nunique().max() == 1)}
print({k: v for k, v in res.items() if k not in ("tasks", "task_prevalence", "per_fold")}); print(per_fold)
write_result("cohort_summary", res)
