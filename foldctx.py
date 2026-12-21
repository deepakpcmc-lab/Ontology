"""Everything fitted on the DEV partition of one fold, plus the held-out test matrices. Shared by scripts 05/07/09."""
from __future__ import annotations
import numpy as np, pandas as pd
from . import config
from .cohort import load_cohort, label_vector
from .embeddings import EmbeddingStore
from .evidence import PandasEvidence
from .retrieval import retrieve
from .scoring import lab_matrices, admission_evidence_score


class FoldContext:
    def __init__(self, fold: int, kind: str = "hybrid", embeddings_path=None, backend="pandas", driver=None):
        self.f = fold
        self.adm, self.dx, self.labs, self.titles, self.labitems, self.tasks = load_cohort()
        self.dev = self.adm[self.adm["fold"] != fold].reset_index(drop=True)
        self.test = self.adm[self.adm["fold"] == fold].reset_index(drop=True)
        self.dxd = self.dx[self.dx["hadm_id"].isin(self.dev["hadm_id"])]
        self.labd = self.labs[self.labs["hadm_id"].isin(self.dev["hadm_id"])]
        self.labt = self.labs[self.labs["hadm_id"].isin(self.test["hadm_id"])]
        path = embeddings_path or config.OUT / "embeddings" / f"fold{fold}.npz"
        self.store = EmbeddingStore.load(path)
        self.kind = kind
        self.pandas_ev = PandasEvidence(self.dxd, self.labd, self.labitems)
        if backend == "neo4j":
            from .evidence import Neo4jEvidence
            self.backend = Neo4jEvidence(driver, self.pandas_ev.adm_per_dx, self.pandas_ev.patients_per_dx)
            self.backend.patients_per_dx = self.pandas_ev.patients_per_dx
        else:
            self.backend = self.pandas_ev
        self.block_of = self.dx.drop_duplicates("icd_code").set_index("icd_code")["block_id"].to_dict()
        self.valid_labs = set(self.labitems.index)
        self.item_ids = np.array(sorted(self.labd["itemid"].unique()))
        self.A_te, self.Ms_te, _ = lab_matrices(self.labt, self.test["hadm_id"].values, self.item_ids)
        topk = self.labd.groupby("itemid").size().nlargest(200).index.values
        _, _, Vdev = lab_matrices(self.labd, self.dev["hadm_id"].values, topk)
        _, _, Vte = lab_matrices(self.labt, self.test["hadm_id"].values, topk)
        mu, sd = np.nanmean(Vdev, 0), np.nanstd(Vdev, 0)
        sd = np.where((sd == 0) | np.isnan(sd), 1.0, sd)          # mu/sigma from DEV only
        self.Xdev, self.Xte = np.nan_to_num((Vdev - mu) / sd), np.nan_to_num((Vte - mu) / sd)
        lt = pd.DataFrame(self.store.lab_text, index=self.store.lab_ids).reindex(self.item_ids).fillna(0)
        self.lab_text = lt.values
        self.labs_by_hadm = {h: g for h, g in self.labt.groupby("hadm_id")}
        self.y_dev = {t["task_id"]: label_vector(t, self.dx, self.dev["hadm_id"].values) for t in self.tasks}
        self.y_te = {t["task_id"]: label_vector(t, self.dx, self.test["hadm_id"].values) for t in self.tasks}

    def usable(self, task) -> bool:
        return task["seed_code"] in self.store.idx and task["seed_code"] in self.pandas_ev.patients_per_dx.index

    def run_task(self, task, *, threshold=config.SIM_THRESHOLD, ontology=True, kind=None):
        ret = retrieve(task["seed_code"], self.backend, self.store, self.titles, self.block_of, self.valid_labs,
                       kind=kind or self.kind, threshold=threshold, ontology=ontology)
        s_adm = admission_evidence_score(self.A_te, self.item_ids, ret.evidence)
        return ret, s_adm
