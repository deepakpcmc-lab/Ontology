"""Evidence aggregation (Stage 3-4): patient prevalence of abnormal labs per diagnosis, from the DEV partition only."""
from __future__ import annotations
import numpy as np, pandas as pd
from . import config


class PandasEvidence:
    """Reference implementation. Neo4jEvidence below issues the equivalent Cypher."""
    def __init__(self, dx_dev: pd.DataFrame, labs_dev: pd.DataFrame, labitems: pd.Series):
        self.dx, self.labs, self.labitems = dx_dev, labs_dev, labitems
        self.patients_per_dx = dx_dev.groupby("icd_code")["subject_id"].nunique()
        self.adm_per_dx = dx_dev.groupby("icd_code")["hadm_id"].nunique()

    def lab_evidence(self, codes) -> pd.DataFrame:
        d = self.dx[self.dx["icd_code"].isin(codes)][["hadm_id", "icd_code"]]
        m = d.merge(self.labs, on="hadm_id")
        g = m.groupby(["icd_code", "itemid"])
        ev = g.agg(n_tested=("hadm_id", "size"), n_abnormal=("abnormal_any", "sum"),
                   mean=("mean", "mean"), std=("mean", "std"), vmin=("mean", "min"), vmax=("mean", "max"),
                   p5=("mean", lambda s: s.quantile(.05)), p95=("mean", lambda s: s.quantile(.95))).reset_index()
        ev["n_adm_dx"] = ev["icd_code"].map(self.adm_per_dx)
        ev["prevalence"] = ev["n_abnormal"] / ev["n_adm_dx"]            # "% of cases" (Tables 8-9)
        ev["lab"] = ev["itemid"].map(self.labitems)
        return ev[ev["n_abnormal"] >= config.MIN_EVIDENCE_PATIENTS].reset_index(drop=True)


class Neo4jEvidence:
    """Equivalent Cypher over the fold graph written by scripts/03_build_kg_neo4j.py (UNTESTED in the build sandbox)."""
    CYPHER = """
    MATCH (d:Diagnosis)<-[:HAS_DIAGNOSIS]-(a:Admission)-[r:HAS_LAB]->(t:LabTest)
    WHERE d.code IN $codes
    WITH d, t, COUNT(DISTINCT a) AS n_tested,
         COUNT(DISTINCT CASE WHEN r.abnormal THEN a END) AS n_abnormal,
         AVG(r.mean) AS mean, STDEV(r.mean) AS std, MIN(r.mean) AS vmin, MAX(r.mean) AS vmax,
         percentileCont(r.mean, 0.05) AS p5, percentileCont(r.mean, 0.95) AS p95
    RETURN d.code AS icd_code, t.itemid AS itemid, t.name AS lab, n_tested, n_abnormal,
           mean, std, vmin, vmax, p5, p95
    """
    def __init__(self, driver, n_adm_per_dx: pd.Series, patients_per_dx: pd.Series):
        self.driver, self.adm_per_dx, self.patients_per_dx = driver, n_adm_per_dx, patients_per_dx

    def lab_evidence(self, codes) -> pd.DataFrame:
        with self.driver.session() as s:
            ev = pd.DataFrame(s.run(self.CYPHER, codes=list(codes)).data())
        ev["n_adm_dx"] = ev["icd_code"].map(self.adm_per_dx)
        ev["prevalence"] = ev["n_abnormal"] / ev["n_adm_dx"]
        return ev[ev["n_abnormal"] >= config.MIN_EVIDENCE_PATIENTS].reset_index(drop=True)
