#!/usr/bin/env python
"""Load the DEV-partition knowledge graph G^(f) into Neo4j (Algorithm 1, steps 10-12). Untested in the build sandbox.
Wipes the database first: run it once per fold, right before 04 (--graph-backend gds) and 05 (--backend neo4j)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neo4j import GraphDatabase
from kgrag import config
from kgrag.cohort import load_cohort

ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); a = ap.parse_args()
adm, dx, labs, titles, labitems, tasks = load_cohort()
dev = adm[adm["fold"] != a.fold]
dxd, labd = dx[dx["hadm_id"].isin(dev["hadm_id"])], labs[labs["hadm_id"].isin(dev["hadm_id"])]
drv = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))


def batches(df, n=20000):
    for i in range(0, len(df), n):
        yield df.iloc[i:i + n].to_dict("records")


with drv.session() as s:
    s.run("MATCH (n) DETACH DELETE n")
    for lbl in ("Admission", "Diagnosis", "LabTest", "ICDBlock"):
        s.run(f"CREATE CONSTRAINT {lbl.lower()}_key IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.key IS UNIQUE")
    for b in batches(dev[["hadm_id", "subject_id"]]):
        s.run("UNWIND $r AS r MERGE (a:Admission {key:'adm:'+toString(r.hadm_id)}) "
              "SET a.hadm_id=r.hadm_id, a.subject_id=r.subject_id", r=b)
    d = dxd.drop_duplicates("icd_code").assign(title=lambda x: x["icd_code"].map(titles).fillna(""))
    for b in batches(d[["icd_code", "title", "block_id"]].fillna("")):
        s.run("UNWIND $r AS r MERGE (d:Diagnosis {key:'dx:'+r.icd_code}) SET d.code=r.icd_code, d.title=r.title "
              "WITH d, r WHERE r.block_id <> '' MERGE (k:ICDBlock {key:'blk:'+r.block_id}) SET k.block_id=r.block_id "
              "MERGE (d)-[:BELONGS_TO]->(k)", r=b)
    for b in batches(labitems.reset_index().rename(columns={"label": "name"})):
        s.run("UNWIND $r AS r MERGE (t:LabTest {key:'lab:'+toString(r.itemid)}) SET t.itemid=r.itemid, t.name=r.name", r=b)
    for b in batches(dxd[["hadm_id", "icd_code"]]):
        s.run("UNWIND $r AS r MATCH (a:Admission {key:'adm:'+toString(r.hadm_id)}), (d:Diagnosis {key:'dx:'+r.icd_code}) "
              "MERGE (a)-[:HAS_DIAGNOSIS]->(d)", r=b)
    for b in batches(labd[["hadm_id", "itemid", "mean", "abnormal_any"]]):
        s.run("UNWIND $r AS r MATCH (a:Admission {key:'adm:'+toString(r.hadm_id)}), (t:LabTest {key:'lab:'+toString(r.itemid)}) "
              "MERGE (a)-[x:HAS_LAB]->(t) SET x.mean=r.mean, x.abnormal=(r.abnormal_any = true OR r.abnormal_any = 'True')", r=b)
print(f"Fold {a.fold}: loaded {len(dev)} dev admissions into Neo4j.")
