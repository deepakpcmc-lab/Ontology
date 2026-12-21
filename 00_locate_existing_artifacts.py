#!/usr/bin/env python
"""Find where your earlier KG-RAG code/results live. Ranks folders by how many project-specific files they hold.
Usage: python 00_locate_existing_artifacts.py [ROOT ...]   (default: your home folder)"""
import csv, sys, time
from collections import defaultdict
from pathlib import Path

KEYWORDS = ["claude-3-5-sonnet", "GroupKFold", "roc_auc_score", "embedding_hybrid", "node2vec", "Node2Vec",
            "MIMIC", "mimiciv", "neo4j", "n10s", "all-MiniLM-L6-v2", "KG-RAG", "icd_code", "hadm_id"]
EXT = {".py", ".ipynb", ".cypher", ".json", ".csv", ".txt", ".md", ".docx", ".log"}
SKIP = {".git", "node_modules", "site-packages", "__pycache__", ".venv", "venv", "AppData", "Library", "$RECYCLE.BIN"}
MAX_BYTES = 2_000_000


def main(roots):
    hits = defaultdict(lambda: {"files": 0, "kw": 0, "latest": 0.0, "examples": []})
    for root in roots:
        for p in Path(root).expanduser().rglob("*"):
            if any(part in SKIP for part in p.parts) or not p.is_file() or p.suffix.lower() not in EXT:
                continue
            try:
                st = p.stat()
                name_hit = any(k.lower() in p.name.lower() for k in ("kg", "rag", "mimic", "ontolog", "neo4j", "claude"))
                body_hit = 0
                if st.st_size <= MAX_BYTES and p.suffix.lower() != ".docx":
                    txt = p.read_text(errors="ignore")
                    body_hit = sum(k in txt for k in KEYWORDS)
                if name_hit or body_hit >= 2:
                    h = hits[str(p.parent)]
                    h["files"] += 1; h["kw"] += body_hit + (1 if name_hit else 0)
                    h["latest"] = max(h["latest"], st.st_mtime)
                    if len(h["examples"]) < 4: h["examples"].append(p.name)
            except (OSError, UnicodeError):
                continue
    rows = sorted(hits.items(), key=lambda kv: (-kv[1]["kw"], -kv[1]["latest"]))[:40]
    with open("locate_report.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["folder", "matching_files", "keyword_score", "last_modified", "examples"])
        for d, h in rows:
            w.writerow([d, h["files"], h["kw"], time.strftime("%Y-%m-%d %H:%M", time.localtime(h["latest"])), "; ".join(h["examples"])])
            print(f"{h['kw']:>4}  {h['files']:>3} files  {time.strftime('%Y-%m-%d', time.localtime(h['latest']))}  {d}")
    print("\nFull list: locate_report.csv. Look for folders holding results CSV/JSON next to the scripts that wrote them.")


if __name__ == "__main__":
    main(sys.argv[1:] or [Path.home()])
