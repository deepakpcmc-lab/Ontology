"""Central configuration. Defaults mirror the manuscript; change them only deliberately,
because every value here can move the reported numbers."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIMIC_DIR = Path(os.environ.get("MIMIC_DIR", ROOT / "data" / "mimiciv" / "3.1"))   # contains hosp/*.csv(.gz)
ICD9_BLOCKS_CSV = Path(os.environ.get("ICD9_BLOCKS_CSV", ROOT / "resources" / "icd9_blocks.csv"))
OUT = Path(os.environ.get("KGRAG_OUT", ROOT / "outputs"))

# --- evaluation design (Sections 4.1-4.3) ---
SEED = 42
K_FOLDS = 5
N_TASKS = 43
PRIMARY_TASKS = {"486": "Pneumonia", "25000": "Diabetes", "401": "Hypertension", "5723": "Portal hypertension"}
MIN_TASK_SUPPORT = 500          # min admissions with the task's ICDBlock label (not specified in paper)
ALPHA = 0.6                     # Eq. 4 weight
ALPHA_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]

# --- retrieval / embeddings (Sections 3.4-3.5) ---
SIM_THRESHOLD = 0.65
W_NODE2VEC, W_TEXT = 0.6, 0.4   # Eq. 1
N2V = dict(dim=128, walk_length=80, walks_per_node=10, window=10)
TEXT_DIM = 384
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_EVIDENCE_PATIENTS = 10      # min abnormal-patient count for an evidence row (not specified in paper)
PROMPT_TOP_DX, PROMPT_TOP_LABS = 5, 8   # context size passed to the LLM

# --- LLM (Section 3.6) ---
LLM_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")  # paper's model; may be retired
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1024

# --- Neo4j (optional backend) ---
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
