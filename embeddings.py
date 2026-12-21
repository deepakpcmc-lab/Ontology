"""Three-tier embeddings (Section 3.4): Node2Vec (128d) + SBERT (384d) -> hybrid (Eq. 1)."""
from __future__ import annotations
import hashlib
import numpy as np, pandas as pd
from . import config


def l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def text_embeddings(texts: list[str], backend="sbert") -> np.ndarray:
    """backend='sbert' is the paper's model. backend='hash' is a deterministic stand-in used ONLY for smoke tests."""
    if backend == "sbert":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(config.SBERT_MODEL)
        return l2(np.asarray(m.encode(texts, batch_size=100, show_progress_bar=False, convert_to_numpy=True)))
    out = np.zeros((len(texts), config.TEXT_DIM))
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            out[i, int(hashlib.md5(t[j:j + 3].encode()).hexdigest(), 16) % config.TEXT_DIM] += 1
    return l2(out)


def node2vec_gensim(edges: pd.DataFrame, seed=config.SEED, **kw) -> dict[str, np.ndarray]:
    """Uniform random walks (p=q=1, GDS default) + skip-gram. Vectorised walks; edges has columns u,v (str keys)."""
    from gensim.models import Word2Vec
    p = {**config.N2V, **kw}
    keys = pd.Index(pd.unique(np.concatenate([edges["u"].values, edges["v"].values])))
    ui, vi = keys.get_indexer(edges["u"]), keys.get_indexer(edges["v"])
    src, dst = np.concatenate([ui, vi]), np.concatenate([vi, ui])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    indptr = np.zeros(len(keys) + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    indptr = np.cumsum(indptr)
    deg = np.diff(indptr)
    rng = np.random.default_rng(seed)
    cur = np.tile(np.arange(len(keys)), p["walks_per_node"])
    walks = np.empty((len(cur), p["walk_length"]), dtype=np.int32)
    walks[:, 0] = cur
    for s in range(1, p["walk_length"]):
        d = deg[cur]
        off = (rng.random(len(cur)) * np.maximum(d, 1)).astype(np.int64)
        cur = np.where(d > 0, dst[np.minimum(indptr[cur] + off, len(dst) - 1)], cur)
        walks[:, s] = cur
    sentences = [[str(t) for t in w] for w in walks]
    w2v = Word2Vec(sentences, vector_size=p["dim"], window=p["window"], min_count=0, sg=1, negative=5,
                   epochs=1, workers=1, seed=seed)
    return {keys[int(k)]: w2v.wv[k] for k in w2v.wv.index_to_key}


def node2vec_gds(driver, graph_name="kg_fold", seed=config.SEED, **kw) -> dict[str, np.ndarray]:
    """Neo4j GDS 2.6 Node2Vec with the paper's parameters (UNTESTED in the build sandbox)."""
    p = {**config.N2V, **kw}
    with driver.session() as s:
        s.run("CALL gds.graph.drop($g, false)", g=graph_name)
        s.run("CALL gds.graph.project($g, ['Admission','Diagnosis','LabTest','ICDBlock'], "
              "{HAS_DIAGNOSIS:{orientation:'UNDIRECTED'}, HAS_LAB:{orientation:'UNDIRECTED'}, "
              "BELONGS_TO:{orientation:'UNDIRECTED'}})", g=graph_name)
        rows = s.run("CALL gds.node2vec.stream($g, {embeddingDimension:$d, walkLength:$wl, walksPerNode:$wn, "
                     "windowSize:$w, randomSeed:$seed, concurrency:1}) YIELD nodeId, embedding "
                     "RETURN gds.util.asNode(nodeId).key AS key, embedding",
                     g=graph_name, d=p["dim"], wl=p["walk_length"], wn=p["walks_per_node"], w=p["window"], seed=seed).data()
    return {r["key"]: np.asarray(r["embedding"]) for r in rows}


def hybrid(n2v: np.ndarray | None, txt: np.ndarray) -> np.ndarray:
    """Eq. 1: 0.6*norm(pad(n2v)) + 0.4*norm(text). Missing node2vec vector (node unseen in dev graph) -> zeros."""
    if n2v is None:
        n2v = np.zeros((len(txt), config.N2V["dim"]))
    pad = np.zeros((len(txt), config.TEXT_DIM)); pad[:, :n2v.shape[1]] = l2(n2v)
    return config.W_NODE2VEC * pad + config.W_TEXT * l2(txt)


class EmbeddingStore:
    def __init__(self, codes, hybrid_m, n2v_m, text_m, lab_ids=None, lab_text=None):
        self.codes, self.H, self.N, self.T = list(codes), hybrid_m, n2v_m, text_m
        self.idx = {c: i for i, c in enumerate(self.codes)}
        self.lab_ids, self.lab_text = lab_ids, lab_text

    def save(self, path):
        np.savez_compressed(path, codes=np.array(self.codes), H=self.H, N=self.N, T=self.T,
                            lab_ids=self.lab_ids if self.lab_ids is not None else np.array([]),
                            lab_text=self.lab_text if self.lab_text is not None else np.zeros((0, config.TEXT_DIM)))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["codes"].tolist(), z["H"], z["N"], z["T"], z["lab_ids"], z["lab_text"])

    def matrix(self, kind="hybrid"):
        return {"hybrid": self.H, "n2v": l2(self.N), "text": self.T}[kind]
