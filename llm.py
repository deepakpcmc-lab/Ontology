"""Stage 5: Claude reasoning with a response cache so reruns are bit-identical and never re-billed."""
from __future__ import annotations
import hashlib, json, re, time
from pathlib import Path
import numpy as np
from . import config

# RECONSTRUCTED from Section 3.6.2 -- the manuscript's Appendix A (verbatim prompt) was not in the uploaded file.
# Paste your original prompt here and keep it byte-for-byte: the cache key includes it.
# NOTE: the development AUC is deliberately NOT passed to the model (would make the score circular).
SYSTEM_PROMPT = """You are an expert clinical AI with access to MIMIC-IV patient-population evidence.
Rules:
1. Analyse the query using ONLY the evidence provided in the JSON input.
2. Never fabricate or hallucinate data.
3. Cite specific findings with patient counts.
4. Always attribute data to MIMIC-IV.
5. Include a confidence level and limitations; flag uncertainty.
Respond with ONE JSON object and nothing else, with keys:
"clinical_assessment" (string), "lab_abnormalities" (list), "related_conditions" (list),
"recommended_actions" (list), "limitations" (string), and
"confidence_level" (float in [0,1]) = your probability that the given admission belongs to the queried
diagnosis category, judged only from the provided evidence and the admission's abnormal laboratory results."""


def user_message(context: dict, admission: dict, task_name: str) -> str:
    return json.dumps({"query": f"Does this admission have a diagnosis in the category of: {task_name}?",
                       **context, "admission": admission}, sort_keys=True)


def cache_key(model, system, user, temperature) -> str:
    return hashlib.sha256(json.dumps([model, system, user, temperature]).encode()).hexdigest()


class Cache:
    def __init__(self, path: Path):
        self.path, self.d = Path(path), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line); self.d[r["key"]] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, k): return self.d.get(k)

    def put(self, rec):
        self.d[rec["key"]] = rec
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def parse_confidence(text: str):
    try:
        v = float(json.loads(text)["confidence_level"])
    except Exception:
        m = re.search(r'"confidence_level"\s*:\s*([0-9]*\.?[0-9]+)', text)
        if not m:
            return None
        v = float(m.group(1))
    return float(np.clip(v, 0.0, 1.0))


class Claude:
    def __init__(self, model=config.LLM_MODEL, mock=False, cache_dir=None):
        self.model, self.mock = model, mock
        name = ("MOCK_" if mock else "") + re.sub(r"[^A-Za-z0-9_.-]", "_", model)
        self.cache = Cache(Path(cache_dir or config.OUT / "llm_cache") / f"{name}.jsonl")
        self.client = None
        if not mock:
            import anthropic
            self.client = anthropic.Anthropic()

    def score(self, user: str, meta: dict | None = None):
        key = cache_key(self.model, SYSTEM_PROMPT, user, config.LLM_TEMPERATURE)
        hit = self.cache.get(key)
        if hit:
            return hit["confidence"], hit["latency_s"], True
        t0 = time.perf_counter()
        if self.mock:   # deterministic pseudo-output; NEVER a result
            text = json.dumps({"confidence_level": int(key[:8], 16) / 0xFFFFFFFF})
        else:
            r = self.client.messages.create(model=self.model, max_tokens=config.LLM_MAX_TOKENS,
                                            temperature=config.LLM_TEMPERATURE, system=SYSTEM_PROMPT,
                                            messages=[{"role": "user", "content": user}])
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        lat = time.perf_counter() - t0
        rec = {"key": key, "model": self.model, "mock": self.mock, "meta": meta or {}, "user": user, "raw": text,
               "confidence": parse_confidence(text), "latency_s": lat}
        self.cache.put(rec)
        return rec["confidence"], lat, False

    def time_call(self, user: str) -> float:
        """Uncached wall-clock latency of one reasoning call (for the latency benchmark). Mock returns 0.0."""
        if self.mock:
            return 0.0
        t0 = time.perf_counter()
        self.client.messages.create(model=self.model, max_tokens=config.LLM_MAX_TOKENS, temperature=config.LLM_TEMPERATURE,
                                    system=SYSTEM_PROMPT, messages=[{"role": "user", "content": user}])
        return time.perf_counter() - t0
