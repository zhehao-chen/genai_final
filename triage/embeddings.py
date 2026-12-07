"""BGE embeddings through Ollama (same model as L5 / HW5), with an on-disk cache.

Training, evaluation, retrieval and the app all call embed_texts(), so the input
transformation at inference time is identical to the one used in training.
"""
import hashlib
import pickle
import threading

import numpy as np
import ollama

from .config import CACHE_DIR, EMBEDDING_MODEL

BATCH_SIZE = 64
_CACHE_FILE = CACHE_DIR / "embeddings.pkl"
_cache = None
_lock = threading.Lock()   # the agent experiment embeds from several threads


def _key(text, model):
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()


def _load_cache():
    global _cache
    if _cache is None:
        _cache = pickle.loads(_CACHE_FILE.read_bytes()) if _CACHE_FILE.exists() else {}
    return _cache


def embed_texts(texts, model=EMBEDDING_MODEL):
    """Return an (n, d) float32 array of L2-normalized embeddings."""
    with _lock:
        cache = _load_cache()
        missing = list(dict.fromkeys(t for t in texts if _key(t, model) not in cache))
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start:start + BATCH_SIZE]
            for text, vector in zip(batch, ollama.embed(model=model, input=batch)["embeddings"]):
                cache[_key(text, model)] = np.asarray(vector, dtype=np.float32)
        if missing:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _CACHE_FILE.write_bytes(pickle.dumps(cache))
        matrix = np.stack([cache[_key(t, model)] for t in texts]).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    return matrix
