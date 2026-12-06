"""Runbook index and retrieval (stage 4).

Offline:  python -m triage.retrieval  ->  models/runbook_index.faiss + models/runbook_chunks.json
          Markdown runbooks are split by heading (chunking adapted from HW5 rag_optimized.py),
          each chunk is embedded with the pretrained BGE model (L5) and stored with its
          runbook_id, direction (category) and original text. Only the triage classifier is
          trained on our labels: adding a runbook means rebuilding this index, not retraining.

Online:   BGE + FAISS search the WHOLE library with the raw incident description, so details
          such as "both versions fail" or "workers are idle" take part in the match. The
          classifier then adjusts the ranking with a soft weight:

              score(runbook) = max cosine(description, chunks of runbook)
                               + alpha * P(direction of runbook)   if top class prob >= min_confidence
                                 (otherwise no boost: plain similarity ranking)

          Runbooks of other directions stay in the candidate list, so one classification error
          does not remove the right runbook. alpha = 0 is plain BGE RAG (system B); alpha > 0
          is classifier-guided RAG (system C). triage/evaluate_retrieval.py picks alpha on
          validation and writes it to models/retrieval.json.
"""
import hashlib
import json
import re
from dataclasses import dataclass

import faiss
import numpy as np

from .config import EMBEDDING_MODEL, LABELS, RERANK_MIN_CONFIDENCE, MODEL_DIR, RUNBOOK_CATEGORY, RUNBOOK_DIR
from .embeddings import embed_texts

CHUNK_SIZE = 700        # characters; every runbook section fits in one chunk
TOP_K = 3
INDEX_FILE = MODEL_DIR / "runbook_index.faiss"
CHUNKS_FILE = MODEL_DIR / "runbook_chunks.json"
RETRIEVAL_CONFIG = MODEL_DIR / "retrieval.json"


# ---------------------------------------------------------------------------
# Chunking (from HW5 rag_optimized.py)
# ---------------------------------------------------------------------------
def split_sentences(text, chunk_size):
    """Group whole sentences into chunks of about chunk_size characters."""
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if current and len(current) + 1 + len(sentence) > chunk_size:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def split_markdown(text, chunk_size=CHUNK_SIZE):
    """One chunk per heading section, prefixed with its headings for context.
    Returns (section, chunk_text) pairs so that answers can cite the section."""
    chunks, body = [], []
    title = section = ""

    def flush():
        content = " ".join(" ".join(body).split())
        body.clear()
        if not content:
            return
        label = " > ".join(h for h in (title, section) if h)
        for piece in split_sentences(content, chunk_size):
            chunks.append((section, f"{label}: {piece}" if label else piece))

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)", line)
        if not match:
            body.append(line)
            continue
        flush()
        if len(match.group(1)) == 1:
            title, section = match.group(2).strip(), ""
        else:
            section = match.group(2).strip()
    flush()
    return chunks


# ---------------------------------------------------------------------------
# Offline index
# ---------------------------------------------------------------------------
def runbook_direction(runbook_id):
    return RUNBOOK_CATEGORY[runbook_id.split("-")[0]]


def _fingerprint():
    """Changes whenever a runbook file or the embedding model changes."""
    digest = hashlib.sha256(EMBEDDING_MODEL.encode())
    for path in sorted(RUNBOOK_DIR.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_index():
    chunks = []
    for path in sorted(RUNBOOK_DIR.glob("*.md")):
        runbook_id = path.stem
        # "# DEPN-01 Object storage ..." -> title without the id (the id is metadata, not text)
        text = re.sub(rf"^#\s+{re.escape(runbook_id)}\s+", "# ", path.read_text(encoding="utf-8"), count=1)
        title = text.splitlines()[0].lstrip("#").strip()
        for section, chunk in split_markdown(text):
            chunks.append({"runbook_id": runbook_id, "direction": runbook_direction(runbook_id),
                           "title": title, "section": section, "text": chunk})
    vectors = embed_texts([c["text"] for c in chunks])          # L2-normalized -> inner product = cosine
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    MODEL_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps({"fingerprint": _fingerprint(), "embedding_model": EMBEDDING_MODEL,
                                       "chunks": chunks}, indent=2))
    return index, chunks


# ---------------------------------------------------------------------------
# Online retrieval
# ---------------------------------------------------------------------------
@dataclass
class RunbookHit:
    runbook_id: str
    title: str
    direction: str
    similarity: float     # best chunk cosine similarity
    boost: float          # alpha * P(direction), 0 for plain RAG
    score: float          # similarity + boost (ranking key)
    section: str          # best-matching section
    passage: str          # best-matching chunk text


class RunbookIndex:
    def __init__(self):
        stale = not (INDEX_FILE.exists() and CHUNKS_FILE.exists()) or \
            json.loads(CHUNKS_FILE.read_text())["fingerprint"] != _fingerprint()
        if stale:  # first run, or a runbook was added/edited: rebuild the index only
            build_index()
        self.index = faiss.read_index(str(INDEX_FILE))
        self.chunks = json.loads(CHUNKS_FILE.read_text())["chunks"]
        self.titles = {c["runbook_id"]: c["title"] for c in self.chunks}

    def runbook_text(self, runbook_id):
        return (RUNBOOK_DIR / f"{runbook_id}.md").read_text(encoding="utf-8")

    def search(self, description, top_k=TOP_K, class_probs=None, alpha=0.0, min_confidence=RERANK_MIN_CONFIDENCE):
        """Rank runbooks for an incident description. class_probs: the classifier's 5 scores."""
        scores, ids = self.index.search(embed_texts([description]), len(self.chunks))  # exact, all chunks
        best = {}
        for score, i in zip(scores[0], ids[0]):           # sorted by score: first chunk = runbook max
            chunk = self.chunks[i]
            best.setdefault(chunk["runbook_id"], (float(score), chunk))
        guided = class_probs is not None and alpha > 0 and float(np.max(class_probs)) >= min_confidence
        hits = []
        for runbook_id, (similarity, chunk) in best.items():
            boost = alpha * float(class_probs[LABELS.index(chunk["direction"])]) if guided else 0.0
            hits.append(RunbookHit(runbook_id, chunk["title"], chunk["direction"], similarity, boost,
                                   similarity + boost, chunk["section"], chunk["text"]))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]


def load_retrieval_config():
    if RETRIEVAL_CONFIG.exists():
        return json.loads(RETRIEVAL_CONFIG.read_text())
    return {"alpha": 0.2, "min_confidence": RERANK_MIN_CONFIDENCE,
            "selected_by": "default (run python -m triage.evaluate_retrieval to tune)"}


def main():
    _, chunks = build_index()
    runbooks = sorted({c["runbook_id"] for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {len(runbooks)} runbooks -> {INDEX_FILE.name}, {CHUNKS_FILE.name}")


if __name__ == "__main__":
    main()
