"""Hybrid retrieval: FAISS dense + BM25 keyword + optional cross-encoder rerank."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

from .config import CFG

logger = logging.getLogger("finsight.retrieval")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def normalize_scores(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return scores
    lo, hi = scores.min(), scores.max()
    if hi == lo:
        return np.ones_like(scores)
    return (scores - lo) / (hi - lo)


class HybridIndex:
    def __init__(self, embedder, reranker=None):
        self.embedder = embedder
        self.reranker = reranker
        self.chunks: list[dict] = []
        self.faiss = None
        self.bm25 = None

    # -- build -----------------------------------------------------------
    def build(self, chunks: list[dict], progress_cb=None) -> "HybridIndex":
        import faiss
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        if not chunks:
            self.faiss = self.bm25 = None
            return self
        texts = [c["text"] for c in chunks]
        batches = []
        for i in range(0, len(texts), 32):
            emb = self.embedder.encode(texts[i:i + 32], normalize_embeddings=True,
                                       show_progress_bar=False)
            batches.append(np.asarray(emb, dtype="float32"))
            if progress_cb:
                progress_cb(min(i + 32, len(texts)) / len(texts))
        matrix = np.vstack(batches)
        self.faiss = faiss.IndexFlatIP(matrix.shape[1])
        self.faiss.add(matrix)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        return self

    @property
    def ready(self) -> bool:
        return bool(self.chunks) and self.faiss is not None and self.bm25 is not None

    @property
    def ntotal(self) -> int:
        return int(self.faiss.ntotal) if self.faiss is not None else 0

    # -- search ----------------------------------------------------------
    def _dense(self, query: str, top_k: int) -> list[dict]:
        q = self.embedder.encode([CFG.query_prefix + query], normalize_embeddings=True)
        scores, idx = self.faiss.search(np.asarray(q, dtype="float32"), min(top_k, len(self.chunks)))
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i >= 0:
                item = self.chunks[i].copy()
                item["dense_score"] = float(s)
                out.append(item)
        return out

    def _keyword(self, query: str, top_k: int) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        out = []
        for i in np.argsort(scores)[::-1][:top_k]:
            item = self.chunks[i].copy()
            item["bm25_score"] = float(scores[i])
            out.append(item)
        return out

    def search(self, query: str, top_k: int = CFG.hybrid_top_k, rerank: bool = True) -> list[dict]:
        if not self.ready:
            return []
        dense = self._dense(query, CFG.dense_top_k)
        keyword = self._keyword(query, CFG.keyword_top_k)
        d_norm = normalize_scores([x["dense_score"] for x in dense])
        k_norm = normalize_scores([x["bm25_score"] for x in keyword])

        fused: dict[int, dict] = {}
        for i, item in enumerate(dense):
            fused[item["id"]] = {**item, "hybrid_score": CFG.dense_weight * float(d_norm[i])}
        for i, item in enumerate(keyword):
            add = CFG.keyword_weight * float(k_norm[i])
            if item["id"] in fused:
                fused[item["id"]]["hybrid_score"] += add
                fused[item["id"]]["bm25_score"] = item["bm25_score"]
            else:
                fused[item["id"]] = {**item, "hybrid_score": add}

        ranked = sorted(fused.values(), key=lambda x: x["hybrid_score"], reverse=True)
        candidates = ranked[: top_k * 3]

        if rerank and self.reranker is not None and candidates:
            try:
                scores = self.reranker.predict([[query, c["text"]] for c in candidates])
                for c, s in zip(candidates, scores):
                    c["rerank_score"] = float(s)
                candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            except Exception as e:
                logger.warning("Reranking failed, using hybrid ranking: %s", e)
        return candidates[:top_k]

    # -- persistence (optional; used by CLI / tests) ---------------------
    def save(self, directory: Path) -> None:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.faiss is not None:
            faiss.write_index(self.faiss, str(directory / "faiss.index"))
        (directory / "chunks.json").write_text(json.dumps(self.chunks))
