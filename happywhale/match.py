"""A tiny in-memory catalogue + cosine nearest-neighbour matcher.

Embeddings from :class:`HappywhaleEmbedder` are unit vectors, so cosine similarity
is just a dot product. For a few thousand fins this brute-force search is instant;
for larger catalogues swap in faiss / a vector database.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


class FinCatalogue:
    def __init__(self) -> None:
        self.ids: List[str] = []
        self.labels: List[str] = []
        self._vecs: List[np.ndarray] = []

    def add(self, fin_id: str, label: str, embedding: np.ndarray) -> None:
        self.ids.append(fin_id)
        self.labels.append(label)
        self._vecs.append(np.asarray(embedding, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.ids)

    def match(self, query: np.ndarray, top_n: int = 5) -> List[Tuple[str, str, float]]:
        """Return ``[(id, label, similarity), ...]`` best-first (similarity in [-1, 1])."""
        if not self._vecs:
            return []
        gallery = np.stack(self._vecs)
        q = np.asarray(query, dtype=np.float32)
        sims = gallery @ q / (np.linalg.norm(gallery, axis=1) * np.linalg.norm(q) + 1e-9)
        order = np.argsort(-sims)[:top_n]
        return [(self.ids[i], self.labels[i], float(sims[i])) for i in order]

    def save(self, path: str) -> None:
        np.savez(path, ids=np.array(self.ids), labels=np.array(self.labels),
                 vecs=np.stack(self._vecs) if self._vecs else np.zeros((0, 0), np.float32))

    @classmethod
    def load(cls, path: str) -> "FinCatalogue":
        data = np.load(path, allow_pickle=False)
        cat = cls()
        cat.ids = list(data["ids"])
        cat.labels = list(data["labels"])
        cat._vecs = [row for row in data["vecs"]]
        return cat
