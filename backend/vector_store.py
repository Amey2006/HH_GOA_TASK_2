"""
vector_store.py
----------------
FAISS index + parallel metadata list, both loaded entirely into RAM at process
startup. We use IndexHNSWFlat (approximate nearest neighbour, graph-based):
it stays fast even as the corpus grows into the hundreds of thousands of
vectors, unlike a flat brute-force index, while still running comfortably on
CPU -- this is the "FAISS + CPU in RAM" half of the latency strategy. GPU is
only ever used offline, to *build* the embeddings (see scripts/build_index.py).

Metadata-aware re-ranking: MS MARCO passages carry an `is_selected` flag
(human-labelled "this passage actually answers some query") which we use as
a small relevance boost, on top of raw cosine similarity, when ranking
results -- a lightweight but real use of metadata during retrieval, not just
during storage.
"""
import json
import os
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ChunkMeta:
    chunk_id: int
    text: str
    strategy: str
    query_id: Optional[int]
    query_type: Optional[str]
    is_selected: bool


class VectorStore:
    def __init__(
        self,
        dim: int,
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ):
        import faiss  # local import keeps faiss optional for pure-metadata tooling

        self.dim = dim
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search
        self.index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.metadata: List[ChunkMeta] = []

    def add(self, embeddings: np.ndarray, metas: List[ChunkMeta]):
        assert embeddings.shape[0] == len(metas)
        self.index.add(embeddings)
        self.metadata.extend(metas)

    def search(
        self, query_vec: np.ndarray, k: int = 8, is_selected_boost: float = 0.03
    ) -> List[Tuple[float, ChunkMeta]]:
        if self.index.ntotal == 0:
            return []
        q = query_vec.reshape(1, -1).astype("float32")
        scores, ids = self.index.search(q, min(k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            boosted = float(score) + (is_selected_boost if meta.is_selected else 0.0)
            results.append((boosted, meta))
        results.sort(key=lambda x: x[0], reverse=True)
        return results

    # -------------------- persistence -------------------- #
    def save(self, out_dir: str):
        import faiss

        os.makedirs(out_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(out_dir, "index.faiss"))
        with open(os.path.join(out_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
            for m in self.metadata:
                f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, out_dir: str, ef_search: int = 64) -> "VectorStore":
        import faiss

        index = faiss.read_index(os.path.join(out_dir, "index.faiss"))
        index.hnsw.efSearch = ef_search
        store = cls.__new__(cls)
        store.dim = index.d
        store.hnsw_m = index.hnsw.M if hasattr(index.hnsw, "M") else 32
        store.ef_search = ef_search
        store.index = index
        store.metadata = []
        with open(os.path.join(out_dir, "metadata.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                store.metadata.append(ChunkMeta(**d))
        return store
