"""
embeddings.py
-------------
Thin wrapper around sentence-transformers. The SAME model must be used to
build the index and to encode queries at runtime, or cosine similarity is
meaningless -- so this module is the single source of truth for "how do we
turn text into a vector" and both build_index.py and the runtime pipeline
import it.

Strategy (per the user's plan): build the index with GPU if one is available
(fast, one-off, done offline) but always serve queries on CPU (no GPU needed
in production, keeps the free-tier deployment simple and avoids GPU
cold-start latency on every request).
"""
from typing import List, Optional
import numpy as np


class EmbeddingModel:
    def __init__(self, model_name: str, device: Optional[str] = None):
        # Imported lazily so that modules which only need type hints from this
        # file (or run in an environment without torch yet) don't explode.
        import torch
        from sentence_transformers import SentenceTransformer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,  # so inner product == cosine similarity
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vecs.astype("float32")

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def warmup(self):
        """
        The very first forward pass through a freshly-loaded model pays a
        one-off cost (lazy CUDA/MKL init, graph tracing, etc.) that has
        nothing to do with the model's real per-query speed. Call this once
        at server startup so that cost is paid before any user request
        arrives, instead of making whichever user sends the first query eat
        it (that's why embed_query can look ~5-10x slower on request #1 than
        on request #2 in the telemetry strip).
        """
        self.encode_one("warmup")
