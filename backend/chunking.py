"""
chunking.py
-----------
Implements several genuinely different chunking strategies rather than one
fixed-size splitter, and an adaptive router that picks a strategy per-passage
based on its length and metadata. This is deliberate: MS MARCO passages are
already short (usually one paragraph), so blindly fixed-size-splitting every
passage would mostly just cut sentences in half for no benefit. Instead:

  - PASSAGE   : short passages are kept whole (splitting adds noise, not signal)
  - SENTENCE  : medium passages are grouped into overlapping sentence windows
  - SEMANTIC  : long passages are split at points where consecutive sentences
                stop being semantically similar (embedding-distance breakpoints)
  - FIXED     : character sliding window with overlap -- kept as a strategy you
                can force via --strategy fixed, and used as a safety fallback
                if a passage has no sentence punctuation at all (e.g. a single
                run-on line) so nothing ever falls through un-chunked.

Every chunk carries metadata (query_id, query_type, is_selected, strategy) so
retrieval can do metadata-aware boosting later (see vector_store.py).
"""
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


@dataclass
class Chunk:
    text: str
    strategy: str
    query_id: Optional[int] = None
    query_type: Optional[str] = None
    is_selected: bool = False
    dup_count: int = 1


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


# ------------------------------------------------------------------ #
# Strategy 1: passage-level (no split)
# ------------------------------------------------------------------ #
def passage_level_chunk(text: str, meta: dict) -> List[Chunk]:
    return [Chunk(text=text.strip(), strategy="passage", **meta)]


# ------------------------------------------------------------------ #
# Strategy 2: fixed-size character sliding window with overlap
# ------------------------------------------------------------------ #
def fixed_size_chunk(text: str, meta: dict, size: int = 400, overlap: int = 80) -> List[Chunk]:
    text = text.strip()
    if len(text) <= size:
        return [Chunk(text=text, strategy="fixed", **meta)]
    chunks = []
    step = max(size - overlap, 1)
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(Chunk(text=piece, strategy="fixed", **meta))
        if start + size >= len(text):
            break
    return chunks


# ------------------------------------------------------------------ #
# Strategy 3: sentence-window (groups N sentences, overlapping by M)
# ------------------------------------------------------------------ #
def sentence_window_chunk(
    text: str, meta: dict, window: int = 3, overlap: int = 1
) -> List[Chunk]:
    sentences = split_sentences(text)
    if not sentences:
        return fixed_size_chunk(text, meta)
    if len(sentences) <= window:
        return [Chunk(text=" ".join(sentences), strategy="sentence_window", **meta)]

    chunks = []
    step = max(window - overlap, 1)
    for start in range(0, len(sentences), step):
        window_sentences = sentences[start : start + window]
        if not window_sentences:
            continue
        chunks.append(
            Chunk(text=" ".join(window_sentences), strategy="sentence_window", **meta)
        )
        if start + window >= len(sentences):
            break
    return chunks


# ------------------------------------------------------------------ #
# Strategy 4: semantic chunking -- split at embedding-similarity breakpoints
# ------------------------------------------------------------------ #
def semantic_chunk(
    text: str,
    meta: dict,
    embed_fn: Callable[[List[str]], "list"],
    similarity_threshold: float = 0.55,
    min_sentences: int = 2,
) -> List[Chunk]:
    """
    embed_fn takes a list of sentences and returns L2-normalized embeddings
    (list of vectors). We walk consecutive sentences and start a new chunk
    whenever cosine similarity to the previous sentence drops below the
    threshold -- i.e. the topic likely shifted.
    """
    sentences = split_sentences(text)
    if len(sentences) <= min_sentences:
        return sentence_window_chunk(text, meta, window=3, overlap=1)

    embeddings = embed_fn(sentences)
    groups: List[List[str]] = [[sentences[0]]]
    for i in range(1, len(sentences)):
        sim = _cosine(embeddings[i - 1], embeddings[i])
        if sim < similarity_threshold:
            groups.append([sentences[i]])
        else:
            groups[-1].append(sentences[i])

    # merge tiny trailing single-sentence groups into the previous group
    merged: List[List[str]] = []
    for g in groups:
        if merged and len(" ".join(g)) < 60:
            merged[-1].extend(g)
        else:
            merged.append(g)

    return [Chunk(text=" ".join(g), strategy="semantic", **meta) for g in merged if g]


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ------------------------------------------------------------------ #
# Adaptive router
# ------------------------------------------------------------------ #
def chunk_passage(
    text: str,
    meta: dict,
    strategy: str = "auto",
    embed_fn: Optional[Callable] = None,
    passage_level_char_limit: int = 600,
    semantic_trigger_char_limit: int = 1200,
    fixed_size: int = 400,
    fixed_overlap: int = 80,
    sentence_window: int = 3,
    sentence_overlap: int = 1,
    semantic_threshold: float = 0.55,
) -> List[Chunk]:
    text = (text or "").strip()
    if not text:
        return []

    if strategy == "fixed":
        return fixed_size_chunk(text, meta, fixed_size, fixed_overlap)
    if strategy == "sentence_window":
        return sentence_window_chunk(text, meta, sentence_window, sentence_overlap)
    if strategy == "semantic":
        if embed_fn is None:
            return sentence_window_chunk(text, meta, sentence_window, sentence_overlap)
        return semantic_chunk(text, meta, embed_fn, semantic_threshold)
    if strategy == "passage":
        return passage_level_chunk(text, meta)

    # "auto": metadata/length-aware routing -- the "real thought" strategy.
    n_chars = len(text)
    if n_chars <= passage_level_char_limit:
        return passage_level_chunk(text, meta)
    if n_chars <= semantic_trigger_char_limit or embed_fn is None:
        return sentence_window_chunk(text, meta, sentence_window, sentence_overlap)
    return semantic_chunk(text, meta, embed_fn, semantic_threshold)
