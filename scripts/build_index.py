# """
# scripts/build_index.py
# -----------------------
# Offline, one-time (well -- once per corpus/strategy change) job that turns
# data/hinval.parquet into a FAISS index + metadata file the API loads into RAM
# at startup.

# Why hinval.parquet specifically: MSMARCO-XI ships the SAME underlying MS MARCO
# English passages re-translated into 14 Indic languages, once per language
# file. Loading e.g. `hintrain.jsonl` and `tamtrain.jsonl` would just give you
# the same English_passages column twice. So we build the knowledge base from
# ONE validation split (hinval.parquet -- smaller than the *train* splits, which
# is enough for a hackathon demo, deliberately chosen so this finishes in
# minutes on a laptop) and use only its `English_passages` column. Every other
# language in the dataset is a distraction for our purposes: retrieval always
# happens in English (see chunking + embeddings), and the *query* language is
# handled separately, at request time, by Sarvam.

# Usage:
#     python scripts/build_index.py --parquet data/hinval.parquet --strategy auto

# GPU: if torch.cuda.is_available(), embeddings are computed on GPU (fast).
# Otherwise this falls back to CPU automatically -- slower, but still correct,
# and it's a one-off job so that's fine. The runtime API always uses CPU
# regardless of what built the index (see backend/main.py).
# """
# import argparse
# import hashlib
# import json
# import sys
# import time
# from collections import Counter
# from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# import pandas as pd

# from backend.chunking import chunk_passage, Chunk
# from backend.embeddings import EmbeddingModel
# from backend.vector_store import VectorStore, ChunkMeta
# from backend.config import settings


# def parse_args():
#     p = argparse.ArgumentParser(description="Build the FAISS index for the voice RAG demo.")
#     p.add_argument("--parquet", default=str(settings.data_dir / "hinval.parquet"))
#     p.add_argument("--out-dir", default=str(settings.index_dir))
#     p.add_argument("--strategy", default=settings.chunk_strategy,
#                     choices=["auto", "fixed", "sentence_window", "semantic", "passage"])
#     p.add_argument("--embedding-model", default=settings.embedding_model_name)
#     p.add_argument("--max-rows", type=int, default=None, help="Cap rows for a quick test build.")
#     p.add_argument("--hnsw-m", type=int, default=settings.hnsw_m)
#     p.add_argument("--ef-construction", type=int, default=settings.hnsw_ef_construction)
#     p.add_argument("--batch-size", type=int, default=128)
#     return p.parse_args()


# def load_unique_passages(parquet_path: str, max_rows=None):
#     """
#     Reads hinval.parquet, pulls out passages.English_passages, and dedupes
#     across rows (MS MARCO passages are heavily reused across different
#     queries -- deduping shrinks the index and avoids near-duplicate hits
#     crowding out other results).
#     """
#     df = pd.read_parquet(parquet_path)
#     if max_rows:
#         df = df.head(max_rows)

#     seen = {}
#     for _, row in df.iterrows():
#         passages_field = row.get("passages")
#         if passages_field is None:
#             continue
#         # pyarrow may hand this back as a dict-like / numpy structure depending
#         # on version; normalise defensively.
#         eng_passages = passages_field.get("English_passages") if hasattr(passages_field, "get") else passages_field["English_passages"]
#         is_selected = passages_field.get("is_selected") if hasattr(passages_field, "get") else passages_field["is_selected"]
#         query_id = row.get("query_id")
#         query_type = row.get("query_type")

#         for i, text in enumerate(eng_passages):
#             text = (text or "").strip()
#             if not text:
#                 continue
#             key = hashlib.md5(text.lower().encode("utf-8")).hexdigest()
#             if key in seen:
#                 seen[key]["dup_count"] += 1
#                 continue
#             selected_flag = bool(is_selected[i]) if is_selected is not None and i < len(is_selected) else False
#             seen[key] = {
#                 "text": text,
#                 "query_id": int(query_id) if query_id is not None else None,
#                 "query_type": str(query_type) if query_type is not None else None,
#                 "is_selected": selected_flag,
#                 "dup_count": 1,
#             }
#     return list(seen.values())


# def build(args):
#     t0 = time.time()
#     print(f"Reading {args.parquet} ...")
#     unique_passages = load_unique_passages(args.parquet, args.max_rows)
#     print(f"  {len(unique_passages)} unique English passages after dedup.")

#     print(f"Loading embedding model '{args.embedding_model}' ...")
#     embedding_model = EmbeddingModel(args.embedding_model)  # auto GPU/CPU
#     print(f"  device = {embedding_model.device}")

#     def embed_sentences(sentences):
#         return embedding_model.encode(sentences).tolist()

#     print(f"Chunking with strategy='{args.strategy}' ...")
#     all_chunks = []
#     for p in unique_passages:
#         meta = {
#             "query_id": p["query_id"],
#             "query_type": p["query_type"],
#             "is_selected": p["is_selected"],
#             "dup_count": p["dup_count"],
#         }
#         chunks = chunk_passage(
#             p["text"], meta, strategy=args.strategy,
#             embed_fn=embed_sentences if args.strategy in ("auto", "semantic") else None,
#             passage_level_char_limit=settings.passage_level_char_limit,
#             semantic_trigger_char_limit=settings.semantic_trigger_char_limit,
#             fixed_size=settings.fixed_chunk_size, fixed_overlap=settings.fixed_chunk_overlap,
#             sentence_window=settings.sentence_window_size, sentence_overlap=settings.sentence_window_overlap,
#             semantic_threshold=settings.semantic_similarity_threshold,
#         )
#         all_chunks.extend(chunks)

#     strategy_counts = Counter(c.strategy for c in all_chunks)
#     avg_len = sum(len(c.text) for c in all_chunks) / max(len(all_chunks), 1)
#     print(f"  {len(all_chunks)} total chunks. Strategy breakdown: {dict(strategy_counts)}")
#     print(f"  Average chunk length: {avg_len:.0f} chars.")

#     print(f"Embedding {len(all_chunks)} chunks (batch_size={args.batch_size}) ...")
#     texts = [c.text for c in all_chunks]
#     embeddings = embedding_model.encode(texts, batch_size=args.batch_size)

#     print("Building FAISS HNSW index ...")
#     store = VectorStore(dim=embedding_model.dim, hnsw_m=args.hnsw_m, ef_construction=args.ef_construction)
#     metas = [
#         ChunkMeta(
#             chunk_id=i, text=c.text, strategy=c.strategy,
#             query_id=c.query_id, query_type=c.query_type, is_selected=c.is_selected,
#         )
#         for i, c in enumerate(all_chunks)
#     ]
#     store.add(embeddings, metas)

#     Path(args.out_dir).mkdir(parents=True, exist_ok=True)
#     store.save(args.out_dir)

#     build_info = {
#         "embedding_model": args.embedding_model,
#         "embedding_dim": embedding_model.dim,
#         "device_used_for_build": embedding_model.device,
#         "chunk_strategy": args.strategy,
#         "total_unique_passages": len(unique_passages),
#         "total_chunks": len(all_chunks),
#         "strategy_breakdown": dict(strategy_counts),
#         "avg_chunk_chars": round(avg_len, 1),
#         "hnsw_m": args.hnsw_m,
#         "hnsw_ef_construction": args.ef_construction,
#         "build_seconds": round(time.time() - t0, 1),
#         "source_parquet": args.parquet,
#     }
#     with open(Path(args.out_dir) / "build_info.json", "w") as f:
#         json.dump(build_info, f, indent=2)

#     print(json.dumps(build_info, indent=2))
#     print(f"\nDone in {build_info['build_seconds']}s. Index saved to {args.out_dir}/")


# if __name__ == "__main__":
#     build(parse_args())
"""
scripts/build_index.py
-----------------------
Offline, one-time job that turns data/hinval.parquet into a FAISS index + metadata file.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

# Import tqdm for progress visualization
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from backend.chunking import chunk_passage, Chunk
from backend.embeddings import EmbeddingModel
from backend.vector_store import VectorStore, ChunkMeta
from backend.config import settings


def parse_args():
    p = argparse.ArgumentParser(description="Build the FAISS index for the voice RAG demo.")
    p.add_argument("--parquet", default=str(settings.data_dir / "hinval.parquet"))
    p.add_argument("--out-dir", default=str(settings.index_dir))
    p.add_argument("--strategy", default=settings.chunk_strategy,
                    choices=["auto", "fixed", "sentence_window", "semantic", "passage"])
    p.add_argument("--embedding-model", default=settings.embedding_model_name)
    p.add_argument("--max-rows", type=int, default=None, help="Cap rows for a quick test build.")
    p.add_argument("--hnsw-m", type=int, default=settings.hnsw_m)
    p.add_argument("--ef-construction", type=int, default=settings.hnsw_ef_construction)
    p.add_argument("--batch-size", type=int, default=128)
    return p.parse_args()


def load_unique_passages(parquet_path: str, max_rows=None):
    df = pd.read_parquet(parquet_path)
    if max_rows:
        df = df.head(max_rows)

    seen = {}
    for _, row in df.iterrows():
        passages_field = row.get("passages")
        if passages_field is None:
            continue
        eng_passages = passages_field.get("English_passages") if hasattr(passages_field, "get") else passages_field["English_passages"]
        is_selected = passages_field.get("is_selected") if hasattr(passages_field, "get") else passages_field["is_selected"]
        query_id = row.get("query_id")
        query_type = row.get("query_type")

        for i, text in enumerate(eng_passages):
            text = (text or "").strip()
            if not text:
                continue
            key = hashlib.md5(text.lower().encode("utf-8")).hexdigest()
            if key in seen:
                seen[key]["dup_count"] += 1
                continue
            selected_flag = bool(is_selected[i]) if is_selected is not None and i < len(is_selected) else False
            seen[key] = {
                "text": text,
                "query_id": int(query_id) if query_id is not None else None,
                "query_type": str(query_type) if query_type is not None else None,
                "is_selected": selected_flag,
                "dup_count": 1,
            }
    return list(seen.values())


def build(args):
    t0 = time.time()
    print(f"Reading {args.parquet} ...")
    unique_passages = load_unique_passages(args.parquet, args.max_rows)
    print(f"  {len(unique_passages)} unique English passages after dedup.")

    print(f"Loading embedding model '{args.embedding_model}' ...")
    embedding_model = EmbeddingModel(args.embedding_model)
    print(f"  device = {embedding_model.device}")

    def embed_sentences(sentences):
        return embedding_model.encode(sentences).tolist()

    print(f"Chunking with strategy='{args.strategy}' ...")
    all_chunks = []
    
    # Progress Bar 1: Iterating through unique passages for chunking
    for p in tqdm(unique_passages, desc="Chunking Passages", unit="passage"):
        meta = {
            "query_id": p["query_id"],
            "query_type": p["query_type"],
            "is_selected": p["is_selected"],
            "dup_count": p["dup_count"],
        }
        chunks = chunk_passage(
            p["text"], meta, strategy=args.strategy,
            embed_fn=embed_sentences if args.strategy in ("auto", "semantic") else None,
            passage_level_char_limit=settings.passage_level_char_limit,
            semantic_trigger_char_limit=settings.semantic_trigger_char_limit,
            fixed_size=settings.fixed_chunk_size, fixed_overlap=settings.fixed_chunk_overlap,
            sentence_window=settings.sentence_window_size, sentence_overlap=settings.sentence_window_overlap,
            semantic_threshold=settings.semantic_similarity_threshold,
        )
        all_chunks.extend(chunks)

    strategy_counts = Counter(c.strategy for c in all_chunks)
    avg_len = sum(len(c.text) for c in all_chunks) / max(len(all_chunks), 1)
    print(f"  {len(all_chunks)} total chunks. Strategy breakdown: {dict(strategy_counts)}")
    print(f"  Average chunk length: {avg_len:.0f} chars.")

    print(f"Embedding {len(all_chunks)} chunks (batch_size={args.batch_size}) ...")
    texts = [c.text for c in all_chunks]
    
    # Progress Bar 2: Show progress during batch embedding encoding
    # If using sentence-transformers inside EmbeddingModel, pass show_progress_bar=True if supported
    try:
        embeddings = embedding_model.encode(texts, batch_size=args.batch_size, show_progress_bar=True)
    except TypeError:
        embeddings = embedding_model.encode(texts, batch_size=args.batch_size)

    print("Building FAISS HNSW index ...")
    store = VectorStore(dim=embedding_model.dim, hnsw_m=args.hnsw_m, ef_construction=args.ef_construction)
    metas = [
        ChunkMeta(
            chunk_id=i, text=c.text, strategy=c.strategy,
            query_id=c.query_id, query_type=c.query_type, is_selected=c.is_selected,
        )
        for i, c in enumerate(all_chunks)
    ]
    store.add(embeddings, metas)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    store.save(args.out_dir)

    build_info = {
        "embedding_model": args.embedding_model,
        "embedding_dim": embedding_model.dim,
        "device_used_for_build": embedding_model.device,
        "chunk_strategy": args.strategy,
        "total_unique_passages": len(unique_passages),
        "total_chunks": len(all_chunks),
        "strategy_breakdown": dict(strategy_counts),
        "avg_chunk_chars": round(avg_len, 1),
        "hnsw_m": args.hnsw_m,
        "hnsw_ef_construction": args.ef_construction,
        "build_seconds": round(time.time() - t0, 1),
        "source_parquet": args.parquet,
    }
    with open(Path(args.out_dir) / "build_info.json", "w") as f:
        json.dump(build_info, f, indent=2)

    print(json.dumps(build_info, indent=2))
    print(f"\nDone in {build_info['build_seconds']}s. Index saved to {args.out_dir}/")


if __name__ == "__main__":
    build(parse_args())