# import os
# from dotenv import load_dotenv
# # Load variables from .env into environment
# load_dotenv()

# # # Access your token
# hf_token = os.getenv("HF_Token")
# sarvam_key=os.getenv("SARVAM_API_KEY")
# groq_key=os.getenv("GROQ_API_KEY")
# os.environ["HF_TOKEN"] = hf_token
# os.environ["SARVAM_API_KEY"]=sarvam_key
# os.environ["GROQ_API_KEY"]=groq_key

# import os
# import io
# import time
# import pickle
# import numpy as np
# import faiss
# import requests
# from sentence_transformers import SentenceTransformer
# from groq import Groq

# class UltraFastModelHarness:
#     def __init__(self, index_path: str, docs_path: str, sarvam_key: str, groq_key: str):
#         # 1. Load FAISS Index and Documents from Disk
#         self.index = faiss.read_index(index_path)
#         with open(docs_path, "rb") as f:
#             data = pickle.load(f)
#             self.documents = data["documents"]
#             self.metadatas = data["metadatas"]

#         # 2. Local GPU Embedding (RTX 3050)
#         self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

#         # 3. Persistent Connection Pooling (Sarvam API)
#         self.sarvam_key = sarvam_key
#         self.session = requests.Session()
#         self.session.headers.update({"api-subscription-key": sarvam_key})

#         # 4. Groq Client
#         self.groq_client = Groq(api_key=groq_key)

#     def retrieve_context(self, query: str) -> tuple[list[str], float, float]:
#         """FAISS search returning only top 1 relevant chunk for minimum prompt size."""
#         start_time = time.perf_counter()
#         query_vec = self.embedder.encode([query], normalize_embeddings=True)
#         scores, indices = self.index.search(np.array(query_vec).astype("float32"), k=1)
#         retrieval_latency = (time.perf_counter() - start_time) * 1000

#         top_score = float(scores[0][0]) if len(scores[0]) > 0 else 0.0
#         retrieved_docs = [self.documents[indices[0][0]]] if 0 <= indices[0][0] < len(self.documents) else []

#         return retrieved_docs, top_score, retrieval_latency

#     def generate_answer_fast(self, query: str, context_chunk: str) -> tuple[str, float, float]:
#         """Streams Groq response to measure Time-To-First-Token (TTFT) and total generation time."""
#         start_time = time.perf_counter()

#         # Minimal system prompt to minimize input token processing delay
#         system_prompt = "Answer in 1 concise sentence using ONLY the context. If unsure, say 'Not enough context.'"
#         user_prompt = f"Context: {context_chunk}\nQ: {query}"

#         # Stream the response
#         stream = self.groq_client.chat.completions.create(
#             model="llama-3.1-8b-instant",
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt}
#             ],
#             temperature=0.0,
#             max_tokens=30,  # Tight token cap for sub-200ms target
#             stream=True
#         )

#         first_token_time = None
#         full_text = []

#         for chunk in stream:
#             delta = chunk.choices[0].delta.content or ""
#             if delta and first_token_time is None:
#                 first_token_time = (time.perf_counter() - start_time) * 1000
#             full_text.append(delta)

#         total_llm_time = (time.perf_counter() - start_time) * 1000
#         ttft = first_token_time if first_token_time is not None else total_llm_time

#         return "".join(full_text).strip(), ttft, total_llm_time

#     def run_pipeline(self, text_query: str) -> dict:
#         total_start = time.perf_counter()

#         # Step 1: FAISS Retrieval
#         retrieved_docs, score, retrieval_ms = self.retrieve_context(text_query)

#         if score < 0.50 or not retrieved_docs:
#             return {"answer": "Not enough context.", "latency_ms": round((time.perf_counter() - total_start) * 1000, 2)}

#         # Step 2: Groq Generation
#         answer, ttft_ms, total_llm_ms = self.generate_answer_fast(text_query, retrieved_docs[0])
#         total_pipeline_ms = (time.perf_counter() - total_start) * 1000

#         return {
#             "answer": answer,
#             "ttft_ms": round(ttft_ms, 2),
#             "retrieval_ms": round(retrieval_ms, 2),
#             "total_latency_ms": round(total_pipeline_ms, 2)
#         }

# if __name__ == "__main__":
#     SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "YOUR_SARVAM_KEY")
#     GROQ_API_KEY = os.getenv("GROQ_API_KEY", "YOUR_GROQ_KEY")

#     harness = UltraFastModelHarness(
#         index_path="vector_store/faiss_index.bin",
#         docs_path="vector_store/documents.pkl",
#         sarvam_key=SARVAM_API_KEY,
#         groq_key=GROQ_API_KEY
#     )

#     # Warm-up run to establish HTTP pools and GPU memory allocation
#     harness.run_pipeline("What is a corporation?")

#     # Benchmark run
#     test_queries = [
#         "What is a corporation?",
#         "Define financial assets",
#         "How do cell membranes function?",
#         "What is photosynthesis?",
#         "Explain rules of football"
#     ] * 4  # 20 runs

#     latencies = []
#     print("\n[Profiler] Executing optimized low-latency benchmark...")
#     for q in test_queries:
#         res = harness.run_pipeline(q)
#         latencies.append(res["total_latency_ms"])

#     latencies.sort()
#     print("\n" + "="*45)
#     print("      OPTIMIZED HARNESS LATENCY RESULTS      ")
#     print("="*45)
#     print(f" P50 Latency (Median): {np.percentile(latencies, 50):.2f} ms")
#     print(f" P70 Latency         : {np.percentile(latencies, 70):.2f} ms")
#     print(f" P100 Latency (Max)  : {np.percentile(latencies, 100):.2f} ms")
#     print("="*45)
import os
import pickle
import time
from typing import Optional

import faiss
import numpy as np
import requests
import torch
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# Load environment variables
# ---------------------------------------------------------

load_dotenv()


HF_TOKEN = os.getenv("HF_TOKEN")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Add it to your .env file."
    )

# Hugging Face token is optional for public models.
# Set it only when it exists.
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN


# ---------------------------------------------------------
# Model harness
# ---------------------------------------------------------

class UltraFastModelHarness:
    def __init__(
        self,
        index_path: str,
        docs_path: str,
        groq_key: str,
        sarvam_key: Optional[str] = None,
        embedding_model_name: str = (
            "BAAI/bge-small-en-v1.5"
        ),
    ):
        # -------------------------------------------------
        # Validate input paths
        # -------------------------------------------------

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}"
            )

        if not os.path.exists(docs_path):
            raise FileNotFoundError(
                f"Documents file not found: {docs_path}"
            )

        if not groq_key:
            raise ValueError("GROQ_API_KEY is missing.")

        # -------------------------------------------------
        # Load FAISS index and documents
        # -------------------------------------------------

        print("[Init] Loading FAISS index...")

        self.index = faiss.read_index(index_path)

        with open(docs_path, "rb") as file:
            data = pickle.load(file)

        if "documents" not in data:
            raise KeyError(
                "'documents' key not found in documents.pkl"
            )

        if "metadatas" not in data:
            raise KeyError(
                "'metadatas' key not found in documents.pkl"
            )

        self.documents = data["documents"]
        self.metadatas = data["metadatas"]

        if len(self.documents) != self.index.ntotal:
            print(
                "[Warning] Number of documents does not match "
                "the number of vectors in the FAISS index."
            )
            print(
                f"Documents: {len(self.documents)}, "
                f"Vectors: {self.index.ntotal}"
            )

        # -------------------------------------------------
        # Load embedding model
        # -------------------------------------------------

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(f"[Init] Embedding device: {self.device}")

        if self.device == "cuda":
            print(
                f"[Init] GPU: "
                f"{torch.cuda.get_device_name(0)}"
            )

        print(
            f"[Init] Loading embedding model: "
            f"{embedding_model_name}"
        )

        self.embedder = SentenceTransformer(
            embedding_model_name,
            device=self.device,
        )

        embedding_dimension = (
            self.embedder
            .get_sentence_embedding_dimension()
        )

        if embedding_dimension is None:
            raise ValueError(
                "Could not determine embedding dimension."
            )

        if self.index.d != embedding_dimension:
            raise ValueError(
                "FAISS dimension mismatch.\n"
                f"FAISS index dimension: {self.index.d}\n"
                f"Embedding dimension: {embedding_dimension}\n"
                "Rebuild the FAISS index using the same "
                "embedding model."
            )

        print(
            f"[Init] Embedding dimension: "
            f"{embedding_dimension}"
        )

        print(
            f"[Init] FAISS vectors: "
            f"{self.index.ntotal}"
        )

        # -------------------------------------------------
        # Initialize optional Sarvam HTTP session
        # -------------------------------------------------

        self.sarvam_key = sarvam_key
        self.session = requests.Session()

        if self.sarvam_key:
            self.session.headers.update(
                {
                    "api-subscription-key": (
                        self.sarvam_key
                    )
                }
            )

        # -------------------------------------------------
        # Initialize Groq client
        # -------------------------------------------------

        print("[Init] Initializing Groq client...")

        self.groq_client = Groq(api_key=groq_key)

        print("[Init] Harness initialized successfully.")

    # -----------------------------------------------------
    # Retrieve context from FAISS
    # -----------------------------------------------------

    def retrieve_context(
        self,
        query: str,
        top_k: int = 1,
    ) -> tuple[list[str], float, float]:
        """
        Search the FAISS index and return:

        retrieved_documents,
        top_similarity_score,
        retrieval_latency_ms
        """

        start_time = time.perf_counter()

        if not query or not query.strip():
            return [], 0.0, 0.0

        if self.index.ntotal == 0:
            return [], 0.0, 0.0

        # Sentence Transformers returns a NumPy array here.
        # Normalization is required when using cosine-style
        # similarity with IndexFlatIP.
        query_vector = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        scores, indices = self.index.search(
            query_vector,
            k=top_k,
        )

        retrieval_latency = (
            time.perf_counter() - start_time
        ) * 1000

        if (
            scores is None
            or indices is None
            or len(scores) == 0
            or len(indices) == 0
        ):
            return [], 0.0, retrieval_latency

        retrieved_documents = []

        for index in indices[0]:
            index = int(index)

            if 0 <= index < len(self.documents):
                retrieved_documents.append(
                    self.documents[index]
                )

        top_score = (
            float(scores[0][0])
            if len(scores[0]) > 0
            else 0.0
        )

        return (
            retrieved_documents,
            top_score,
            retrieval_latency,
        )

    # -----------------------------------------------------
    # Generate answer using Groq
    # -----------------------------------------------------

    def generate_answer_fast(
        self,
        query: str,
        context_chunk: str,
    ) -> tuple[str, float, float]:
        """
        Stream a Groq response and measure:

        answer,
        time-to-first-token,
        total-generation-time
        """

        start_time = time.perf_counter()

        system_prompt = (
            "Answer in one concise sentence using only "
            "the provided context. If the answer is not "
            "supported by the context, say exactly: "
            "'Not enough context.'"
        )

        user_prompt = (
            f"Context:\n{context_chunk}\n\n"
            f"Question:\n{query}"
        )

        try:
            stream = (
                self.groq_client
                .chat
                .completions
                .create(
                    model="llama-3.1-8b-instant",
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    temperature=0.0,
                    max_tokens=30,
                    stream=True,
                )
            )

            first_token_time = None
            full_text = []

            for chunk in stream:
                if not chunk.choices:
                    continue

                delta = (
                    chunk.choices[0]
                    .delta
                    .content
                    or ""
                )

                if (
                    delta
                    and first_token_time is None
                ):
                    first_token_time = (
                        time.perf_counter()
                        - start_time
                    ) * 1000

                if delta:
                    full_text.append(delta)

            total_llm_time = (
                time.perf_counter()
                - start_time
            ) * 1000

            ttft = (
                first_token_time
                if first_token_time is not None
                else total_llm_time
            )

            answer = "".join(full_text).strip()

            if not answer:
                answer = "Not enough context."

            return answer, ttft, total_llm_time

        except Exception as error:
            total_llm_time = (
                time.perf_counter()
                - start_time
            ) * 1000

            print(
                f"[Groq Error] "
                f"{type(error).__name__}: {error}"
            )

            return (
                "Generation failed.",
                total_llm_time,
                total_llm_time,
            )

    # -----------------------------------------------------
    # Complete RAG pipeline
    # -----------------------------------------------------

    def run_pipeline(
        self,
        text_query: str,
        similarity_threshold: float = 0.50,
    ) -> dict:
        total_start = time.perf_counter()

        # Step 1: Retrieve relevant context
        (
            retrieved_docs,
            score,
            retrieval_ms,
        ) = self.retrieve_context(
            text_query,
            top_k=1,
        )

        # Step 2: Handle missing or weak context
        if (
            not retrieved_docs
            or score < similarity_threshold
        ):
            total_latency_ms = (
                time.perf_counter()
                - total_start
            ) * 1000

            return {
                "answer": "Not enough context.",
                "similarity_score": round(score, 4),
                "ttft_ms": None,
                "retrieval_ms": round(
                    retrieval_ms,
                    2,
                ),
                "llm_ms": None,
                "total_latency_ms": round(
                    total_latency_ms,
                    2,
                ),
            }

        # Step 3: Generate answer
        (
            answer,
            ttft_ms,
            total_llm_ms,
        ) = self.generate_answer_fast(
            text_query,
            retrieved_docs[0],
        )

        total_pipeline_ms = (
            time.perf_counter()
            - total_start
        ) * 1000

        return {
            "answer": answer,
            "similarity_score": round(score, 4),
            "ttft_ms": round(ttft_ms, 2),
            "retrieval_ms": round(
                retrieval_ms,
                2,
            ),
            "llm_ms": round(
                total_llm_ms,
                2,
            ),
            "total_latency_ms": round(
                total_pipeline_ms,
                2,
            ),
        }


# ---------------------------------------------------------
# Benchmark
# ---------------------------------------------------------

def percentile(
    values: list[float],
    percentage: float,
) -> float:
    if not values:
        return 0.0

    return float(
        np.percentile(
            np.array(values),
            percentage,
        )
    )


def main() -> None:
    index_path = "vector_store/faiss_index.bin"
    docs_path = "vector_store/documents.pkl"

    # Sarvam is optional because the current pipeline
    # does not send any request to Sarvam.
    sarvam_key = os.getenv("SARVAM_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    harness = UltraFastModelHarness(
        index_path=index_path,
        docs_path=docs_path,
        sarvam_key=sarvam_key,
        groq_key=groq_key,
    )

    # -----------------------------------------------------
    # Warm-up
    # -----------------------------------------------------

    print("\n[Warm-up] Running warm-up query...")

    warmup_result = harness.run_pipeline(
        "What is a corporation?"
    )

    print("[Warm-up Result]")
    print(warmup_result)

    # -----------------------------------------------------
    # Benchmark queries
    # -----------------------------------------------------

    test_queries = [
        "What is a corporation?",
        "Define financial assets",
        "How do cell membranes function?",
        "What is photosynthesis?",
        "Explain rules of football",
    ] * 4

    latencies = []
    retrieval_latencies = []
    ttft_latencies = []
    llm_latencies = []

    print(
        "\n[Profiler] Executing optimized "
        "low-latency benchmark..."
    )

    for run_number, query in enumerate(
        test_queries,
        start=1,
    ):
        result = harness.run_pipeline(query)

        latencies.append(
            result["total_latency_ms"]
        )

        retrieval_latencies.append(
            result["retrieval_ms"]
        )

        if result["ttft_ms"] is not None:
            ttft_latencies.append(
                result["ttft_ms"]
            )

        if result["llm_ms"] is not None:
            llm_latencies.append(
                result["llm_ms"]
            )

        print(
            f"[{run_number:02d}/{len(test_queries)}] "
            f"{query} -> "
            f"{result['answer']} | "
            f"{result['total_latency_ms']:.2f} ms"
        )

    # -----------------------------------------------------
    # Benchmark results
    # -----------------------------------------------------

    print("\n" + "=" * 55)
    print("          OPTIMIZED HARNESS RESULTS")
    print("=" * 55)

    print(
        f"Runs                  : {len(latencies)}"
    )

    print(
        f"P50 Total Latency     : "
        f"{percentile(latencies, 50):.2f} ms"
    )

    print(
        f"P70 Total Latency     : "
        f"{percentile(latencies, 70):.2f} ms"
    )

    print(
        f"P95 Total Latency     : "
        f"{percentile(latencies, 95):.2f} ms"
    )

    print(
        f"P100 Total Latency    : "
        f"{percentile(latencies, 100):.2f} ms"
    )

    print(
        f"P50 Retrieval Latency : "
        f"{percentile(retrieval_latencies, 50):.2f} ms"
    )

    if ttft_latencies:
        print(
            f"P50 TTFT              : "
            f"{percentile(ttft_latencies, 50):.2f} ms"
        )
    else:
        print("P50 TTFT              : N/A")

    if llm_latencies:
        print(
            f"P50 LLM Latency       : "
            f"{percentile(llm_latencies, 50):.2f} ms"
        )
    else:
        print("P50 LLM Latency       : N/A")

    print("=" * 55)


# ---------------------------------------------------------
# Program entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    main()