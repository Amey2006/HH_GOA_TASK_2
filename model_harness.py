import os
from dotenv import load_dotenv
# Load variables from .env into environment
load_dotenv()

# # Access your token
hf_token = os.getenv("HF_Token")
sarvam_key=os.getenv("SARVAM_API_KEY")
groq_key=os.getenv("GROQ_API_KEY")
os.environ["HF_TOKEN"] = hf_token
os.environ["SARVAM_API_KEY"]=sarvam_key
os.environ["GROQ_API_KEY"]=groq_key

import os
import io
import time
import pickle
import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer
from groq import Groq

class ModelHarness:
    def __init__(self, index_path: str, docs_path: str, sarvam_key: str, groq_key: str):
        # 1. Load Pre-built FAISS Index & Metadata
        print("[Harness] Loading FAISS index and documents from disk...")
        self.index = faiss.read_index(index_path)
        with open(docs_path, "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadatas = data["metadatas"]

        # 2. Initialize Local Embedder on CUDA (RTX 3050)
        print("[Harness] Initializing BAAI/bge-small-en-v1.5 embedder...")
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

        # 3. Network Optimization: Persistent HTTP Session for Sarvam REST API
        # Reuses TCP sockets to eliminate repetitive TLS handshake latency (~40-70ms savings)
        self.sarvam_key = sarvam_key
        self.session = requests.Session()
        self.session.headers.update({"api-subscription-key": sarvam_key})

        # 4. Initialize Groq SDK Client
        self.groq_client = Groq(api_key=groq_key)

    def transcribe_audio_bytes(self, audio_bytes: bytes) -> tuple[str, float]:
        """Streams audio bytes directly to Sarvam AI STT (saaras:v3) via RAM (io.BytesIO)."""
        start_time = time.perf_counter()
        url = "https://api.sarvam.ai/speech-to-text-translate"
        
        files = {"file": ("input_audio.wav", io.BytesIO(audio_bytes), "audio/wav")}
        data = {"model": "saaras:v3"}

        try:
            response = self.session.post(url, files=files, data=data, timeout=5)
            response_json = response.json()
            stt_latency = (time.perf_counter() - start_time) * 1000
            transcript = response_json.get("transcript", "")
            return transcript, stt_latency
        except Exception as e:
            stt_latency = (time.perf_counter() - start_time) * 1000
            print(f"[STT Error] {e}")
            return "", stt_latency

    def pre_retrieval_guardrail(self, query: str) -> bool:
        """Requirement 6: Intercepts prompt injection attempts and malicious inputs."""
        prohibited_patterns = [
            "ignore previous instructions", "system prompt", "drop database", 
            "sudo", "<script>", "delete from"
        ]
        query_lower = query.lower()
        return not any(pattern in query_lower for pattern in prohibited_patterns)

    def retrieve_context(self, query: str, top_k: int = 2) -> tuple[list[str], float, float]:
        """Executes normalized in-memory FAISS inner-product vector search."""
        start_time = time.perf_counter()
        
        # Embed single query (normalized for cosine similarity)
        query_vec = self.embedder.encode([query], normalize_embeddings=True)
        
        # Top-K FAISS retrieval
        scores, indices = self.index.search(np.array(query_vec).astype("float32"), top_k)
        retrieval_latency = (time.perf_counter() - start_time) * 1000

        top_score = float(scores[0][0]) if len(scores[0]) > 0 else 0.0
        retrieved_docs = []
        for idx in indices[0]:
            if 0 <= idx < len(self.documents):
                retrieved_docs.append(self.documents[idx])

        return retrieved_docs, top_score, retrieval_latency

    def generate_answer(self, query: str, context: list[str]) -> tuple[str, float]:
        """Requirement 6: Hallucination Prevention via context grounding."""
        start_time = time.perf_counter()
        context_block = "\n".join(context)

        system_prompt = (
            "You are a low-latency, strictly grounded QA assistant. "
            "Answer the query accurately and concisely using ONLY the provided context below. "
            "If the context does not contain enough information to answer, state exactly: "
            "'I do not have enough relevant context to answer.'"
        )
        user_prompt = f"Context:\n{context_block}\n\nQuery: {query}"

        response = self.groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
            max_tokens=80
        )
        
        llm_latency = (time.perf_counter() - start_time) * 1000
        answer = response.choices[0].message.content.strip()
        return answer, llm_latency

    def run_pipeline(self, audio_bytes: bytes = None, text_query: str = None) -> dict:
        """Main orchestration interface with full sub-step telemetry logging."""
        telemetry = {}
        total_start = time.perf_counter()

        # 1. Speech-To-Text / Input Handling
        if audio_bytes:
            query, stt_ms = self.transcribe_audio_bytes(audio_bytes)
            telemetry["stt_latency_ms"] = round(stt_ms, 2)
        else:
            query = text_query or ""
            telemetry["stt_latency_ms"] = 0.0

        telemetry["query_text"] = query

        # 2. Pre-Retrieval Security Guardrail Check
        if not query or not self.pre_retrieval_guardrail(query):
            telemetry["total_latency_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
            return {
                "answer": "Query rejected by security guardrails.",
                "telemetry": telemetry
            }

        # 3. FAISS Retrieval & Relevance Thresholding
        retrieved_docs, max_score, retrieval_ms = self.retrieve_context(query)
        telemetry["retrieval_latency_ms"] = round(retrieval_ms, 2)
        telemetry["top_similarity_score"] = round(max_score, 4)

        # Grounding Guardrail: Cosine score < 0.50 means no matching context exists
        if max_score < 0.50:
            telemetry["total_latency_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
            return {
                "answer": "I do not have enough relevant context to answer.",
                "retrieved_context": [],
                "telemetry": telemetry
            }

        # 4. LLM Response Generation
        answer, llm_ms = self.generate_answer(query, retrieved_docs)
        telemetry["llm_latency_ms"] = round(llm_ms, 2)

        total_latency = (time.perf_counter() - total_start) * 1000
        telemetry["total_latency_ms"] = round(total_latency, 2)

        return {
            "answer": answer,
            "retrieved_context": retrieved_docs,
            "telemetry": telemetry
        }


# ==========================================
# LATENCY PROFILER & BENCHMARKING SUITE
# ==========================================
if __name__ == "__main__":
    SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "YOUR_SARVAM_KEY_HERE")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "YOUR_GROQ_KEY_HERE")

    # Instantiate Harness
    harness = ModelHarness(
        index_path="vector_store/faiss_index.bin",
        docs_path="vector_store/documents.pkl",
        sarvam_key=SARVAM_API_KEY,
        groq_key=GROQ_API_KEY
    )

    # Benchmark dataset to compute P50, P70, P100 metrics
    benchmark_queries = [
        "What is a corporation?",
        "Define financial assets",
        "How do cell membranes function?",
        "What is the definition of photosynthesis?",
        "Explain basic rules of football"
    ] * 10  # 50 total runs

    print("\n[Profiler] Executing 50-run latency benchmark...")
    latencies = []
    
    for q in benchmark_queries:
        res = harness.run_pipeline(text_query=q)
        latencies.append(res["telemetry"]["total_latency_ms"])

    latencies.sort()
    p50 = np.percentile(latencies, 50)
    p70 = np.percentile(latencies, 70)
    p100 = np.percentile(latencies, 100)

    print("\n" + "="*45)
    print("      MODELHARNESS LATENCY ANALYTICS       ")
    print("="*45)
    print(f" Total Runs Executed : {len(latencies)}")
    print(f" P50 Latency (Median): {p50:.2f} ms")
    print(f" P70 Latency         : {p70:.2f} ms")
    print(f" P100 Latency (Max)  : {p100:.2f} ms")
    print("="*45)