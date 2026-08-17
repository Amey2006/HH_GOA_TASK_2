import os
import pickle
import time
import numpy as np
import faiss
import torch
from dotenv import load_dotenv
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer, AutoModelForCausalLM

load_dotenv()

INDEX_PATH = "vector_store/faiss_index.bin"
DOCUMENTS_PATH = "vector_store/documents.pkl"
ONNX_MODEL_DIR = "vector_store/onnx_bge"

# Local LLM Configuration
LOCAL_MODEL_NAME = "LiquidAI/LFM2.5-350M"

class LocalOptimizedFastRAG:
    def __init__(self):
        # 1. FAISS Store
        self.index = faiss.read_index(INDEX_PATH)
        with open(DOCUMENTS_PATH, "rb") as f:
            self.documents = pickle.load(f)["documents"]

        # 2. CPU-Optimized ONNX Embedder
        self.embed_tokenizer = AutoTokenizer.from_pretrained(ONNX_MODEL_DIR)
        self.embedder = ORTModelForFeatureExtraction.from_pretrained(
            ONNX_MODEL_DIR, 
            provider="CPUExecutionProvider"
        )

        # 3. Local LLM Setup (Runs on CUDA GPU if available)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Init] Loading local model '{LOCAL_MODEL_NAME}' onto {self.device.upper()}...")
        
        self.llm_tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            LOCAL_MODEL_NAME,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        if self.device == "cpu":
            self.llm_model.to(self.device)

    def embed_query(self, text: str) -> np.ndarray:
        inputs = self.embed_tokenizer(text, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = self.embedder(**inputs)
        
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        norm = np.linalg.norm(embedding, axis=1, keepdims=True)
        return (embedding / np.maximum(norm, 1e-12)).astype("float32")

    def run_benchmark_query(self, query: str) -> dict:
        t_start = time.perf_counter()
        
        # Retrieval Stage
        q_vec = self.embed_query(query)
        scores, indices = self.index.search(q_vec, k=1)
        t_retrieval = (time.perf_counter() - t_start) * 1000

        context = self.documents[indices[0][0]] if indices[0][0] >= 0 else ""

        # Local LLM Generation Stage
        t_llm_start = time.perf_counter()
        messages = [
            {"role": "system", "content": "Answer in one sentence using context only."},
            {"role": "user", "content": f"Context: {context}\nQ: {query}"}
        ]
        
        # Apply chat template and disable default thinking mode for standard inference speed
        prompt_text = self.llm_tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True,
            # enable_thinking=False
        )
        model_inputs = self.llm_tokenizer([prompt_text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.llm_model.generate(
                **model_inputs,
                max_new_tokens=30,
                temperature=0.7,
                top_p=0.8,
                pad_token_id=self.llm_tokenizer.eos_token_id
            )

        t_llm = (time.perf_counter() - t_llm_start) * 1000
        t_total = (time.perf_counter() - t_start) * 1000

        # Decode output tokens excluding input prompt
        generated_tokens = output_ids[0][model_inputs.input_ids.shape[1]:]
        response_text = self.llm_tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return {
            "retrieval_ms": round(t_retrieval, 2),
            "ttft_ms": round(t_llm, 2),  # Local non-streaming batch generation maps LLM execution to latency
            "llm_ms": round(t_llm, 2),
            "total_ms": round(t_total, 2)
        }

def print_latency_report(metrics: list[dict]):
    totals = [m["total_ms"] for m in metrics]
    retrievals = [m["retrieval_ms"] for m in metrics]
    llms = [m["llm_ms"] for m in metrics]

    print("\n" + "=" * 55)
    print("           LOCAL BENCHMARK LATENCY PROFILE (ms)")
    print("=" * 55)
    print(f"Metric        | P50    | P70    | P95    | P100")
    print("-" * 55)
    for name, data in [("Total", totals), ("Retrieval", retrievals), ("LLM", llms)]:
        p50, p70, p95, p100 = np.percentile(data, [50, 70, 95, 100])
        print(f"{name:<13} | {p50:<6.2f} | {p70:<6.2f} | {p95:<6.2f} | {p100:<6.2f}")
    print("=" * 55)

if __name__ == "__main__":
    harness = LocalOptimizedFastRAG()
    test_queries = [
        "What is a corporation?",
        "Define financial assets",
        "Explain fast food corporations"
    ] * 3

    # Warmup query to compile PyTorch execution graphs
    harness.run_benchmark_query("Warmup query")

    # Run latency benchmark suite
    results = [harness.run_benchmark_query(q) for q in test_queries]
    print_latency_report(results)