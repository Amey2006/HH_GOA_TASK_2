import os
# import time
# import torch
# import pandas as pd
# import numpy as np
# import faiss
# from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
# # Load variables from .env into environment
load_dotenv()

# # Access your token
hf_token = os.getenv("HF_Token")
os.environ["HF_TOKEN"] = hf_token
# # 1. Automatic Hardware Selection
# cuda_available = (
#     torch.cuda.is_available()
#     and torch.version.cuda is not None
# )

# embedding_device = "cuda" if cuda_available else "cpu"

# print(f"Embedding Engine running on: {embedding_device.upper()}")
# print(f"PyTorch version: {torch.__version__}")
# print(f"PyTorch CUDA build: {torch.version.cuda}")

# if embedding_device == "cuda":
#     print(f"GPU Detected: {torch.cuda.get_device_name(0)}")

# # 2. Extract Passages from Validation Parquet
# df = pd.read_parquet('validation/hinval.parquet').head(5000)

# documents, metadatas = [], []

# for idx, row in df.iterrows():
#     eng_passages = row['passages'].get('English_passages', [])
#     is_selected = row['passages'].get('is_selected', [])
#     q_id = row.get('query_id', idx)
    
#     for i, text in enumerate(eng_passages):
#         if not text or not text.strip(): continue
#         selected_flag = is_selected[i] if i < len(is_selected) else 0
        
#         # Strategy A: Fixed-Size Overlapping
#         if len(text) > 250:
#             for start in range(0, len(text), 220):
#                 documents.append(text[start:start + 250])
#                 metadatas.append({"query_id": q_id, "strategy": "fixed_overlap", "is_selected": selected_flag})
#         else:
#             # Strategy B: Semantic Boundary
#             documents.append(text)
#             metadatas.append({"query_id": q_id, "strategy": "semantic_sentence", "is_selected": selected_flag})
        
#         # Strategy C: Metadata Enrichment
#         if selected_flag == 1:
#             documents.append(f"[Lang: En | Parent_QID: {q_id} | Relevant: True] -> {text}")
#             metadatas.append({"query_id": q_id, "strategy": "metadata_enriched", "is_selected": selected_flag})

# print(f"Total Processed Chunks: {len(documents)}")

# # 3. Fast Vector Encoding on GPU
# embedder = SentenceTransformer('BAAI/bge-small-en-v1.5', device=embedding_device)

# start_time = time.time()
# embeddings = embedder.encode(
#     documents, 
#     batch_size=32 if embedding_device == "cpu" else 512, 
#     show_progress_bar=True, 
#     normalize_embeddings=True,
#     convert_to_numpy=True
# )
# print(f"Embedding completed in {time.time() - start_time:.2f} seconds.")

# # 4. Ultra-Fast CPU Vector Index for Sub-2ms Queries
# dimension = embeddings.shape[1]
# index = faiss.IndexFlatIP(dimension)
# index.add(np.array(embeddings).astype('float32'))

# print(f"FAISS RAM Index Ready! Total Vectors: {index.ntotal}")
# import os
import time
import pickle
import torch
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# 1. Automatic Hardware Selection
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Embedding Engine running on: {device.upper()}")

# 2. Extract Passages from Validation Parquet
df = pd.read_parquet('validation/hinval.parquet').head(5000)

documents, metadatas = [], []

for idx, row in df.iterrows():
    eng_passages = row['passages'].get('English_passages', [])
    is_selected = row['passages'].get('is_selected', [])
    q_id = row.get('query_id', idx)
    
    for i, text in enumerate(eng_passages):
        if not text or not text.strip(): continue
        selected_flag = is_selected[i] if i < len(is_selected) else 0
        
        # Strategy A: Fixed-Size Overlapping
        if len(text) > 250:
            for start in range(0, len(text), 220):
                documents.append(text[start:start + 250])
                metadatas.append({"query_id": q_id, "strategy": "fixed_overlap", "is_selected": selected_flag})
        else:
            # Strategy B: Semantic Boundary
            documents.append(text)
            metadatas.append({"query_id": q_id, "strategy": "semantic_sentence", "is_selected": selected_flag})
        
        # Strategy C: Metadata Enrichment
        if selected_flag == 1:
            documents.append(f"[Lang: En | Parent_QID: {q_id} | Relevant: True] -> {text}")
            metadatas.append({"query_id": q_id, "strategy": "metadata_enriched", "is_selected": selected_flag})

print(f"Total Processed Chunks: {len(documents)}")

# 3. Fast Vector Encoding on GPU
embedder = SentenceTransformer('BAAI/bge-small-en-v1.5', device=device)

start_time = time.time()
embeddings = embedder.encode(
    documents, 
    batch_size=512 if device == 'cuda' else 128, 
    show_progress_bar=True, 
    normalize_embeddings=True
)
print(f"Embedding completed in {time.time() - start_time:.2f} seconds.")

# 4. CPU Vector Index Creation
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(np.array(embeddings).astype('float32'))

# 5. SAVE INDEX AND METADATA TO DISK
os.makedirs("vector_store", exist_ok=True)

# Save FAISS Index
faiss.write_index(index, "vector_store/faiss_index.bin")

# Save Text Chunks & Metadata Mapping
with open("vector_store/documents.pkl", "wb") as f:
    pickle.dump({"documents": documents, "metadatas": metadatas}, f)

print("FAISS Index & Metadata saved successfully to folder 'vector_store/'!")


#=====================================  Embedding Loading Script  ==========================================#
# import time
# import faiss
# import pickle

# # Instant Load (< 0.2 seconds)
# start = time.time()

# index = faiss.read_index("vector_store/faiss_index.bin")
# with open("vector_store/documents.pkl", "rb") as f:
#     data = pickle.load(f)

# documents = data["documents"]
# metadatas = data["metadatas"]

# print(f"Loaded {index.ntotal} vectors from disk in {time.time() - start:.3f} seconds!")