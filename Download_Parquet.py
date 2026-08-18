
from dotenv import load_dotenv
import os
# Load variables from .env into environment
load_dotenv()

# Access your token
hf_token = os.getenv("HF_Token")
# pyrefly: ignore [missing-import]
from huggingface_hub import hf_hub_download

# Define destination directory and filename
save_dir = "validation"
filename = "hinval.parquet"
repo_id = "ai4bharat/MSMARCO-XI"

os.makedirs(save_dir, exist_ok=True)
target_path = os.path.join(save_dir, filename)

print(f"Downloading {filename} from {repo_id}...")

# Download parquet file directly to local directory
downloaded_path = hf_hub_download(
    repo_id=repo_id,
    filename=f"validation/{filename}",
    repo_type="dataset",
    local_dir=".",
    local_dir_use_symlinks=False
)

file_size_mb = os.path.getsize(target_path) / (1024 * 1024)
print(f"Download complete! File saved to: {target_path}")
print(f"File Size: {file_size_mb:.2f} MB")