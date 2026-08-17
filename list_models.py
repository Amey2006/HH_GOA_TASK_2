import os
import httpx
from dotenv import load_dotenv

load_dotenv()

CEREBRAS_BASE_URL = "https://api.deepinfra.com/v1/openai"
API_KEY = os.getenv("DEEPINFRA_API_KEY")

def list_models():
    resp = httpx.get(
        f"{CEREBRAS_BASE_URL}/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=10,
    )
    print("Status:", resp.status_code)
    print(resp.text)

if __name__ == "__main__":
    list_models()