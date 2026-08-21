"""
scripts/check_setup.py
------------------------
Run this right after filling in .env, before starting the server. It checks
everything that commonly breaks -- missing keys, a Groq model ID your key
can't actually use, a missing FAISS index -- in a few seconds, with a
specific PASS/FAIL per item, instead of you discovering it mid-request
buried in a guardrail refusal.

    python scripts/check_setup.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import settings


def check_env() -> bool:
    ok = True
    if not settings.sarvam_api_key:
        print("FAIL  SARVAM_API_KEY is not set in .env")
        ok = False
    else:
        print("OK    SARVAM_API_KEY is set")
    if not settings.groq_api_key:
        print("FAIL  GROQ_API_KEY is not set in .env")
        ok = False
    else:
        print("OK    GROQ_API_KEY is set")
    return ok


def check_index() -> bool:
    if (settings.index_dir / "index.faiss").exists():
        print(f"OK    FAISS index found at {settings.index_dir}")
        return True
    print(f"FAIL  No FAISS index at {settings.index_dir} -- run: python scripts/build_index.py")
    return False


def check_groq() -> bool:
    from groq import Groq

    client = Groq(api_key=settings.groq_api_key)

    try:
        models = client.models.list()
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  Could not reach Groq / list models: {e}")
        return False

    available = {m.id for m in models.data}
    print(f"OK    Connected to Groq. {len(available)} model(s) available to this key.")

    ok = True
    for label, model_id in (
        ("GROQ_PRIMARY_MODEL", settings.groq_primary_model),
        ("GROQ_FALLBACK_MODEL", settings.groq_fallback_model),
    ):
        if model_id in available:
            print(f"OK    {label}='{model_id}' is available")
        else:
            print(f"FAIL  {label}='{model_id}' is NOT in your account's model list")
            ok = False

    if not ok:
        print("\n      Available models -- put one of these in .env instead:")
        for m in sorted(available):
            print(f"        - {m}")
        return False

    # models.list() only proves the model EXISTS; a real generation call also
    # catches quota limits, org-level model restrictions, etc.
    try:
        resp = client.chat.completions.create(
            model=settings.groq_primary_model,
            messages=[{"role": "user", "content": "Reply with exactly one word: ok"}],
            max_tokens=5,
        )
        text = resp.choices[0].message.content.strip()
        print(f"OK    Test generation with '{settings.groq_primary_model}' succeeded: {text!r}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  Test generation with '{settings.groq_primary_model}' failed: {e}")
        return False

    return True


def check_sarvam() -> bool:
    from sarvamai import SarvamAI

    client = SarvamAI(api_subscription_key=settings.sarvam_api_key)
    try:
        resp = client.text.translate(
            input="Hello, how are you?",
            source_language_code="en-IN",
            target_language_code="hi-IN",
            model=settings.sarvam_translate_model,
        )
        translated = getattr(resp, "translated_text", "")
        print(f"OK    Sarvam translate test succeeded: {translated!r}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  Sarvam translate test failed: {e}")
        return False


def main():
    print("=== Voice RAG setup check ===\n")

    print("-- .env --")
    env_ok = check_env()

    print("\n-- Index --")
    index_ok = check_index()

    print("\n-- Groq --")
    groq_ok = check_groq() if settings.groq_api_key else False

    print("\n-- Sarvam --")
    sarvam_ok = check_sarvam() if settings.sarvam_api_key else False

    print("\n" + "=" * 40)
    if env_ok and index_ok and groq_ok and sarvam_ok:
        print("All checks passed. Start the server with:")
        print("  uvicorn backend.main:app --reload --port 8000")
        sys.exit(0)
    else:
        print("Some checks FAILED -- fix the lines above before starting the server.")
        sys.exit(1)


if __name__ == "__main__":
    main()
