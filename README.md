# Voice RAG Console — HH Goa 2026, Task 2

A voice-enabled RAG pipeline: speak a question in almost any major Indian
language (or English) → Sarvam transcribes + translates it → FAISS retrieves
grounded passages from MS MARCO (in RAM, CPU) → Groq generates a short,
guardrailed answer → the answer comes back in the language you asked in.

```
you speak (Hindi/Tamil/...) → Sarvam Saaras v3 (STT + translate → English)
                                          │
                                          ▼
                              embed query (CPU, in-process)
                                          │
                                          ▼
                         FAISS HNSW search over in-RAM index
                                          │
                              off-topic guardrail check
                                          │
                                          ▼
                    Groq (openai/gpt-oss-20b, JSON-mode, grounded)
                                          │
                              grounding guardrail check
                                          │
                                          ▼
                  Sarvam Mayura (translate answer → your language)
```

---

## 1. Folder structure

```
voice-rag-hhgoa/
├── README.md                 you are here
├── .env.example               copy to .env and fill in your keys
├── requirements.txt
├── Dockerfile                 for free deployment (HF Spaces / Render)
├── data/
│   └── hinval.parquet          <- put your downloaded file here (gitignored)
├── backend/
│   ├── config.py               every tunable setting, read from .env
│   ├── schemas.py               pydantic request/response models
│   ├── chunking.py              4 chunking strategies + adaptive router
│   ├── embeddings.py            sentence-transformers wrapper (GPU/CPU)
│   ├── vector_store.py           FAISS HNSW index + metadata, RAM-resident
│   ├── guardrails.py            input / off-topic / grounding checks
│   ├── retry.py                 small retry-with-backoff helper
│   ├── stt.py                   Sarvam Saaras v3 (speech -> English text)
│   ├── translate.py             Sarvam Mayura (text translation both ways)
│   ├── llm.py                   Groq wrapper, JSON mode, model fallback
│   ├── latency.py                stage timer + P50/P70/P100 store
│   ├── pipeline.py              the harness: wires every stage together
│   ├── main.py                  FastAPI app (this is what you run)
│   └── index/                   FAISS index + metadata (built, gitignored)
├── scripts/
│   ├── build_index.py            offline: parquet -> chunks -> embeddings -> FAISS
│   └── benchmark_latency.py      produces the P50/P70/P100 numbers for submission
├── frontend/
│   └── index.html                single-file UI (served by FastAPI, no build step)
└── results/
    └── latency_benchmark.json    written by benchmark_latency.py
```

Nothing is nested more than one level deeper than it has to be — every file
above does exactly one job, named after that job.

---

## 2. How each task requirement maps to the code

| Requirement | Where |
|---|---|
| Voice → STT → chunking/retrieval → answer | `backend/pipeline.py` (`RAGHarness`) |
| STT via Sarvam or ElevenLabs | `backend/stt.py` — Sarvam Saaras v3, `mode="translate"` |
| Chunking strategy is "vast" | `backend/chunking.py` — passage-level, fixed-size w/ overlap, sentence-window w/ overlap, and embedding-similarity semantic splitting, chosen **adaptively per passage** by length/metadata (see file docstring for the reasoning) |
| <200ms latency | Embeddings + FAISS index live fully in RAM (`backend/main.py` startup, `backend/vector_store.py`); index is `IndexHNSWFlat` for CPU speed at scale. See **§6 "About the 200ms target"** below for what is/isn't included. |
| P50/P70/P100 latency analytics | `scripts/benchmark_latency.py`, also live at `GET /api/latency/stats` and shown in the UI footer |
| Harness (orchestration, retries, structured I/O, error recovery) | `backend/pipeline.py` + `backend/retry.py` + `backend/schemas.py`. Every external call retries with backoff, falls back to a second Groq model, and every failure path returns a valid structured response instead of crashing. |
| Guardrails (off-topic, unsafe input, hallucination) | `backend/guardrails.py` — three checkpoints: input safety, off-topic (retrieval-score threshold), and grounding (LLM self-report + independent lexical-overlap check, both must agree) |

---

## 3. Your strategy, and where it landed

- **English-only knowledge base from `hinval.parquet`** — implemented exactly
  as you described. Every language file in MSMARCO-XI carries the same
  `English_passages` column; `scripts/build_index.py` reads only that column
  and dedupes passages across rows (they repeat a lot), so the index is
  small and fast. See `data/README.md` for the full reasoning.
- **Sarvam for STT** — done, via Saaras v3's `mode="translate"`, which
  transcribes *and* translates to English in one API call (no separate
  translation round-trip for voice input).
- **Embeddings in RAM, FAISS + CPU for search, GPU only for building
  embeddings** — done exactly as specified. `scripts/build_index.py`
  auto-detects a GPU (e.g. free Colab/Kaggle) for the one-off embedding job;
  `backend/main.py` always loads the model on CPU and keeps the whole index
  resident in RAM for the life of the process.
- **Query flow (translate → embed → retrieve → LLM → respond in user's
  language)** — implemented in `backend/pipeline.py`, matching your
  description step for step.
- **Free + fast LLM** — Groq. You mentioned Llama 3.2, which is retired; as
  of this build, **Llama 3.1 8B / 3.3 70B are *also* retired** (Groq
  deprecated them in June 2026). This project defaults to Groq's own
  recommended replacements, `openai/gpt-oss-20b` (primary) and
  `openai/gpt-oss-120b` (fallback) — both free-tier, both fast. **Check
  <https://console.groq.com/docs/models> before you submit** — Groq
  retires free models on short notice and this list will drift again.
- **Only free tools** — Sarvam and Groq both have generous free tiers;
  sentence-transformers, FAISS, FastAPI are all open-source/free; deployment
  target below is a free tier too.

---

## 4. Setup

### 4.1 Install

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4.2 What to put in `.env`

```bash
cp .env.example .env
```

Then open `.env` and fill in exactly two required values:

| Key | Where to get it | Notes |
|---|---|---|
| `SARVAM_API_KEY` | Sign up free at <https://dashboard.sarvam.ai/> → API Keys | Free tier is generous; this is the only key you need for both STT and translation |
| `GROQ_API_KEY` | Sign up free at <https://console.groq.com/keys> | Free tier rate-limits per day/minute — fine for a hackathon demo, not for heavy load |

Everything else in `.env.example` is optional — sensible defaults already
live in `backend/config.py`. You generally shouldn't need to touch them
unless you're tuning retrieval quality or latency.

### 4.3 Put the dataset in place

Copy your already-downloaded `hinval.parquet` into `data/hinval.parquet`.

### 4.4 Build the index (do this once, or whenever you change the dataset/strategy)

```bash
python scripts/build_index.py
```

This reads `data/hinval.parquet`, dedupes passages, chunks them, embeds them
(GPU if you have one, CPU otherwise), and writes the FAISS index +
metadata into `backend/index/`. It prints a summary of how many chunks each
chunking strategy produced — worth screenshotting for your demo video.

Useful flags:
```bash
python scripts/build_index.py --max-rows 2000       # quick test build
python scripts/build_index.py --strategy semantic   # force one strategy to compare
```

### 4.5 Run the server

```bash
uvicorn backend.main:app --reload --port 8000
```

Open <http://localhost:8000> — that's the whole app, frontend included
(FastAPI serves `frontend/index.html` directly).

### 4.6 Run the latency benchmark

```bash
# In-process retrieval-only numbers (what the <200ms target is about):
python scripts/benchmark_latency.py --mode retrieval --num-queries 100

# Real HTTP end-to-end numbers (server must be running separately):
python scripts/benchmark_latency.py --mode end_to_end --num-queries 30
```

Both write a full report to `results/latency_benchmark.json`, and print a
P50/P70/P100 table you can paste straight into your submission.

---

## 5. Deploying for free

**Recommended: Hugging Face Spaces (Docker SDK).** It's genuinely free,
handles the `backend/index/` files fine (well within the free storage
quota), and several other teams doing this exact same task are already
deployed there (search "voice-rag" on HF Spaces if you want to see prior
art) — so it's a known-good path for this specific dataset.

1. Build the index locally first (`python scripts/build_index.py`) — you
   need `backend/index/index.faiss`, `metadata.jsonl`, `build_info.json` to
   exist before you deploy, since the Dockerfile copies them into the image.
2. Create a new Space → SDK: **Docker** → push this repo to it (or connect
   your GitHub repo).
3. In the Space's **Settings → Repository secrets**, add `SARVAM_API_KEY`
   and `GROQ_API_KEY`.
4. That's it — the included `Dockerfile` builds and runs
   `uvicorn backend.main:app` on the port HF Spaces expects.

**Alternative: Render.com free Web Service.** Same Dockerfile works
unchanged — Render sets `$PORT` itself and the `CMD` already respects it.
Add the two keys under Environment in the Render dashboard. Render's free
tier sleeps after inactivity, so your first request after a while will be
slow (cold start) — mention this in your demo video if you use Render.

---

## 6. About the 200ms latency target — read this before you submit

The task says: *"the full process — chunking + vector DB retrieval +
everything through to final output — should complete in under 200ms."*

That's genuinely achievable for the **retrieval pipeline** (embed the query
+ FAISS search + guardrail check), because it never leaves the process —
`scripts/benchmark_latency.py --mode retrieval` will show P100 comfortably
under 200ms on the deduped Hindi-validation-derived index.

It is **not** achievable, for anyone, for the full round trip including
Sarvam STT and Groq generation — those are third-party HTTPS calls, and
network latency to an external API alone is typically 150–800ms *each*, before
the model even runs. A tool claiming a real end-to-end voice-to-answer
response under 200ms including two external API calls would be misrepresenting
its numbers. This project instead reports **both** numbers honestly:

- `retrieval_pipeline_ms` — the number the 200ms target is realistically
  about, and the one the benchmark script validates against 200ms.
- `end_to_end_ms` — the full experience including STT + LLM network time,
  shown in the UI so you can see exactly where the time goes (the
  telemetry strip breaks down every stage).

Say this plainly in your submission/demo video rather than letting a judge
discover it — "our retrieval pipeline meets the <200ms target; end-to-end
voice latency is dominated by third-party STT/LLM network calls, which we
measure and report separately" is a stronger, more credible claim than an
implausible headline number.

---

## 7. Known limitations / things to extend if you have time left

- The unsafe-input guardrail in `backend/guardrails.py` is intentionally a
  small, illustrative pattern list, not a production moderation system —
  swap in a proper moderation API if you want this hardened further.
- Off-topic and grounding thresholds (`OFF_TOPIC_SIMILARITY_THRESHOLD`,
  `GROUNDING_OVERLAP_THRESHOLD` in `.env`) were picked by judgment, not a
  tuning sweep — worth a quick eyeball pass against your own test queries.
- The index is built from the **validation** split only (smaller, fast to
  index). Swap to `hintrain.jsonl`/parquet in `data/README.md`'s loader
  snippet for a bigger knowledge base if latency headroom allows.

---

## 8. Submission checklist (from the task PDF)

- [ ] Fill the submission form: <https://forms.gle/MNvCjcv23Hn2Eeu58>
- [ ] GitHub repo link
- [ ] Live working link (your HF Space / Render URL)
- [ ] 90s team/process video
- [ ] Demo video (end-to-end, show the telemetry strip + a refused/off-topic
      query so the guardrails are visible on camera)
- [ ] Both videos posted on Instagram, X, and LinkedIn, by **every** team
      member, every post tagged **#RAGInGoa**, ≥1 public Instagram account
- [ ] Deadline: **August 22, 2026, 11:59 PM** — no resubmissions
