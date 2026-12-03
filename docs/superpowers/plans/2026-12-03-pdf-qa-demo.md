# PDF Q&A Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A client-facing Streamlit app where a visitor uploads their own PDF, asks questions, and gets a Groq-generated answer with the cited source passages. The app is deployed publicly on Hugging Face Spaces and written up as a one-page case study.

**Architecture:** A new `demo_core.py` holds pure, testable logic. It reuses the repo's tuned pipeline: `campus_pipeline.chunk_campus_docs` (512/128 splitter), `embedder.retrieve` and the `config.py` constants, and builds an in-memory FAISS index per upload instead of writing to disk. `demo_app.py` is a thin Streamlit UI over `demo_core`. The deployment target is a Docker-SDK Hugging Face Space that copies only the demo files.

**Tech Stack:** Python 3.11+, Streamlit, pypdf, langchain-text-splitters, sentence-transformers (`all-MiniLM-L6-v2`), faiss-cpu, groq SDK, pytest (+ fpdf2 for test fixtures), and Streamlit's `AppTest` for UI tests.

**Spec:** the user's portfolio plan (chat, 2026-12-03), restated here:
1. `demo_app.py`: upload PDF → ask → answer + source passages; reuse chunker and embedder.
2. Deploy to HF Spaces, with `GROQ_API_KEY` stored in Space secrets, never in code, and `.env` gitignored.
3. A one-page case study (problem, approach, Hit@5 0.9833 / MRR 0.8809, improvements) with screenshots and a 2-minute recording.
4. No SASTRA PDFs in the demo; visitors upload their own, and screenshots use a public document.
5. A per-session question limit to protect the Groq key.

## Global Constraints

- Retrieval config is copied from `config.py`, never duplicated: `BEST_CHUNK_SIZE=512`, `BEST_OVERLAP=128`, `BEST_EMBEDDING_MODEL="all-MiniLM-L6-v2"`, `RETRIEVAL_TOP_K=5`, `GROQ_MODEL`.
- The Groq key is read only from `os.environ["GROQ_API_KEY"]`. Nothing key-like appears in code, tests or commits.
- No file from `data/campus/` is imported, bundled, copied to the Space or shown in screenshots.
- Limits (in `demo_core.py`): `MAX_PDF_MB = 10`, `MAX_PAGES = 100`, `MAX_QUESTIONS_PER_SESSION = 10`, `MIN_SCORE = 0.25` (cosine; tune on the demo doc in Task 5 and record the final value).
- The existing `requirements.txt` is **UTF-16**, which pip on HF may choke on. The demo gets its own UTF-8 `requirements-demo.txt`. Don't touch the old file.
- All work goes on branch `demo-app`. Existing research files are not modified, except for a link added to `README.md` in Task 6.

## Review Focus

1. **Scanned / image-only PDF** (no extractable text) → a clear "this PDF has no selectable text (scanned?)" message, never an empty index or crash. Owned by Task 1.
2. **Encrypted or corrupt PDF** → a friendly error, no traceback. Owned by Task 1.
3. **Question the document can't answer** → "I couldn't find that in the document", with no LLM call and no hallucinated answer. Owned by Tasks 2–3.
4. **Groq failure** (missing key, rate limit, network) → an in-app message that doesn't count against the visitor's limit. Owned by Task 4.
5. **New upload mid-session** → old index and chat are discarded, and answers never cite the previous file. Owned by Task 4.

---

### Task 1: PDF ingestion with guardrails

**Files:**
- Create: `demo_core.py`, `requirements-demo.txt`, `requirements-dev.txt`, `tests/__init__.py`, `tests/conftest.py`, `tests/test_demo_core.py`

**Interfaces:**
- Produces: `class PdfError(ValueError)` (message is user-facing); `extract_pages(pdf_bytes: bytes, filename: str) -> list[dict]` returning dicts shaped exactly like `campus_pipeline.load_campus_pdfs` output: `{doc_id, text, source_file, page_number}`; constants `MAX_PDF_MB, MAX_PAGES, MAX_QUESTIONS_PER_SESSION, MIN_SCORE`.
- Fixture `make_pdf(pages: list[str]) -> bytes` in `conftest.py` (fpdf2). An empty string makes a blank page.

- [ ] **Step 1:** `git checkout -b demo-app`. Write `requirements-demo.txt` (streamlit, pypdf, langchain-text-splitters, sentence-transformers, faiss-cpu, groq, python-dotenv; pin to the versions in the old `requirements.txt`) and `requirements-dev.txt` (`-r requirements-demo.txt`, pytest, fpdf2). Install both.
- [ ] **Step 2: Write failing tests** in `tests/test_demo_core.py`:
  - `test_extract_pages_returns_campus_shape`: given `make_pdf(["Refunds take 14 days.", "Contact support."])`, the result has length 2, `[0]["page_number"] == 1`, `"14 days" in [0]["text"]`, `[0]["source_file"] == "a.pdf"`, `[0]["doc_id"] == "a.pdf_p1"`.
  - `test_blank_pages_skipped`: `make_pdf(["Hello", ""])` → length 1.
  - `test_no_text_raises`: `make_pdf(["", ""])` → `PdfError`, with message containing `"no selectable text"`.
  - `test_corrupt_raises`: `b"not a pdf"` → `PdfError`.
  - `test_encrypted_raises`: a PDF encrypted via `pypdf.PdfWriter.encrypt("pw")` → `PdfError`, with message containing `"password"`.
  - `test_too_many_pages_raises`: `MAX_PAGES + 1` pages → `PdfError`.
  - `test_too_large_raises`: `b"x" * (MAX_PDF_MB * 1024 * 1024 + 1)` → `PdfError` (checked before parsing).
- [ ] **Step 3:** Run `pytest tests/test_demo_core.py -v` and confirm it fails (ImportError).
- [ ] **Step 4:** Implement `extract_pages` with `pypdf.PdfReader(io.BytesIO(...))`. Wrap any `pypdf` exception in `PdfError`, and check `reader.is_encrypted` before reading pages.
- [ ] **Step 5:** Run `pytest tests/test_demo_core.py -v` and confirm all tests pass.
- [ ] **Step 6:** Commit: `feat(demo): PDF ingestion with size/page/encryption guards`.

### Task 2: In-memory index and thresholded search

**Files:**
- Modify: `demo_core.py`, `tests/test_demo_core.py`

**Interfaces:**
- Consumes: `extract_pages`; `campus_pipeline.chunk_campus_docs(docs) -> list[dict]`; `embedder.retrieve(query, index, chunks, model, top_k) -> list[dict]` (adds `score`, `rank`).
- Produces: `load_model() -> SentenceTransformer` (uses `BEST_EMBEDDING_MODEL`); `build_index(pages: list[dict], model) -> tuple[faiss.IndexFlatIP, list[dict]]` (chunks + index, normalized IP like `embedder.py`, nothing written to disk); `search(query: str, index, chunks, model, top_k: int = RETRIEVAL_TOP_K) -> list[dict]` (drops results with `score < MIN_SCORE`).

- [ ] **Step 1: Write failing tests**, using a module-scoped `model` fixture that calls `load_model()` once:
  - `test_search_finds_relevant_page`: a 3-page PDF (refund policy / office hours / shipping). The query "how long do refunds take" gives `[0]["page_number"] == 1`, and `[0]` carries a `score` key and a `source_file` key.
  - `test_search_irrelevant_returns_empty`: the same PDF with the query "quantum chromodynamics gluon confinement" gives `[]`.
  - `test_build_index_writes_nothing`: run in `tmp_path` as cwd; afterwards `os.listdir(tmp_path) == []`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement the three functions. Reuse `chunk_campus_docs` and `retrieve` as-is; importing them must not read `data/campus/`.
- [ ] **Step 4:** Run the tests and confirm they pass. If `test_search_irrelevant_returns_empty` fails on the threshold, print the scores and adjust `MIN_SCORE`, keeping test 1 passing. Note the value in the commit message.
- [ ] **Step 5:** Commit: `feat(demo): in-memory FAISS index with relevance threshold`.

### Task 3: Grounded answer generation

**Files:**
- Modify: `demo_core.py`, `tests/test_demo_core.py`

**Interfaces:**
- Produces: `NOT_FOUND = "I couldn't find that in the document."`; `build_messages(question: str, passages: list[dict]) -> list[dict]` (Groq chat format: a system message telling the model to answer only from the numbered passages, cite them as `[n]`, and reply `NOT_FOUND` verbatim if they don't contain the answer; a user message listing passages as `[n] (p.<page_number>) <text>`, then the question); `answer(question: str, passages: list[dict], client) -> str` (where `client` has a groq-SDK shape: `client.chat.completions.create(model=GROQ_MODEL, messages=..., temperature=0)`).

- [ ] **Step 1: Write failing tests** with a `FakeClient` that records calls and returns a canned completion:
  - `test_answer_no_passages_skips_llm`: `answer("q", [], fake)` returns `NOT_FOUND`, and `fake.calls == 0`.
  - `test_answer_calls_groq_with_passages`: with 2 passages the result is the canned text, `calls == 1`, `kwargs["model"] == GROQ_MODEL` and `kwargs["temperature"] == 0`.
  - `test_build_messages_numbers_and_pages`: the user content contains `"[1] (p.3)"` and `"[2] (p.7)"` and ends with the question. The system content contains `NOT_FOUND`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Let Groq exceptions propagate, because the UI decides what to show (Task 4).
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5:** Commit: `feat(demo): grounded Groq answers with citations`.

### Task 4: Streamlit UI with session limit

**Files:**
- Create: `demo_app.py`, `tests/test_demo_app.py`

**Interfaces:**
- Consumes: everything from Tasks 1–3.
- Session state keys: `file_hash: str | None`, `index`, `chunks`, `history: list[dict]` (`{question, answer, passages}`), `questions_used: int`.
- Testability seam: `get_client()` in `demo_app.py` returns `groq.Groq(api_key=os.environ["GROQ_API_KEY"])`, or `None` if the variable is unset. Tests monkeypatch `demo_core.answer` and `demo_core.load_model` to avoid the network and the model download.

Layout: a title plus a one-line pitch, `st.file_uploader(type="pdf")`, then a status line ("Indexed N pages → M chunks"), then `st.chat_input`. Each answer is followed by a "Sources" expander listing each passage's page number, score (2 dp) and text. The sidebar shows "Questions left: X/10" and a short "How it works" with the benchmark numbers. Cache the model with `@st.cache_resource`. Rebuild the index only when the upload's sha256 changes, and reset `history` when it does.

- [ ] **Step 1: Write failing tests** using `streamlit.testing.v1.AppTest.from_file("demo_app.py")`:
  - `test_missing_key_shows_error`: with `GROQ_API_KEY` unset, the app runs and `at.error` mentions `GROQ_API_KEY`; no exception.
  - `test_limit_blocks_after_max`: with `questions_used = MAX_QUESTIONS_PER_SESSION` preset in session state and an index present, submitting a chat message doesn't call `answer`, and `at.warning` mentions the limit.
  - `test_groq_error_not_counted`: `answer` raises `groq.RateLimitError`; `at.warning`/`at.error` shows a "busy, try again" message and `questions_used` is unchanged.
  - `test_new_upload_resets_history`: with history preset and `file_hash="old"`, a different upload empties `history`. (If `AppTest` can't drive `file_uploader` in this Streamlit version, extract `on_new_upload(state: dict, file_bytes: bytes, name: str) -> None` and unit-test that instead.)
  - `test_not_found_counts_but_no_sources`: `search` returns `[]`, so the answer shows `NOT_FOUND`, `questions_used` increments, and no "Sources" expander is rendered.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `demo_app.py`. `PdfError` → `st.error(str(e))`. Catch `groq.RateLimitError`/`APIConnectionError` → "busy, try again"; catch `groq.AuthenticationError` → "server misconfigured". Increment `questions_used` only after a successful `answer`, or after a `NOT_FOUND` short-circuit.
- [ ] **Step 4:** Run `pytest -v` and confirm the whole suite passes.
- [ ] **Step 5: Manual check:** `GROQ_API_KEY=... streamlit run demo_app.py`. Upload the public demo doc (NIST AI RMF 1.0, a US-government public-domain PDF: https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) and ask 3 questions: one answerable, one with an answer spread across pages, one off-topic. Check the off-topic one returns `NOT_FOUND`.
- [ ] **Step 6:** Commit: `feat(demo): Streamlit PDF Q&A app with per-session limit`.

### Task 5: Deploy to Hugging Face Spaces

**Files:**
- Create: `deploy/space/Dockerfile`, `deploy/space/README.md` (HF front-matter), `deploy/build_space.sh`

**Interfaces:**
- `deploy/build_space.sh <out_dir>` copies exactly `demo_app.py demo_core.py campus_pipeline.py embedder.py config.py requirements-demo.txt` plus `deploy/space/*` into `<out_dir>`, then fails if anything under `data/`, `.env` or `*.pdf` ended up in `<out_dir>`.

- [ ] **Step 1:** Write the `Dockerfile`: `python:3.11-slim`, install the CPU-only torch wheel first (`--index-url https://download.pytorch.org/whl/cpu`) to keep the image small, then `pip install -r requirements-demo.txt`. Pre-download MiniLM at build time (`python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"`), run as a non-root user with UID 1000, and finish with `CMD streamlit run demo_app.py --server.port 7860 --server.address 0.0.0.0`. The `README.md` front-matter sets `sdk: docker` and `app_port: 7860`. Before relying on this, check HF's current docs: Streamlit Spaces have moved to Docker templates, and the free CPU tier's RAM should be confirmed.
- [ ] **Step 2:** Run `bash deploy/build_space.sh /tmp/space && ls /tmp/space` and confirm the 6 files plus the Dockerfile/README are present, with no PDFs.
- [ ] **Step 3:** Run `docker build /tmp/space` locally (if Docker is available) and run it with `-e GROQ_API_KEY`. Confirm the upload-and-ask flow works on `localhost:7860`.
- [ ] **Step 4 (user):** Create the Space on huggingface.co (Docker SDK, public) and add `GROQ_API_KEY` under Settings → Variables and secrets → **Secret**. Push the `/tmp/space` contents to the Space's git repo.
- [ ] **Step 5:** Verify live. Upload the NIST PDF, ask the 3 Task 4 questions, and send 11 questions to confirm the limit kicks in. Record the cold-start time and the final `MIN_SCORE` in `report_notes.md`.
- [ ] **Step 6:** Commit: `chore(demo): HF Spaces Docker deploy`.

### Task 6: Case study

**Files:**
- Create: `docs/case_study.md`, `docs/img/` (screenshots)
- Modify: `README.md` (add a "Live demo" link and a case-study link at the top)

- [ ] **Step 1:** Write `docs/case_study.md` (≤1 page) with these sections:
  - **Problem:** RAG defaults are never measured.
  - **Approach:** a 27-config ablation over chunk size, overlap and embedder, then a reranker test, ending at 512/128 + MiniLM.
  - **Results:** a table with SciFact numbers taken from `results/` and campus Hit@5 **0.9833** / MRR **0.8809** (from `results/week6_campus_summary.json`).
  - **The demo:** live link and architecture in one sentence.
  - **What I'd improve:** hybrid BM25 + dense retrieval, OCR for scanned PDFs, streaming answers, and an eval harness for uploaded docs.
- [ ] **Step 2:** Take 3 screenshots using only the NIST PDF: upload, an answer with the sources expanded, and the limit message. Save them to `docs/img/`.
- [ ] **Step 3 (user):** Record a 2-minute screen recording (upload → 2 questions → sources → off-topic `NOT_FOUND`) and link it in the case study.
- [ ] **Step 4:** Verify that every number in `case_study.md` matches a file in `results/` (`grep` each one).
- [ ] **Step 5:** Commit: `docs: client-facing case study and demo link`.
