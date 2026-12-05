# 📊 FinSight-OS — Multimodal Financial Intelligence (Streamlit)

Evidence-grounded Q&A over financial documents, with provenance for every answer.

- **Ingestion:** PDF (incl. scanned), DOCX, XLSX/XLS, CSV, TXT, PNG/JPG/WEBP/TIFF · OCR (Tesseract) · PDF table extraction
- **Hybrid retrieval:** FAISS dense (`bge-small-en-v1.5`) + BM25 + optional cross-encoder reranking
- **LLM backends:** hosted OpenAI-compatible API · local Hugging Face model (GPU) · retrieval-only (no LLM)
- **Analytics:** ratio calculator (growth, margins, ROE/ROA, D/E, current ratio, CAGR, FCF) + rule-based risk screen
- **SQL workbench:** read-only, sandboxed DuckDB over uploaded CSV/XLSX
- **Audit:** downloadable ingestion manifest and query log
- **Optional (GPU):** Qwen2.5-VL chart understanding, QLoRA fine-tuning script

## Project layout
```
app.py                  Streamlit UI
finsight/               parser · chunking · retrieval · llm · vision · rag · analytics · sql_engine
finetune/               optional QLoRA script + starter dataset (GPU only)
tests/                  pytest suite (no model downloads needed)
requirements.txt        CPU deployment deps      packages.txt  → tesseract-ocr (apt)
requirements-gpu.txt    optional local LLM / vision / fine-tune deps
.streamlit/             config.toml + secrets.toml.example
Dockerfile · .github/workflows/ci.yml
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo.
2. [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo, main file `app.py`. Choose Python 3.12 under *Advanced settings*.
3. In *Advanced settings → Secrets*, paste (see `.streamlit/secrets.toml.example`):
   ```toml
   LLM_API_KEY  = "your_provider_key"
   LLM_BASE_URL = "https://router.huggingface.co/v1"
   LLM_MODEL    = "Qwen/Qwen3-4B-Instruct-2507"
   ```
4. Deploy. `packages.txt` installs Tesseract automatically.

> **Why a hosted LLM?** The notebook ran a 4-bit Qwen model on a Colab GPU. Streamlit Cloud has no GPU and ~1 GB RAM, so
> the cloud app calls any OpenAI-compatible endpoint (Hugging Face Inference Providers, Together, Groq, vLLM, Ollama, OpenAI…).
> With no key set, the app still works in **retrieval-only** mode. To run the original fully-local model, deploy on a GPU host
> (see below).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # also: sudo apt install tesseract-ocr  (or brew install tesseract)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # optional
streamlit run app.py
```

## GPU host (fully local LLM, vision, fine-tuning)
```bash
pip install -r requirements.txt -r requirements-gpu.txt   # use a CUDA build of torch
streamlit run app.py        # "Local Hugging Face model (GPU)" appears in the sidebar
python finetune/train_qlora.py --data finetune/starter_dataset.jsonl --out finetune/adapter
```
Docker: `docker build -t finsight-os . && docker run -p 8501:8501 -e LLM_API_KEY=... finsight-os`

## Tests
```bash
pip install -r requirements-dev.txt && pytest -q
```

## Changes from the Colab notebook
- Colab-only code (`google.colab`, Gradio share link, Drive mount) replaced with Streamlit UI; logic split into a testable package.
- **Per-session isolation:** each browser session gets its own temp workspace, index and audit log (the notebook used one global state).
- Fixed `np` used before import in the tabular parser; fixed a no-op `assert len(chunks) == len(chunks)` (now a real FAISS/chunk consistency check in the *System* tab).
- BM25 tokenization uses regex words (punctuation-safe); BGE query-instruction prefix added for better dense recall.
- Chunker can no longer loop forever if overlap ≥ chunk size; PDF pages are only rendered when OCR/vision needs them (memory).
- SQL workbench is **SELECT-only**, single statement, with DuckDB external file/network access disabled.
- Prompt-injection guard: system prompt tells the model to treat document text as untrusted data.
- Page/row/upload limits for small cloud instances.

## Security & limitations
- No authentication. Anyone with the URL can use the app and your LLM key's quota — keep the repo/app private or add auth
  (e.g. Streamlit's `st.login`, or a reverse proxy) before sharing.
- Do not upload confidential statements to a public deployment. Uploaded files live in a temp directory for the session only.
- OCR/vision output can be wrong; verify material figures against originals. The risk screen uses generic thresholds.
- Not investment advice; not a certified financial system.
