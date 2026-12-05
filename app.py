"""FinSight-OS — Streamlit app. Run with:  streamlit run app.py"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from finsight.analytics import FinancialAnalytics as FA, FinancialRiskEngine
from finsight.chunking import create_financial_chunks
from finsight.config import CFG, SUPPORTED_EXTENSIONS
from finsight.parser import FinancialDocumentParser, ParseOptions, tesseract_available
from finsight.rag import run_financial_rag
from finsight.retrieval import HybridIndex
from finsight.sql_engine import FinancialSQL, UnsafeSQLError

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

st.set_page_config(page_title="FinSight-OS", page_icon="📊", layout="wide")

BACKEND_API = "Hosted LLM (OpenAI-compatible API)"
BACKEND_LOCAL = "Local Hugging Face model (GPU)"
BACKEND_NONE = "Retrieval only (no LLM)"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def secret(name: str, default: str = "") -> str:
    """Read from Streamlit secrets, then env vars. Never fails if no secrets file exists."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@st.cache_resource(show_spinner="Loading reranker…")
def get_reranker(name: str):
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(name)
    except Exception as e:  # reranking is optional
        logging.warning("Reranker unavailable: %s", e)
        return None


@st.cache_resource(show_spinner="Loading local LLM (first run downloads weights)…")
def get_local_llm(model_name: str):
    from finsight.llm import LocalHFLLM

    return LocalHFLLM(model_name)


@st.cache_resource(show_spinner="Loading vision model…")
def get_vision(model_id: str):
    from finsight.vision import VisionDescriber

    return VisionDescriber(model_id)


def init_state():
    ss = st.session_state
    if "workdir" not in ss:  # per-session sandbox → users never see each other's files
        ss.workdir = Path(tempfile.mkdtemp(prefix="finsight_"))
        (ss.workdir / "docs").mkdir()
    ss.setdefault("index", None)
    ss.setdefault("records", [])
    ss.setdefault("tables", {})
    ss.setdefault("warnings", [])
    ss.setdefault("history", [])
    ss.setdefault("audit", [])
    ss.setdefault("indexed_files", [])


def reset_corpus():
    ss = st.session_state
    shutil.rmtree(ss.workdir, ignore_errors=True)
    for k in ("workdir", "index", "records", "tables", "warnings", "history", "audit", "indexed_files"):
        ss.pop(k, None)
    init_state()


def build_llm(backend: str, api_base: str, api_key: str, api_model: str, local_model: str):
    if backend == BACKEND_API:
        if not api_key:
            st.sidebar.warning("Add an API key (sidebar or Streamlit secrets) to enable the LLM.")
            return None
        from finsight.llm import OpenAICompatibleLLM

        return OpenAICompatibleLLM(api_base, api_key, api_model)
    if backend == BACKEND_LOCAL:
        return get_local_llm(local_model)
    return None


def process_documents(uploaded, ocr: bool, tables: bool, use_vision: bool):
    ss = st.session_state
    docs_dir = ss.workdir / "docs"
    for f in uploaded:
        name = Path(f.name).name  # strip any path components
        if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
            (docs_dir / name).write_bytes(f.getbuffer())

    opts = ParseOptions(ocr=ocr, extract_tables=tables, save_page_images=use_vision)
    parser = FinancialDocumentParser(ss.workdir / "assets", opts)
    with st.status("Processing documents…", expanded=True) as status:
        st.write("Parsing files (text, tables, OCR)…")
        records = parser.parse_directory(docs_dir)

        if use_vision:
            st.write("Running local vision model on pages/images…")
            from finsight.vision import enrich_records

            bar = st.progress(0.0)
            n = enrich_records(records, get_vision(CFG.vision_model), bar.progress)
            st.write(f"Vision enrichment added to {n} page(s)/image(s).")

        chunks = create_financial_chunks(records)
        if not chunks:
            status.update(label="No extractable text found.", state="error")
            ss.warnings = parser.warnings
            return
        st.write(f"Embedding {len(chunks)} chunks and building indexes…")
        bar = st.progress(0.0)
        index = HybridIndex(get_embedder(CFG.embedding_model), get_reranker(CFG.reranker_model))
        index.build(chunks, progress_cb=bar.progress)

        ss.index, ss.records, ss.tables, ss.warnings = index, records, parser.tables, parser.warnings
        ss.indexed_files = sorted(p.name for p in docs_dir.glob("*"))
        status.update(label=f"Indexed {len(chunks)} chunks from {len(records)} records.", state="complete")


def num(label: str, key: str, value: float = 0.0):
    return st.number_input(label, value=value, key=key, format="%.2f")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
init_state()
ss = st.session_state

with st.sidebar:
    st.title("📊 FinSight-OS")
    st.caption("Multimodal financial intelligence · hybrid RAG")

    st.subheader("Language model")
    from finsight.llm import local_backend_available

    backends = [BACKEND_API, BACKEND_NONE] + ([BACKEND_LOCAL] if local_backend_available() else [])
    default_backend = BACKEND_API if secret("LLM_API_KEY") else BACKEND_NONE
    backend = st.selectbox("Backend", backends, index=backends.index(default_backend))
    api_base = api_key = api_model = local_model = ""
    if backend == BACKEND_API:
        api_base = st.text_input("Base URL", secret("LLM_BASE_URL", CFG.default_api_base_url))
        api_model = st.text_input("Model", secret("LLM_MODEL", CFG.default_api_model))
        api_key = st.text_input("API key", secret("LLM_API_KEY"), type="password",
                                help="Kept in this browser session only. Prefer Streamlit secrets for shared apps.")
    elif backend == BACKEND_LOCAL:
        local_model = st.text_input("Model", CFG.local_model)

    st.subheader("Ingestion")
    ocr_on = st.toggle("OCR scanned pages & images", True, disabled=not tesseract_available(),
                       help=None if tesseract_available() else "Tesseract not found (add it to packages.txt).")
    tables_on = st.toggle("Extract PDF tables", True)
    vision_available = local_backend_available()
    vision_on = st.toggle("Local vision model (charts)", False, disabled=not vision_available,
                          help="Needs a CUDA GPU and requirements-gpu.txt.")
    rerank_on = st.toggle("Cross-encoder reranking", True)
    top_k = st.slider("Evidence passages", 3, 12, CFG.hybrid_top_k)

    st.divider()
    if st.button("🗑️ Clear all documents & history", use_container_width=True):
        reset_corpus()
        st.rerun()
    st.caption("⚠️ Not investment advice. Verify OCR/vision values against the originals. "
               "Do not upload confidential data to a public deployment.")

# ----------------------------------------------------------------------------
# Main tabs
# ----------------------------------------------------------------------------
tab_docs, tab_ask, tab_ratios, tab_sql, tab_status = st.tabs(
    ["1 · Documents", "2 · Ask FinSight", "3 · Ratios & Risk", "4 · SQL workbench", "System"])

with tab_docs:
    st.subheader("Upload financial documents")
    st.caption("PDF (incl. scanned), DOCX, XLSX/XLS, CSV, TXT, PNG/JPG/WEBP/TIFF")
    files = st.file_uploader("Files", type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
                             accept_multiple_files=True, label_visibility="collapsed")
    if st.button("Process & index", type="primary", disabled=not files):
        process_documents(files, ocr_on, tables_on, vision_on)
    for w in ss.warnings:
        st.warning(w)
    if ss.index is not None:
        st.success(f"Index ready: {len(ss.index.chunks)} chunks · files: {', '.join(ss.indexed_files)}")
        types = pd.Series([r.get("content_type", "text") for r in ss.records]).value_counts()
        st.bar_chart(types)
        manifest = [{k: r.get(k) for k in ("source", "page", "content_type", "sha256")} for r in ss.records]
        st.download_button("Download ingestion manifest (JSON)",
                           json.dumps({"system": "FinSight-OS", "records": manifest}, indent=2),
                           "ingestion_manifest.json", "application/json")

with tab_ask:
    st.subheader("Ask an evidence-grounded question")
    q = st.text_area("Financial question", height=100, key="q_text",
                     placeholder="Compare revenue, margins, debt and cash flow across fiscal years…")
    examples = ["What are the major financial risks?", "Compare revenue and net margin trends.",
                "Summarize the key information in the charts.", "Which figures support the liquidity assessment?"]
    cols = st.columns(len(examples))
    for c, ex in zip(cols, examples):
        c.button(ex, use_container_width=True,
                 on_click=lambda ex=ex: ss.__setitem__("q_text", ex))  # fills the box; no auto-run
    if st.button("Analyze", type="primary"):
        if ss.index is None:
            st.info("Upload and index documents first (tab 1).")
        else:
            llm = build_llm(backend, api_base, api_key, api_model, local_model)
            with st.spinner("Retrieving evidence and generating answer…"):
                res = run_financial_rag(q, ss.index, llm, top_k=top_k, rerank=rerank_on)
            ss.history.insert(0, {"q": q, **res})
            ss.audit.append({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": q[:1000],
                             "backend": res["backend"], "sources": res["sources"],
                             "latency_seconds": res["latency"]})
    for i, h in enumerate(ss.history[:5]):
        with st.container(border=True):
            st.markdown(f"**Q:** {h['q']}")
            st.markdown(h["answer"])
            if h["sources"]:
                st.dataframe(pd.DataFrame(h["sources"]), hide_index=True, use_container_width=True)
                with st.expander("Retrieved evidence"):
                    for j, ev in enumerate(h["evidence"], 1):
                        st.markdown(f"**{j}. {ev['source']} — page {ev['page']}** ({ev['content_type']})")
                        st.code(ev["text"][:1500], language=None)
            st.caption(f"Backend: {h['backend']} · latency {h['latency']}s")
    if ss.audit:
        st.download_button("Download query audit log (JSONL)",
                           "\n".join(json.dumps(a, ensure_ascii=False) for a in ss.audit),
                           "query_audit.jsonl", "application/jsonl")

with tab_ratios:
    st.subheader("Ratio calculator & risk screen")
    st.caption("Enter figures (any consistent currency/unit) — typically values you verified from the documents.")
    c1, c2, c3 = st.columns(3)
    with c1:
        rev, rev_prev = num("Revenue (current)", "rev", 1200.0), num("Revenue (prior)", "revp", 1000.0)
        ni, ni_prev = num("Net income (current)", "ni", 150.0), num("Net income (prior)", "nip", 120.0)
    with c2:
        eq, assets = num("Shareholders' equity", "eq", 800.0), num("Total assets", "ta", 2000.0)
        debt = num("Total debt", "debt", 900.0)
    with c3:
        ca, cl = num("Current assets", "ca", 600.0), num("Current liabilities", "cl", 450.0)
        ocf, capex = num("Operating cash flow", "ocf", 220.0), num("Capex", "capex", 90.0)
    years = st.number_input("Years (for CAGR, prior→current)", 1, 30, 1)

    m = {
        "revenue_growth": FA.growth(rev, rev_prev), "net_income_growth": FA.growth(ni, ni_prev),
        "net_margin": FA.margin(ni, rev), "roe": FA.roe(ni, eq), "roa": FA.roa(ni, assets),
        "debt_to_equity": FA.debt_to_equity(debt, eq), "current_ratio": FA.current_ratio(ca, cl),
        "revenue_cagr": FA.cagr(rev_prev, rev, years), "free_cash_flow": FA.free_cash_flow(ocf, capex),
    }
    units = {"revenue_growth": "%", "net_income_growth": "%", "net_margin": "%", "roe": "%", "roa": "%",
             "revenue_cagr": "%", "debt_to_equity": "x", "current_ratio": "x", "free_cash_flow": ""}
    cols = st.columns(3)
    for i, (k, v) in enumerate(m.items()):
        cols[i % 3].metric(k.replace("_", " ").title(), "n/a" if math.isnan(v) else f"{v:,.2f}{units[k]}")
    risk = FinancialRiskEngine().analyze(m)
    {"CRITICAL": st.error, "WARNING": st.warning, "NORMAL": st.success}[risk["severity"]](
        f"Risk screen: **{risk['severity']}**")
    for item in risk["critical"] + risk["warnings"]:
        st.write("•", item)
    st.caption("Rule-based screen only; thresholds are generic and not industry-adjusted.")

with tab_sql:
    st.subheader("SQL workbench (read-only, DuckDB)")
    if not ss.tables:
        st.info("Upload and process CSV/XLSX files in tab 1 to query them here.")
    else:
        sql_engine = FinancialSQL()
        for name, df in ss.tables.items():
            sql_engine.register(df, name)
        st.write("Tables:", ", ".join(f"`{t}`" for t in sql_engine.tables))
        first = sql_engine.tables[0]
        sql = st.text_area("SELECT query", f"SELECT * FROM {first} LIMIT 20", height=120)
        if st.button("Run query"):
            try:
                out = sql_engine.query(sql)
                st.dataframe(out, use_container_width=True)
                st.download_button("Download CSV", out.to_csv(index=False), "query_result.csv", "text/csv")
            except UnsafeSQLError as e:
                st.error(f"Blocked: {e}")
            except Exception as e:
                st.error(f"Query failed: {e}")

with tab_status:
    st.subheader("System status")
    import platform

    st.json({
        "python": platform.python_version(),
        "indexed_files": ss.indexed_files,
        "records": len(ss.records),
        "chunks": len(ss.index.chunks) if ss.index else 0,
        "faiss_vectors": ss.index.ntotal if ss.index else 0,
        "index_consistent": (ss.index.ntotal == len(ss.index.chunks)) if ss.index else None,
        "bm25_ready": bool(ss.index and ss.index.bm25),
        "reranker_ready": bool(ss.index and ss.index.reranker),
        "tesseract": tesseract_available(),
        "local_gpu_backend": local_backend_available(),
        "embedding_model": CFG.embedding_model,
        "llm_backend": backend,
    })
