import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finsight.analytics import FinancialAnalytics as FA, FinancialRiskEngine
from finsight.chunking import chunk_text, create_financial_chunks
from finsight.parser import FinancialDocumentParser, ParseOptions
from finsight.rag import run_financial_rag
from finsight.retrieval import HybridIndex, normalize_scores
from finsight.sql_engine import FinancialSQL, UnsafeSQLError, validate_sql


# ---- analytics -------------------------------------------------------------
def test_ratios():
    assert FA.growth(120, 100) == pytest.approx(20)
    assert FA.margin(10, 100) == pytest.approx(10)
    assert FA.debt_to_equity(300, 100) == 3
    assert FA.cagr(100, 121, 2) == pytest.approx(10)
    assert FA.free_cash_flow(100, 30) == 70
    assert math.isnan(FA.growth(1, 0))
    assert math.isnan(FA.margin(1, 0))
    assert math.isnan(FA.growth(None, 5))


def test_risk_engine():
    r = FinancialRiskEngine().analyze({"revenue_growth": -12, "debt_to_equity": 3.2, "current_ratio": 0.85})
    assert r["severity"] == "CRITICAL" and len(r["critical"]) == 3
    assert FinancialRiskEngine().analyze({"revenue_growth": -1})["severity"] == "WARNING"
    assert FinancialRiskEngine().analyze({"revenue_growth": float("nan")})["severity"] == "NORMAL"


# ---- chunking --------------------------------------------------------------
def test_chunking_overlap_and_termination():
    text = " ".join(str(i) for i in range(1000))
    chunks = chunk_text(text, 100, 20)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunk_text("", 100, 20) == []
    assert len(chunk_text("a b c", 2, 50)) >= 1  # oversize overlap must not loop forever


def test_chunk_provenance():
    ch = create_financial_chunks([{"source": "a.pdf", "page": 3, "text": "x y z", "sha256": "h"}])
    assert ch[0]["source"] == "a.pdf" and ch[0]["page"] == 3 and ch[0]["id"] == 0


# ---- SQL sandbox -----------------------------------------------------------
@pytest.mark.parametrize("bad", [
    "DROP TABLE t", "SELECT 1; SELECT 2", "SELECT * FROM read_csv('/etc/passwd')",
    "COPY t TO '/tmp/x'", "ATTACH 'x.db'", "", "PRAGMA version", "SET enable_external_access=true",
])
def test_sql_blocks(bad):
    with pytest.raises(UnsafeSQLError):
        validate_sql(bad)


def test_sql_runs():
    eng = FinancialSQL()
    eng.register(pd.DataFrame({"c": ["A", "A", "B"], "rev": [1, 2, 5]}), "fin")
    out = eng.query("SELECT c, SUM(rev) AS s FROM fin GROUP BY c ORDER BY c")
    assert out["s"].tolist() == [3, 5]


# ---- parser ----------------------------------------------------------------
def test_parser_csv_txt_and_bad_pdf(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    pd.DataFrame({"year": [2023, 2024], "revenue": [100, 120]}).to_csv(docs / "fin.csv", index=False)
    (docs / "note.txt").write_text("Revenue grew 20 percent in 2024.")
    (docs / "broken.pdf").write_bytes(b"not a pdf")
    p = FinancialDocumentParser(tmp_path / "assets", ParseOptions())
    records = p.parse_directory(docs)
    assert {r["content_type"] for r in records} == {"tabular", "text"}
    assert "fin" in p.tables
    assert any("broken.pdf" in w for w in p.warnings)  # bad file → warning, not crash


def test_parser_pdf_text(tmp_path):
    import pymupdf

    pdf = tmp_path / "r.pdf"
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Net revenue was 500 million in fiscal 2024 and debt was 100 million.")
    d.save(pdf)
    d.close()
    p = FinancialDocumentParser(tmp_path / "assets", ParseOptions(ocr=False, extract_tables=False))
    recs = p.parse_pdf(pdf)
    assert recs and "500 million" in recs[0]["text"] and recs[0]["page"] == 1


# ---- retrieval + RAG with a stub embedder (no model download) --------------
class StubEmbedder:
    VOCAB = ["revenue", "debt", "cash", "risk", "margin", "liquidity"]

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        out = []
        for t in texts:
            t = t.lower()
            v = np.array([t.count(w) for w in self.VOCAB], dtype="float32") + 1e-3
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


class StubLLM:
    name = "stub"

    def generate(self, system, user):
        return "ANSWER: stub\nSOURCES: " + str("SOURCE 1" in user)


def make_index():
    chunks = [
        {"id": 0, "source": "a.pdf", "page": 1, "text": "Revenue grew strongly and margin improved.", "content_type": "t"},
        {"id": 1, "source": "a.pdf", "page": 2, "text": "Debt levels and liquidity risk increased sharply.", "content_type": "t"},
        {"id": 2, "source": "b.pdf", "page": 1, "text": "Cash position is stable.", "content_type": "t"},
    ]
    return HybridIndex(StubEmbedder()).build(chunks)


def test_hybrid_search_ranks_relevant():
    idx = make_index()
    assert idx.ready and idx.ntotal == 3
    top = idx.search("what is the debt and liquidity risk?", top_k=2, rerank=False)
    assert top[0]["id"] == 1


def test_rag_paths():
    idx = make_index()
    assert "No documents" in run_financial_rag("q", None, None)["answer"]
    assert "enter" in run_financial_rag("  ", idx, None)["answer"]
    ro = run_financial_rag("debt risk", idx, None)
    assert "Retrieval-only" in ro["answer"] and ro["sources"]
    full = run_financial_rag("debt risk", idx, StubLLM())
    assert "SOURCES: True" in full["answer"] and full["backend"] == "stub"


def test_normalize_scores_constant():
    assert normalize_scores([2, 2, 2]).tolist() == [1, 1, 1]
