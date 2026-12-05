"""Multimodal document parser with source/page provenance."""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import CFG, IMAGE_EXTENSIONS, TABULAR_EXTENSIONS

logger = logging.getLogger("finsight.parser")

try:  # PyMuPDF >= 1.24 exposes `pymupdf`; older versions expose `fitz`.
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


@dataclass
class ParseOptions:
    ocr: bool = True
    extract_tables: bool = True
    save_page_images: bool = False  # needed only for vision enrichment / evidence preview
    max_pdf_pages: int = CFG.max_pdf_pages
    max_tabular_rows: int = CFG.max_tabular_rows


class FinancialDocumentParser:
    """Extracts text, tables and OCR records. Never raises on a bad file."""

    def __init__(self, asset_dir: Path, options: ParseOptions | None = None):
        self.asset_dir = Path(asset_dir)
        self.asset_dir.mkdir(parents=True, exist_ok=True)
        self.options = options or ParseOptions()
        self.warnings: list[str] = []
        self.tables: dict[str, pd.DataFrame] = {}  # for the SQL workbench

    # -- helpers ---------------------------------------------------------
    def _warn(self, msg: str) -> None:
        logger.warning(msg)
        self.warnings.append(msg)

    def _ocr(self, image: Image.Image) -> str:
        if not (self.options.ocr and tesseract_available()):
            return ""
        import pytesseract

        return _clean(pytesseract.image_to_string(image))

    # -- PDF -------------------------------------------------------------
    def parse_pdf(self, path: Path) -> list[dict]:
        records: list[dict] = []
        digest = sha256_file(path)
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            self._warn(f"{path.name}: could not open PDF ({e})")
            return records

        with doc:
            n_pages = min(len(doc), self.options.max_pdf_pages)
            if len(doc) > n_pages:
                self._warn(f"{path.name}: only first {n_pages} of {len(doc)} pages processed.")
            for page_no in range(1, n_pages + 1):
                page = doc[page_no - 1]
                native = _clean(page.get_text("text"))
                ocr_text, image_path = "", None
                need_ocr = len(native) < CFG.ocr_min_native_chars
                if need_ocr or self.options.save_page_images:
                    try:
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False)
                        if self.options.save_page_images:
                            image_path = self.asset_dir / f"{path.stem}_p{page_no}.png"
                            pix.save(str(image_path))
                        if need_ocr:
                            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                            ocr_text = self._ocr(img)
                    except Exception as e:
                        self._warn(f"{path.name} p{page_no}: render/OCR failed ({e})")
                text = "\n".join(x for x in [native, f"[OCR TEXT] {ocr_text}" if ocr_text else ""] if x)
                if text:
                    records.append({
                        "source": path.name, "page": page_no, "text": text,
                        "image_path": str(image_path) if image_path else None,
                        "content_type": "pdf_page", "sha256": digest,
                    })

        if self.options.extract_tables:
            try:
                import pdfplumber

                with pdfplumber.open(path) as pdf:
                    for page_no, page in enumerate(pdf.pages[:n_pages], start=1):
                        for t_no, table in enumerate(page.extract_tables() or [], start=1):
                            rows = [[str(v or "").strip() for v in row] for row in table if row]
                            body = "\n".join(" | ".join(r) for r in rows if any(r))
                            if body.strip():
                                records.append({
                                    "source": f"{path.name} [table {t_no}]", "page": page_no,
                                    "text": "[EXTRACTED TABLE]\n" + body, "image_path": None,
                                    "content_type": "table", "sha256": digest,
                                })
            except Exception as e:
                self._warn(f"{path.name}: table extraction skipped ({e})")
        return records

    # -- DOCX ------------------------------------------------------------
    def parse_docx(self, path: Path) -> list[dict]:
        try:
            import docx as docx_lib

            doc = docx_lib.Document(path)
            blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    blocks.append(" | ".join(c.text.strip() for c in row.cells))
            text = "\n".join(blocks).strip()
            if text:
                return [{"source": path.name, "page": 1, "text": text, "image_path": None,
                         "content_type": "docx_text_tables", "sha256": sha256_file(path)}]
        except Exception as e:
            self._warn(f"{path.name}: DOCX parse failed ({e})")
        return []

    # -- CSV / Excel -----------------------------------------------------
    @staticmethod
    def table_name(path: Path, sheet: str | None = None) -> str:
        base = f"{path.stem}_{sheet}" if sheet and sheet != "Sheet1" else path.stem
        name = re.sub(r"\W+", "_", base).strip("_").lower() or "table"
        return f"t_{name}" if name[0].isdigit() else name

    def parse_tabular(self, path: Path) -> list[dict]:
        records = []
        try:
            if path.suffix.lower() == ".csv":
                sheets = {"Sheet1": pd.read_csv(path)}
            else:
                sheets = pd.read_excel(path, sheet_name=None)
            digest = sha256_file(path)
            for sheet, df in sheets.items():
                self.tables[self.table_name(path, sheet)] = df
                shown = df.head(self.options.max_tabular_rows).replace({np.nan: ""})
                text = (f"Workbook: {path.name}\nSheet: {sheet}\nRows: {len(df)}\n"
                        f"Columns: {list(df.columns)}\n{shown.to_csv(index=False)}")
                records.append({"source": f"{path.name}:{sheet}", "page": 1, "text": text,
                                "image_path": None, "content_type": "tabular", "sha256": digest})
        except Exception as e:
            self._warn(f"{path.name}: tabular parse failed ({e})")
        return records

    # -- Images ----------------------------------------------------------
    def parse_image(self, path: Path) -> list[dict]:
        try:
            img = Image.open(path).convert("RGB")
            text = self._ocr(img)
            if not tesseract_available():
                self._warn(f"{path.name}: Tesseract not installed; image has no OCR text.")
            return [{"source": path.name, "page": 1,
                     "text": "[IMAGE OCR] " + text if text else "",
                     "image_path": str(path), "content_type": "image",
                     "sha256": sha256_file(path)}]
        except Exception as e:
            self._warn(f"{path.name}: image parse failed ({e})")
            return []

    # -- Router ----------------------------------------------------------
    def parse_file(self, path: Path) -> list[dict]:
        ext = path.suffix.lower()
        if ext == ".pdf":
            return self.parse_pdf(path)
        if ext == ".docx":
            return self.parse_docx(path)
        if ext in TABULAR_EXTENSIONS:
            return self.parse_tabular(path)
        if ext == ".txt":
            try:
                return [{"source": path.name, "page": 1, "text": path.read_text(errors="ignore"),
                         "image_path": None, "content_type": "text", "sha256": sha256_file(path)}]
            except Exception as e:
                self._warn(f"{path.name}: TXT read failed ({e})")
                return []
        if ext in IMAGE_EXTENSIONS:
            return self.parse_image(path)
        self._warn(f"{path.name}: unsupported file type")
        return []

    def parse_directory(self, directory: Path) -> list[dict]:
        records: list[dict] = []
        for path in sorted(Path(directory).glob("*")):
            if path.is_file():
                logger.info("Processing %s", path.name)
                records.extend(self.parse_file(path))
        # Drop empty records (e.g. images where OCR was unavailable)
        return [r for r in records if r.get("text", "").strip()]
