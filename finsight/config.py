"""Central configuration. Values can be overridden with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".xls", ".csv", ".txt",
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
TABULAR_EXTENSIONS = {".xlsx", ".xls", ".csv"}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # Embeddings / reranking
    embedding_model: str = _env("FINSIGHT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = _env("FINSIGHT_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    # BGE models work better with an instruction prefix on the *query* side.
    query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Chunking
    chunk_size_words: int = 350
    chunk_overlap_words: int = 60

    # Retrieval
    dense_top_k: int = 12
    keyword_top_k: int = 12
    hybrid_top_k: int = 6
    dense_weight: float = 0.65
    keyword_weight: float = 0.35

    # Ingestion limits (protect small cloud instances)
    max_pdf_pages: int = 200
    max_tabular_rows: int = 10_000
    ocr_min_native_chars: int = 40

    # Generation
    max_new_tokens: int = 900
    temperature: float = 0.2
    local_model: str = _env("FINSIGHT_LOCAL_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
    vision_model: str = _env("FINSIGHT_VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
    default_api_base_url: str = _env("LLM_BASE_URL", "https://router.huggingface.co/v1")
    default_api_model: str = _env("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")

    # Fine-tuning (used by finetune/train_qlora.py)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = field(default_factory=lambda: (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ))


CFG = Config()
