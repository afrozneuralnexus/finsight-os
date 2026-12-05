"""Sandboxed, read-only DuckDB workbench over uploaded tables."""
from __future__ import annotations

import re

import duckdb
import pandas as pd

_FORBIDDEN = re.compile(
    r"\b(attach|detach|copy|install|load|pragma|export|import|create|drop|alter|insert|"
    r"update|delete|call|set|truncate|read_\w+|glob|\w+_scan|httpfs)\b",
    re.IGNORECASE,
)


class UnsafeSQLError(ValueError):
    pass


def validate_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Empty query.")
    if ";" in cleaned:
        raise UnsafeSQLError("Only a single statement is allowed.")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT / WITH queries are allowed.")
    match = _FORBIDDEN.search(cleaned)
    if match:
        raise UnsafeSQLError(f"Keyword/function not allowed: {match.group(0)!r}")
    return cleaned


class FinancialSQL:
    def __init__(self):
        # External access (files, network) is disabled; only in-memory frames are visible.
        self.connection = duckdb.connect(":memory:", config={"enable_external_access": False})
        self.tables: list[str] = []

    def register(self, dataframe: pd.DataFrame, table_name: str) -> None:
        self.connection.register(table_name, dataframe)
        if table_name not in self.tables:
            self.tables.append(table_name)

    def query(self, sql: str, max_rows: int = 5000) -> pd.DataFrame:
        safe = validate_sql(sql)
        return self.connection.execute(safe).df().head(max_rows)
