"""COPIED from t00 (templates never import each other).
Run the SQL twin files in sql/ against pandas DataFrames using DuckDB (no server needed).

Usage::

    from utilization_profiling.sqltwin import run_sql
    run_sql("01_ed_per_1000_by_month.sql", {"claims": claims_df, "member_months": mm_df})

DuckDB can query a pandas DataFrame directly once it is registered as a view. The same SQL
runs on Snowflake/BigQuery with the dialect notes written at the top of each file.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


def run_sql(filename: str, tables: dict[str, pd.DataFrame], **params) -> pd.DataFrame:
    """Execute sql/<filename> with ``tables`` registered as views and ``{params}`` substituted."""
    import duckdb  # imported here so the rest of the template works without duckdb installed

    # Read the SQL file and substitute {placeholders} from params.
    sql = (SQL_DIR / filename).read_text(encoding="utf-8").format(**params)
    # In-memory DuckDB: nothing is persisted, so each call starts clean.
    con = duckdb.connect()
    try:
        # Register each DataFrame as a view under the table name the SQL expects.
        for name, df in tables.items():
            con.register(name, df)
        # Run the query and hand the result back as a pandas DataFrame.
        return con.execute(sql).df()
    finally:
        con.close()
