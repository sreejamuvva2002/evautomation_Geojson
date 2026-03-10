from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "gnem.duckdb"


class SQLEngine:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"DuckDB file not found: {self.db_path}")

    def _query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        with duckdb.connect(str(self.db_path), read_only=True) as con:
            return con.execute(sql, params or []).fetchdf()

    def get_companies_by_oem(self, oem_name: str) -> pd.DataFrame:
        pattern = f"%{oem_name.lower()}%"
        sql = """
            SELECT
                company, category, industry_group, location, city, county,
                ev_supply_chain_role, primary_oems, employment, product_service,
                latitude, longitude
            FROM companies
            WHERE LOWER(COALESCE(primary_oems, '')) LIKE ?
            ORDER BY employment DESC NULLS LAST, company
        """
        return self._query(sql, [pattern])

    def get_top_companies_by_metric(self, metric: str, limit: int = 10) -> pd.DataFrame:
        metric_map: Dict[str, str] = {
            "employment": "employment",
            "employees": "employment",
        }
        metric_key = metric.strip().lower()
        if metric_key not in metric_map:
            valid = ", ".join(sorted(metric_map.keys()))
            raise ValueError(f"Unsupported metric '{metric}'. Valid metrics: {valid}")

        column = metric_map[metric_key]
        sql = f"""
            SELECT
                company, category, industry_group, location, city, county,
                ev_supply_chain_role, primary_oems, employment, product_service,
                latitude, longitude,
                {column} AS metric_value
            FROM companies
            WHERE {column} IS NOT NULL
            ORDER BY {column} DESC NULLS LAST, company
            LIMIT ?
        """
        return self._query(sql, [int(limit)])

    def get_companies_by_industry(self, industry_group: str) -> pd.DataFrame:
        pattern = f"%{industry_group.lower()}%"
        sql = """
            SELECT
                company, category, industry_group, location, city, county,
                ev_supply_chain_role, primary_oems, employment, product_service,
                latitude, longitude
            FROM companies
            WHERE LOWER(COALESCE(industry_group, '')) LIKE ?
            ORDER BY employment DESC NULLS LAST, company
        """
        return self._query(sql, [pattern])
