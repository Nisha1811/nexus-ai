"""Pandas Data Analyst Engine for structured CSV datasets."""

from io import BytesIO
import re
from typing import Any
import numpy as np
import pandas as pd


class DataAnalystEngine:
    """Safe, structured Pandas analytics engine with trend and anomaly detection."""

    def __init__(self) -> None:
        self._datasets: dict[str, pd.DataFrame] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    @property
    def datasets(self) -> list[dict[str, Any]]:
        return list(self._metadata.values())

    def load_csv(self, doc_id: str, filename: str, content: bytes) -> dict[str, Any]:
        """Load a CSV dataset into memory and compute its schema profile."""
        df = pd.read_csv(BytesIO(content))
        self._datasets[doc_id] = df
        meta = {
            "doc_id": doc_id,
            "filename": filename,
            "doc_type": "dataset",
            "row_count": int(len(df)),
            "columns": [str(c) for c in df.columns],
        }
        self._metadata[doc_id] = meta
        return meta

    def clear(self) -> None:
        self._datasets.clear()
        self._metadata.clear()

    def analyze_query(self, query: str) -> dict[str, Any]:
        """Run structured aggregations, period trends, and anomaly checks relevant to query."""
        if not self._datasets:
            return {"available": False, "summary": "No structured CSV datasets loaded."}

        q_lower = query.lower()
        all_insights: dict[str, Any] = {"available": True, "datasets": {}}

        for doc_id, df in self._datasets.items():
            filename = self._metadata[doc_id]["filename"]
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = [c for c in df.columns if c not in numeric_cols]

            dataset_report: dict[str, Any] = {
                "filename": filename,
                "rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "numeric_summary": {},
                "breakdowns": {},
                "anomalies": [],
                "period_changes": [],
            }

            # 1. Numeric summary for relevant or top numeric columns
            for col in numeric_cols[:6]:
                series = df[col].dropna()
                if series.empty:
                    continue
                dataset_report["numeric_summary"][col] = {
                    "sum": round(float(series.sum()), 2),
                    "mean": round(float(series.mean()), 2),
                    "min": round(float(series.min()), 2),
                    "max": round(float(series.max()), 2),
                }

            # 2. Group-by breakdowns on categorical columns (e.g. product, region, quarter)
            target_metric = self._pick_target_metric(q_lower, numeric_cols)
            if target_metric:
                for cat in cat_cols[:4]:
                    grouped = (
                        df.groupby(cat, dropna=False)[target_metric]
                        .agg(["sum", "mean", "count"])
                        .reset_index()
                        .sort_values("sum", ascending=False)
                    )
                    dataset_report["breakdowns"][f"{target_metric}_by_{cat}"] = [
                        {
                            str(cat): str(row[cat]),
                            "sum": round(float(row["sum"]), 2),
                            "mean": round(float(row["mean"]), 2),
                            "count": int(row["count"]),
                        }
                        for _, row in grouped.head(8).iterrows()
                    ]

                # 3. Period-over-period change if a time-like column exists
                time_col = self._pick_time_column(cat_cols)
                group_col = next((c for c in cat_cols if c != time_col), None)
                if time_col and group_col:
                    dataset_report["period_changes"] = self._compute_period_changes(
                        df, time_col, group_col, target_metric
                    )

            # 4. Z-score anomaly detection (|z| >= 1.75)
            for col in numeric_cols[:4]:
                series = df[col].dropna()
                if len(series) >= 4 and series.std() > 0:
                    z_scores = (series - series.mean()) / series.std()
                    outliers = df.loc[z_scores.abs() >= 1.75]
                    for _, row in outliers.head(5).iterrows():
                        context = {
                            str(c): str(row[c]) for c in cat_cols[:3] if c in row
                        }
                        dataset_report["anomalies"].append(
                            {
                                "column": col,
                                "value": round(float(row[col]), 2),
                                "z_score": round(float(z_scores.loc[row.name]), 2),
                                "context": context,
                            }
                        )

            all_insights["datasets"][filename] = dataset_report

        return all_insights

    @staticmethod
    def _pick_target_metric(q_lower: str, numeric_cols: list[str]) -> str | None:
        if not numeric_cols:
            return None
        for col in numeric_cols:
            tokens = re.findall(r"[a-z0-9]+", col.lower())
            if any(t in q_lower for t in tokens if len(t) > 2):
                return col
        return numeric_cols[0]

    @staticmethod
    def _pick_time_column(cat_cols: list[str]) -> str | None:
        for col in cat_cols:
            if any(k in col.lower() for k in ("quarter", "date", "month", "year", "period")):
                return col
        return None

    @staticmethod
    def _compute_period_changes(
        df: pd.DataFrame, time_col: str, group_col: str, metric: str
    ) -> list[dict[str, Any]]:
        periods = sorted(df[time_col].astype(str).unique().tolist())
        if len(periods) < 2:
            return []
        prev_p, curr_p = periods[-2], periods[-1]
        pivoted = df.pivot_table(
            index=group_col, columns=time_col, values=metric, aggfunc="sum"
        )
        changes: list[dict[str, Any]] = []
        if prev_p in pivoted.columns and curr_p in pivoted.columns:
            for item, row in pivoted.iterrows():
                prev_val = float(row.get(prev_p, 0) or 0)
                curr_val = float(row.get(curr_p, 0) or 0)
                if prev_val > 0:
                    pct = ((curr_val - prev_val) / prev_val) * 100.0
                    changes.append(
                        {
                            "segment": str(item),
                            "previous_period": prev_p,
                            "current_period": curr_p,
                            "previous_value": round(prev_val, 2),
                            "current_value": round(curr_val, 2),
                            "pct_change": round(pct, 2),
                        }
                    )
        changes.sort(key=lambda x: x["pct_change"])
        return changes
