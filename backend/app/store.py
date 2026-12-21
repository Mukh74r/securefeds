"""Tiny SQLite store for observations and their predictions."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .config import settings
from .schemas import (
    AdaptionReview,
    AnalysisResult,
    Cluster,
    ExpertReview,
    FeatureRecord,
    Observation,
    Prediction,
    QualityReport,
)


class Store:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    observation_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS features (
                    observation_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis (
                    observation_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clusters (
                    id TEXT PRIMARY KEY,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    observation_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS expert_reviews (
                    cluster_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS expert_labels (
                    observation_id TEXT PRIMARY KEY,
                    species TEXT NOT NULL
                )
                """
            )

    def clear_all(self) -> None:
        """Delete all stored results and metadata. Source files on disk are kept."""
        tables = ["observations", "predictions", "features", "analysis", "clusters",
                  "reviews", "expert_reviews", "expert_labels", "meta"]
        with self._connect() as conn:
            for table in tables:
                conn.execute(f"DELETE FROM {table}")

    def save_observations(self, observations: list[Observation]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO observations (id, source_type, path, data) VALUES (?, ?, ?, ?)",
                [(o.id, o.source_type, o.path, o.model_dump_json()) for o in observations],
            )

    def list_observations(self) -> list[Observation]:
        with self._connect() as conn:
            rows = conn.execute("SELECT data FROM observations ORDER BY source_type, path").fetchall()
        return [Observation.model_validate_json(r["data"]) for r in rows]

    def get_observation(self, obs_id: str) -> Observation | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM observations WHERE id = ?", (obs_id,)).fetchone()
        return Observation.model_validate_json(row["data"]) if row else None

    def save_prediction(self, prediction: Prediction) -> None:
        if not prediction.observation_id:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO predictions (observation_id, data) VALUES (?, ?)",
                (prediction.observation_id, prediction.model_dump_json()),
            )

    def get_prediction(self, obs_id: str) -> Prediction | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM predictions WHERE observation_id = ?", (obs_id,)).fetchone()
        return Prediction.model_validate_json(row["data"]) if row else None

    def save_report(self, report: QualityReport) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, data) VALUES ('last_report', ?)", (report.model_dump_json(),)
            )

    def get_report(self) -> QualityReport | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM meta WHERE key = 'last_report'").fetchone()
        return QualityReport.model_validate_json(row["data"]) if row else None

    # --- Step 2: cached features, analysis results and clusters ---

    def save_feature(self, feature: FeatureRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO features (observation_id, data) VALUES (?, ?)",
                (feature.observation_id, feature.model_dump_json()),
            )

    def get_feature(self, obs_id: str) -> FeatureRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM features WHERE observation_id = ?", (obs_id,)).fetchone()
        return FeatureRecord.model_validate_json(row["data"]) if row else None

    def delete_features_except(self, keep_ids: set[str]) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT observation_id FROM features").fetchall()
            stale = [(r["observation_id"],) for r in rows if r["observation_id"] not in keep_ids]
            conn.executemany("DELETE FROM features WHERE observation_id = ?", stale)

    def save_analysis(self, results: list[AnalysisResult]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM analysis")
            conn.executemany(
                "INSERT OR REPLACE INTO analysis (observation_id, data) VALUES (?, ?)",
                [(r.observation_id, r.model_dump_json()) for r in results],
            )

    def list_analysis(self) -> list[AnalysisResult]:
        with self._connect() as conn:
            rows = conn.execute("SELECT data FROM analysis ORDER BY observation_id").fetchall()
        return [AnalysisResult.model_validate_json(r["data"]) for r in rows]

    def get_analysis(self, obs_id: str) -> AnalysisResult | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM analysis WHERE observation_id = ?", (obs_id,)).fetchone()
        return AnalysisResult.model_validate_json(row["data"]) if row else None

    def save_clusters(self, clusters: list[Cluster]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM clusters")
            conn.executemany(
                "INSERT OR REPLACE INTO clusters (id, data) VALUES (?, ?)",
                [(c.id, c.model_dump_json()) for c in clusters],
            )

    def list_clusters(self) -> list[Cluster]:
        with self._connect() as conn:
            rows = conn.execute("SELECT data FROM clusters ORDER BY id").fetchall()
        return [Cluster.model_validate_json(r["data"]) for r in rows]

    # --- Step 3: Adaption review results ---

    def save_reviews(self, reviews: list[AdaptionReview]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM reviews")
            conn.executemany(
                "INSERT OR REPLACE INTO reviews (observation_id, data) VALUES (?, ?)",
                [(r.observation_id, r.model_dump_json()) for r in reviews],
            )

    def list_reviews(self) -> list[AdaptionReview]:
        with self._connect() as conn:
            rows = conn.execute("SELECT data FROM reviews ORDER BY observation_id").fetchall()
        return [AdaptionReview.model_validate_json(r["data"]) for r in rows]

    # --- Last upload tracking (for isolated view) ---

    def save_last_upload(self, ids: list[str]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, data) VALUES ('last_upload', ?)",
                (__import__("json").dumps(ids),),
            )

    def get_last_upload(self) -> list[str] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM meta WHERE key = 'last_upload'").fetchone()
        if not row:
            return None
        return __import__("json").loads(row["data"])

    def clear_last_upload(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM meta WHERE key = 'last_upload'")

    # --- Expert review loop ---

    def save_expert_review(self, review: ExpertReview) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO expert_reviews (cluster_id, data) VALUES (?, ?)",
                (review.cluster_id, review.model_dump_json()),
            )

    def list_expert_reviews(self) -> list[ExpertReview]:
        with self._connect() as conn:
            rows = conn.execute("SELECT data FROM expert_reviews ORDER BY cluster_id").fetchall()
        return [ExpertReview.model_validate_json(r["data"]) for r in rows]

    def get_expert_review(self, cluster_id: str) -> ExpertReview | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data FROM expert_reviews WHERE cluster_id = ?", (cluster_id,)).fetchone()
        return ExpertReview.model_validate_json(row["data"]) if row else None

    def save_expert_label(self, observation_id: str, species: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO expert_labels (observation_id, species) VALUES (?, ?)",
                (observation_id, species),
            )

    def list_expert_labels(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT observation_id, species FROM expert_labels").fetchall()
        return {r["observation_id"]: r["species"] for r in rows}

    def get_expert_label(self, observation_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT species FROM expert_labels WHERE observation_id = ?", (observation_id,)).fetchone()
        return row["species"] if row else None
