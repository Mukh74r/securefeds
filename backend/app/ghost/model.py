"""Sampling-bias corrected multi-season occupancy model.

Method in one paragraph
-----------------------
CAL sites have known occupancy for each species and wave. We use them to learn
two things:
 1. Detection: P(reported detection | occupied) and P(report | not occupied),
    as logistic functions of effort, weather/obstruction, modality, firmware,
    time of day, wave and species detectability (suitability). Both models
    matter: detectors can miss a present species and can report a false hit.
 2. Occupancy dynamics: initial occupancy at W0 from habitat/site/species,
    and colonisation/extinction probabilities between waves from habitat and
    habitat change.

For every site, species and wave we then combine the prior with all repeated
survey outcomes. We sum over the 16 possible occupancy histories (present or
absent in W0..W3), weighting each history by its prior probability and its
survey likelihood. The result is a posterior occupancy probability and a
posterior probability of local loss (present at W0, absent at W3). Parameter
uncertainty is propagated with draws from the fitted coefficient covariance.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .datasets import GhostData, HABITAT_COLS, WAVES

PATHS = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.float64)
LOSS_MASK = (PATHS[:, 0] == 1) & (PATHS[:, 3] == 0)


# ---------------------------------------------------------------------------
# Logistic model with Laplace uncertainty
# ---------------------------------------------------------------------------

class LogitModel:
    """L2 logistic regression on standardised features with coefficient draws."""

    def __init__(self, C: float = 1.0):
        self.C = C
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.theta: np.ndarray | None = None
        self.cov: np.ndarray | None = None

    def _scale(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mu) / self.sd

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogitModel":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-12] = 1.0
        Xs = self._scale(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LogisticRegression(C=self.C, max_iter=3000)
            model.fit(Xs, y)
        self.intercept_ = float(model.intercept_[0])
        self.coef_ = model.coef_[0].astype(np.float64)
        # Laplace covariance of the stacked parameter vector [intercept, coefs].
        p = model.predict_proba(Xs)[:, 1]
        weight = np.clip(p * (1.0 - p), 1e-9, None)
        design = np.column_stack([np.ones(len(Xs)), Xs])
        hessian = design.T @ (design * weight[:, None])
        penalty = np.zeros_like(hessian)
        penalty[1:, 1:] = np.eye(hessian.shape[0] - 1) / self.C
        hessian = hessian + penalty + np.eye(hessian.shape[0]) * 1e-6
        self.cov = np.linalg.inv(hessian)
        self.theta = np.concatenate([[self.intercept_], self.coef_])
        return self

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scale(X)
        return Xs @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return expit(self.predict_logit(X))

    def scaled_design(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scale(X)
        return np.column_stack([np.ones(len(Xs)), Xs])

    def sample_thetas(self, rng: np.random.Generator, n: int) -> np.ndarray:
        values, vectors = np.linalg.eigh(self.cov)
        values = np.clip(values, 1e-12, None)
        root = vectors @ np.diag(np.sqrt(values))
        return self.theta[None, :] + rng.standard_normal((n, self.theta.size)) @ root.T


# ---------------------------------------------------------------------------
# Feature builders (order is fixed and shared between fit and predict)
# ---------------------------------------------------------------------------

def detection_features(df: pd.DataFrame, species_ids: list[str]) -> np.ndarray:
    waves = df["wave"].to_numpy()
    species = df["species_id"].to_numpy()
    cols = [
        df["log_effort"].to_numpy(float),
        df["log_effort_audio"].to_numpy(float),
        df["effort_frac"].to_numpy(float),
        df["is_audio"].to_numpy(float),
        df["noise_index"].to_numpy(float),
        df["obstruction_index"].to_numpy(float),
        df["rain_index"].to_numpy(float),
        df["firmware_F2"].to_numpy(float),
        df["suit"].to_numpy(float),
        df["suit_audio"].to_numpy(float),
        df["tod_DAY"].to_numpy(float),
        df["tod_NIGHT"].to_numpy(float),
        (waves == "W1").astype(float),
        (waves == "W2").astype(float),
        (waves == "W3").astype(float),
    ]
    for sp in species_ids:
        cols.append((species == sp).astype(float))
    return np.column_stack(cols)


def initial_features(df: pd.DataFrame, species_ids: list[str]) -> np.ndarray:
    species = df["species_id"].to_numpy()
    region = df["region"].to_numpy()
    cols = [df[c].to_numpy(float) for c in
            ["canopy_fraction", "fragmentation", "disturbance_index",
             "water_availability", "elevation_km", "initial_isolation"]]
    cols.append((region == "CENTRAL").astype(float))
    cols.append((region == "NORTH").astype(float))
    for sp in species_ids:
        cols.append((species == sp).astype(float))
    canopy = df["canopy_fraction"].to_numpy(float)
    # Species-specific canopy response, leaving one species as baseline.
    for sp in species_ids[:-1]:
        cols.append((species == sp).astype(float) * canopy)
    return np.column_stack(cols)


def transition_features(df: pd.DataFrame, species_ids: list[str]) -> np.ndarray:
    species = df["species_id"].to_numpy()
    region = df["region"].to_numpy()
    wave = df["wave"].to_numpy()
    cols = [df[c].to_numpy(float) for c in
            ["canopy_fraction", "fragmentation", "disturbance_index",
             "water_availability", "elevation_km", "initial_isolation"]]
    cols += [df["d_" + c].to_numpy(float) for c in HABITAT_COLS]
    cols.append((region == "CENTRAL").astype(float))
    cols.append((region == "NORTH").astype(float))
    for sp in species_ids:
        cols.append((species == sp).astype(float))
    cols.append((wave == "W2").astype(float))
    cols.append((wave == "W3").astype(float))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Path prior and posterior
# ---------------------------------------------------------------------------

def log_path_prior(pi0: np.ndarray, ext: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Log prior probability of each of the 16 occupancy paths, shape (U, 16)."""
    U = len(pi0)
    K = len(PATHS)
    logp = np.zeros((U, K))
    z0 = PATHS[:, 0]
    p0 = np.where(z0[None, :] == 1, pi0[:, None], 1.0 - pi0[:, None])
    logp += np.log(np.clip(p0, 1e-12, 1.0))
    for t in range(1, 4):
        prev = PATHS[:, t - 1]
        cur = PATHS[:, t]
        # P(cur = 1 | prev = 1) = 1 - extinction; P(cur = 1 | prev = 0) = colonisation
        p_one = np.where(prev[None, :] == 1, 1.0 - ext[:, t:t + 1], col[:, t:t + 1])
        p = np.where(cur[None, :] == 1, p_one, 1.0 - p_one)
        logp += np.log(np.clip(p, 1e-12, 1.0))
    return logp


def path_posterior(ll1: np.ndarray, ll0: np.ndarray, pi0: np.ndarray,
                   ext: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posterior occupancy by wave (U x 4) and probability of loss W0->W3 (U,)."""
    prior = log_path_prior(pi0, ext, col)
    emission = ll1 @ PATHS.T + ll0 @ (1.0 - PATHS.T)
    logw = prior + emission
    logw -= logw.max(axis=1, keepdims=True)
    weights = np.exp(logw)
    weights /= weights.sum(axis=1, keepdims=True)
    marginal = weights @ PATHS
    loss_prob = weights[:, LOSS_MASK].sum(axis=1)
    return marginal, loss_prob


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

@dataclass
class PredictionResult:
    probabilities: pd.DataFrame
    trends: pd.DataFrame
    regions: list[dict[str, Any]]
    field_plan: dict[str, Any]
    bias_table: list[dict[str, Any]]
    validation: dict[str, Any]
    cv_predictions: pd.DataFrame
    n_draws: int


class GhostOccupancyModel:
    """Fit detection and occupancy models on CAL sites; infer all sites."""

    def __init__(self, data: GhostData):
        self.data = data
        self.species_ids = list(data.species["species_id"])
        self.sites = data.sites.copy()
        self.cal_ids = sorted(self.sites.loc[self.sites["is_cal"], "site_id"])
        self.blind_ids = sorted(self.sites.loc[~self.sites["is_cal"], "site_id"])
        self.grid = self._build_grid()
        self.det_valid = self._build_detection_rows()
        truth = data.reference.rename(columns={"occupied": "true_occ"})
        truth["true_occ"] = pd.to_numeric(truth["true_occ"], errors="coerce")
        self.cal_det = self.det_valid[self.det_valid["site_id"].isin(self.cal_ids)].merge(
            truth[["site_id", "species_id", "wave", "true_occ"]],
            on=["site_id", "species_id", "wave"], how="left",
        )

    # --- data preparation ------------------------------------------------
    def _build_grid(self) -> pd.DataFrame:
        sites = self.data.sites[["site_id", "region", "elevation_m",
                                 "initial_isolation", "audit_cost", "is_cal"]]
        species = self.data.species[["species_id", "guild", "audio_suitability",
                                     "camera_suitability", "conservation_weight"]]
        grid = (
            sites.merge(pd.DataFrame({"wave": WAVES}), how="cross")
            .merge(species, how="cross")
            .merge(self.data.habitat, on=["site_id", "wave"], how="left")
        )
        grid["elevation_km"] = grid["elevation_m"] / 1000.0
        grid["split"] = np.where(grid["is_cal"], "CAL", "BLIND")
        truth = self.data.reference.rename(columns={"occupied": "reference_occ"})
        truth["reference_occ"] = pd.to_numeric(truth["reference_occ"], errors="coerce")
        grid = grid.merge(
            truth[["site_id", "species_id", "wave", "reference_occ"]],
            on=["site_id", "species_id", "wave"], how="left",
        )
        return grid.sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)

    def _build_detection_rows(self) -> pd.DataFrame:
        surveys = self.data.surveys.copy()
        m = self.data.detections.merge(surveys, on="survey_id", how="left")
        for col, default in [("noise_index", 0.5), ("obstruction_index", 0.5),
                             ("rain_index", 0.3)]:
            median = m.groupby("modality")[col].transform("median")
            m[col] = m[col].fillna(median).fillna(default)
        m = m.merge(
            self.data.species[["species_id", "audio_suitability",
                               "camera_suitability", "guild", "conservation_weight"]],
            on="species_id", how="left",
        )
        m["is_audio"] = (m["modality"] == "AUDIO").astype(float)
        m["log_effort"] = np.log1p(m["active_minutes"])
        m["effort_frac"] = (m["active_minutes"] / m["scheduled_minutes"]).fillna(0.0).clip(0, 1)
        m["log_effort_audio"] = m["log_effort"] * m["is_audio"]
        m["suit"] = m["is_audio"] * m["audio_suitability"] + (1 - m["is_audio"]) * m["camera_suitability"]
        m["suit_audio"] = m["suit"] * m["is_audio"]
        m["firmware_F2"] = (m["firmware"] == "F2").astype(float)
        m["tod_DAY"] = (m["time_of_day"] == "DAY").astype(float)
        m["tod_NIGHT"] = (m["time_of_day"] == "NIGHT").astype(float)
        m["valid"] = (m["active_minutes"].fillna(0) > 0) & m["y"].notna()
        return m[m["valid"]].reset_index(drop=True)

    # --- fitting ----------------------------------------------------------
    def fit(self, site_ids: set[str]) -> dict[str, LogitModel]:
        det = self.cal_det[self.cal_det["site_id"].isin(site_ids)].copy()
        X_det = detection_features(det, self.species_ids)
        y = det["y"].to_numpy(float)
        occ = det["true_occ"].to_numpy() == 1
        tp = LogitModel(1.0).fit(X_det[occ], y[occ])
        fp = LogitModel(1.0).fit(X_det[~occ], y[~occ])
        grid = self.grid[self.grid["site_id"].isin(site_ids)].copy()
        g0 = grid[grid["wave"] == "W0"]
        init = LogitModel(0.5).fit(
            initial_features(g0, self.species_ids),
            g0["reference_occ"].to_numpy(float),
        )
        grid = grid.sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)
        grid["prev_occ"] = grid.groupby(["site_id", "species_id"])["reference_occ"].shift(1)
        trans = grid[grid["wave"] != "W0"]
        ext_rows = trans[trans["prev_occ"] == 1]
        col_rows = trans[trans["prev_occ"] == 0]
        ext = LogitModel(0.5).fit(
            transition_features(ext_rows, self.species_ids),
            (ext_rows["reference_occ"] == 0).to_numpy().astype(int),
        )
        col = LogitModel(0.5).fit(
            transition_features(col_rows, self.species_ids),
            (col_rows["reference_occ"] == 1).to_numpy().astype(int),
        )
        return {"tp": tp, "fp": fp, "init": init, "ext": ext, "col": col}

    # --- prediction vector preparation -----------------------------------
    def _prepare_arrays(self, site_ids: set[str]):
        grid = self.grid[self.grid["site_id"].isin(site_ids)].sort_values(
            ["site_id", "species_id", "wave"]).reset_index(drop=True)
        U = len(grid) // 4
        if len(grid) != U * 4:
            raise ValueError("grid does not contain four waves per site-species")
        g0 = grid[grid["wave"] == "W0"].reset_index(drop=True)
        units = g0[["site_id", "region", "species_id", "split",
                    "conservation_weight"]].reset_index(drop=True)
        units["unit_idx"] = np.arange(U)
        wave_idx = {w: i for i, w in enumerate(WAVES)}
        det = self.det_valid[self.det_valid["site_id"].isin(site_ids)].merge(
            units[["site_id", "species_id", "unit_idx"]],
            on=["site_id", "species_id"], how="left",
        )
        if det["unit_idx"].isna().any():
            raise ValueError("a detection row has no matching site-species unit")
        group = det["unit_idx"].to_numpy(int) * 4 + det["wave"].map(wave_idx).to_numpy(int)
        trans = grid[grid["wave"] != "W0"].reset_index(drop=True)
        return {
            "grid": grid,
            "units": units,
            "U": U,
            "X_det": detection_features(det, self.species_ids),
            "y_det": det["y"].to_numpy(float),
            "active_det": det["active_minutes"].fillna(0).to_numpy(float),
            "group": group,
            "X_init": initial_features(g0, self.species_ids),
            "X_trans": transition_features(trans, self.species_ids),
        }

    def _combine_logs(self, arrays, models, ll1=None, ll0=None):
        """Return wave likelihood arrays, n_surveys and detection counts."""
        if ll1 is None:
            p11 = np.clip(models["tp"].predict_proba(arrays["X_det"]), 1e-9, 1 - 1e-9)
            p01 = np.clip(models["fp"].predict_proba(arrays["X_det"]), 1e-9, 1 - 1e-9)
            y = arrays["y_det"]
            ll1_rows = y * np.log(p11) + (1 - y) * np.log(1 - p11)
            ll0_rows = y * np.log(p01) + (1 - y) * np.log(1 - p01)
            ll1 = np.bincount(arrays["group"], weights=ll1_rows,
                              minlength=arrays["U"] * 4).reshape(arrays["U"], 4)
            ll0 = np.bincount(arrays["group"], weights=ll0_rows,
                              minlength=arrays["U"] * 4).reshape(arrays["U"], 4)
        y = arrays["y_det"]
        ndet = np.bincount(arrays["group"], weights=y,
                           minlength=arrays["U"] * 4).reshape(arrays["U"], 4)
        nsurv = np.bincount(arrays["group"], weights=np.ones_like(y),
                            minlength=arrays["U"] * 4).reshape(arrays["U"], 4)
        effort = np.bincount(arrays["group"], weights=arrays["active_det"],
                             minlength=arrays["U"] * 4).reshape(arrays["U"], 4)
        return ll1, ll0, ndet, nsurv, effort

    def _prior_params(self, arrays, models) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        U = arrays["U"]
        pi0 = models["init"].predict_proba(arrays["X_init"])
        ext_vals = models["ext"].predict_proba(arrays["X_trans"]).reshape(U, 3)
        col_vals = models["col"].predict_proba(arrays["X_trans"]).reshape(U, 3)
        ext = np.zeros((U, 4))
        col = np.zeros((U, 4))
        ext[:, 1:] = ext_vals
        col[:, 1:] = col_vals
        return pi0, ext, col

    def predict_sites(self, site_ids: set[str], models: dict[str, LogitModel]) -> pd.DataFrame:
        """Point-estimate posterior occupancy for the given sites."""
        arrays = self._prepare_arrays(site_ids)
        U = arrays["U"]
        ll1, ll0, ndet, nsurv, effort = self._combine_logs(arrays, models)
        pi0, ext, col = self._prior_params(arrays, models)
        marginal, loss_prob = path_posterior(ll1, ll0, pi0, ext, col)
        out = arrays["grid"].copy()
        out["posterior_occ"] = marginal.reshape(-1)
        out["loss_prob"] = np.repeat(loss_prob, 4)
        out["n_surveys"] = nsurv.reshape(-1)
        out["n_detections"] = ndet.reshape(-1)
        out["effort_minutes"] = effort.reshape(-1)
        out["naive_presence"] = (ndet > 0).astype(float).reshape(-1)
        return out

    # --- cross-validation on CAL sites -----------------------------------
    def cross_validate(self, n_folds: int = 5, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
        rng = np.random.default_rng(seed)
        ids = np.array(self.cal_ids)
        rng.shuffle(ids)
        folds = np.array_split(ids, n_folds)
        parts = []
        for k, val_ids in enumerate(folds):
            train_ids = set(self.cal_ids) - set(val_ids.tolist())
            models = self.fit(train_ids)
            part = self.predict_sites(set(val_ids.tolist()), models)
            part["fold"] = k
            parts.append(part)
        cv = pd.concat(parts, ignore_index=True)
        return cv, self._validation_metrics(cv)

    @staticmethod
    def _validation_metrics(cv: pd.DataFrame) -> dict[str, Any]:
        data = cv.dropna(subset=["reference_occ"]).copy()
        y = data["reference_occ"].to_numpy(float).astype(int)
        p = np.clip(data["posterior_occ"].to_numpy(float), 1e-9, 1 - 1e-9)
        naive = data["naive_presence"].to_numpy(float)
        p_naive = np.clip(naive, 1e-9, 1 - 1e-9)
        bins = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]
        data["bin"] = pd.cut(data["posterior_occ"], bins=bins, include_lowest=True)
        calibration = []
        for label, group in data.groupby("bin", observed=True):
            calibration.append({
                "bin": str(label),
                "n": int(len(group)),
                "mean_predicted": round(float(group["posterior_occ"].mean()), 4),
                "observed": round(float(group["reference_occ"].mean()), 4),
            })
        # Trend recovery per site-species.
        piv = data.pivot_table(index=["site_id", "species_id"], columns="wave",
                               values="posterior_occ")
        truth = data.pivot_table(index=["site_id", "species_id"], columns="wave",
                                 values="reference_occ")
        est_delta = piv["W3"] - piv["W0"]
        true_delta = truth["W3"] - truth["W0"]
        trend_corr = float(np.corrcoef(est_delta, true_delta)[0, 1]) if len(est_delta) > 1 else 0.0
        trend_mae = float(np.abs(est_delta - true_delta).mean())
        # Loss classification: present at W0 and absent at W3.
        loss_prob = data.groupby(["site_id", "species_id"])["loss_prob"].first()
        true_loss = ((truth["W0"] == 1) & (truth["W3"] == 0)).astype(int)
        pred_loss = (loss_prob >= 0.5).astype(int)
        tp = int(((pred_loss == 1) & (true_loss == 1)).sum())
        fp = int(((pred_loss == 1) & (true_loss == 0)).sum())
        fn = int(((pred_loss == 0) & (true_loss == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        # Naive baseline: "loss" if detected at W0 and not detected at W3.
        naive_piv = data.pivot_table(index=["site_id", "species_id"], columns="wave",
                                     values="naive_presence")
        naive_loss = ((naive_piv["W0"] == 1) & (naive_piv["W3"] == 0)).astype(int)
        ntp = int(((naive_loss == 1) & (true_loss == 1)).sum())
        nfp = int(((naive_loss == 1) & (true_loss == 0)).sum())
        nfn = int(((naive_loss == 0) & (true_loss == 1)).sum())
        n_precision = ntp / (ntp + nfp) if ntp + nfp else 0.0
        n_recall = ntp / (ntp + nfn) if ntp + nfn else 0.0
        # Per-wave validation table on CAL.
        by_wave = []
        for wave in WAVES:
            w = data[data["wave"] == wave]
            by_wave.append({
                "wave": wave,
                "true_occupancy": round(float(w["reference_occ"].mean()), 4),
                "corrected_occupancy": round(float(w["posterior_occ"].mean()), 4),
                "naive_presence_rate": round(float(w["naive_presence"].mean()), 4),
            })
        return {
            "method": "5-fold cross-validation grouped by CAL site; metrics compare posterior occupancy to reference occupancy.",
            "n_units": int(len(data)),
            "posterior": {
                "auc": round(float(roc_auc_score(y, p)), 4),
                "brier": round(float(brier_score_loss(y, p)), 4),
                "log_loss": round(float(log_loss(y, p)), 4),
                "mean_predicted": round(float(p.mean()), 4),
                "mean_observed": round(float(y.mean()), 4),
            },
            "naive": {
                "auc": round(float(roc_auc_score(y, p_naive)), 4),
                "brier": round(float(brier_score_loss(y, p_naive)), 4),
                "log_loss": round(float(log_loss(y, p_naive)), 4),
                "mean_predicted": round(float(p_naive.mean()), 4),
                "mean_observed": round(float(y.mean()), 4),
            },
            "calibration": calibration,
            "trend_correlation": round(trend_corr, 4),
            "trend_mae": round(trend_mae, 4),
            "genuine_loss_detection": {
                "threshold": 0.5,
                "true_losses": int(true_loss.sum()),
                "predicted_losses": int(pred_loss.sum()),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(2 * precision * recall / (precision + recall), 4)
                if precision + recall else 0.0,
                "naive_precision": round(n_precision, 4),
                "naive_recall": round(n_recall, 4),
            },
            "by_wave": by_wave,
        }

    # --- final prediction on all sites with uncertainty ------------------
    def predict_all(self, n_draws: int = 80, seed: int = 42) -> PredictionResult:
        models = self.fit(set(self.cal_ids))
        arrays = self._prepare_arrays(set(self.sites["site_id"]))
        U = arrays["U"]
        ll1, ll0, ndet, nsurv, effort = self._combine_logs(arrays, models)
        rng = np.random.default_rng(seed)
        thetas = {name: model.sample_thetas(rng, n_draws) for name, model in models.items()}
        # Pre-scale design matrices once so each draw is a single matrix-vector product.
        Zd_det_tp = models["tp"].scaled_design(arrays["X_det"])
        Zd_det_fp = models["fp"].scaled_design(arrays["X_det"])
        Zd_init = models["init"].scaled_design(arrays["X_init"])
        Zd_trans_ext = models["ext"].scaled_design(arrays["X_trans"])
        Zd_trans_col = models["col"].scaled_design(arrays["X_trans"])
        y = arrays["y_det"]
        marg_draws = np.empty((n_draws, U, 4))
        loss_draws = np.empty((n_draws, U))
        for d in range(n_draws):
            z11 = Zd_det_tp @ thetas["tp"][d]
            log_p11 = -np.logaddexp(0.0, -z11)
            log_q11 = -np.logaddexp(0.0, z11)
            l1_rows = y * log_p11 + (1 - y) * log_q11
            z01 = Zd_det_fp @ thetas["fp"][d]
            log_p01 = -np.logaddexp(0.0, -z01)
            log_q01 = -np.logaddexp(0.0, z01)
            l0_rows = y * log_p01 + (1 - y) * log_q01
            d_ll1 = np.bincount(arrays["group"], weights=l1_rows,
                                minlength=U * 4).reshape(U, 4)
            d_ll0 = np.bincount(arrays["group"], weights=l0_rows,
                                minlength=U * 4).reshape(U, 4)
            pi0 = expit(Zd_init @ thetas["init"][d])
            ext = np.zeros((U, 4))
            col = np.zeros((U, 4))
            ext[:, 1:] = expit(Zd_trans_ext @ thetas["ext"][d]).reshape(U, 3)
            col[:, 1:] = expit(Zd_trans_col @ thetas["col"][d]).reshape(U, 3)
            m, lp = path_posterior(d_ll1, d_ll0, pi0, ext, col)
            marg_draws[d] = m
            loss_draws[d] = lp
        return self._build_result(arrays, marg_draws, loss_draws, ndet, nsurv, effort,
                                  models, n_draws)

    def _build_result(self, arrays, marg_draws, loss_draws, ndet, nsurv, effort,
                      models, n_draws) -> PredictionResult:
        units = arrays["units"].copy()
        U = arrays["U"]
        occ_mean = marg_draws.mean(axis=0)
        occ_sd = marg_draws.std(axis=0)
        occ_lo = np.quantile(marg_draws, 0.05, axis=0)
        occ_hi = np.quantile(marg_draws, 0.95, axis=0)
        loss_mean = loss_draws.mean(axis=0)
        loss_sd = loss_draws.std(axis=0)
        loss_lo = np.quantile(loss_draws, 0.05, axis=0)
        loss_hi = np.quantile(loss_draws, 0.95, axis=0)
        change_draws = marg_draws[:, :, 3] - marg_draws[:, :, 0]
        change_mean = change_draws.mean(axis=0)
        change_lo = np.quantile(change_draws, 0.05, axis=0)
        change_hi = np.quantile(change_draws, 0.95, axis=0)

        # Long table: one row per site / species / wave.
        prob = arrays["grid"][["site_id", "region", "split", "species_id", "wave",
                               "guild", "conservation_weight", "reference_occ",
                               "audit_cost"]].copy()
        for w in range(4):
            prob[f"occ_w{w}"] = np.repeat(occ_mean[:, w], 4)
            prob[f"occ_w{w}_sd"] = np.repeat(occ_sd[:, w], 4)
            prob[f"occ_w{w}_ci_low"] = np.repeat(occ_lo[:, w], 4)
            prob[f"occ_w{w}_ci_high"] = np.repeat(occ_hi[:, w], 4)
            prob[f"n_detections_w{w}"] = np.repeat(ndet[:, w], 4)
            prob[f"n_surveys_w{w}"] = np.repeat(nsurv[:, w], 4)
            prob[f"effort_minutes_w{w}"] = np.repeat(effort[:, w], 4)
        # Keep only the row's own wave probability in simple columns.
        wave_index = prob["wave"].map({w: i for i, w in enumerate(WAVES)}).to_numpy()
        row_occ = occ_mean[np.arange(U * 4) // 4, wave_index]
        row_sd = occ_sd[np.arange(U * 4) // 4, wave_index]
        row_lo = occ_lo[np.arange(U * 4) // 4, wave_index]
        row_hi = occ_hi[np.arange(U * 4) // 4, wave_index]
        prob.insert(prob.columns.get_loc("guild"), "posterior_occupancy", row_occ)
        prob.insert(prob.columns.get_loc("guild"), "posterior_sd", row_sd)
        prob.insert(prob.columns.get_loc("guild"), "posterior_ci_low", row_lo)
        prob.insert(prob.columns.get_loc("guild"), "posterior_ci_high", row_hi)
        prob["loss_probability"] = np.repeat(loss_mean, 4)
        prob["loss_ci_low"] = np.repeat(loss_lo, 4)
        prob["loss_ci_high"] = np.repeat(loss_hi, 4)
        prob["n_surveys"] = nsurv.reshape(-1)
        prob["n_detections"] = ndet.reshape(-1)
        prob["effort_minutes"] = effort.reshape(-1)
        prob["naive_presence"] = (ndet > 0).astype(float).reshape(-1)
        # Prior-only occupancy (before the survey likelihood) for context.
        pi0, ext, col = self._prior_params(arrays, models)
        prior_log = log_path_prior(pi0, ext, col)
        prior_log -= prior_log.max(axis=1, keepdims=True)
        pw = np.exp(prior_log)
        pw /= pw.sum(axis=1, keepdims=True)
        prior_marg = pw @ PATHS
        prob["prior_occupancy"] = prior_marg[np.arange(U * 4) // 4, wave_index]
        prob = prob.round({c: 6 for c in prob.select_dtypes(include=[float]).columns})

        # Per site-species summary and trend flags.
        trend = units[["site_id", "region", "split", "species_id",
                       "conservation_weight"]].copy()
        trend = trend.merge(
            self.data.species[["species_id", "guild"]], on="species_id", how="left"
        )
        trend["is_cal"] = trend["split"] == "CAL"
        for w in range(4):
            trend[f"occ_w{w}"] = occ_mean[:, w]
            trend[f"naive_presence_w{w}"] = (ndet[:, w] > 0).astype(int)
            trend[f"naive_count_w{w}"] = ndet[:, w].astype(int)
            trend[f"effort_minutes_w{w}"] = effort[:, w]
        trend["occ_change_w3_w0"] = change_mean
        trend["occ_change_ci_low"] = change_lo
        trend["occ_change_ci_high"] = change_hi
        trend["loss_prob"] = loss_mean
        trend["loss_sd"] = loss_sd
        trend["loss_ci_low"] = loss_lo
        trend["loss_ci_high"] = loss_hi
        trend["naive_presence_change"] = trend["naive_presence_w3"] - trend["naive_presence_w0"]
        trend["naive_count_change"] = trend["naive_count_w3"] - trend["naive_count_w0"]
        trend["apparent_decline"] = (
            (trend["naive_presence_w0"] == 1) & (trend["naive_presence_w3"] == 0)
        )
        trend["genuine_loss"] = trend["loss_prob"] >= 0.5
        trend["misleading_decline"] = (
            trend["apparent_decline"]
            & (trend["loss_prob"] < 0.2)
            & (trend["occ_w3"] >= 0.5)
        )
        trend["hidden_loss"] = trend["genuine_loss"] & (~trend["apparent_decline"])
        trend["expected_conservation_loss"] = (
            trend["conservation_weight"] * trend["loss_prob"]
        )
        trend["loss_uncertainty"] = (
            trend["conservation_weight"] * 4.0 * trend["loss_prob"] * (1.0 - trend["loss_prob"])
        )
        trend["priority_value"] = (
            trend["expected_conservation_loss"] + 0.5 * trend["loss_uncertainty"]
        )
        trend["reference_occ_w0"] = np.nan
        trend["reference_occ_w3"] = np.nan
        if "reference_occ" in prob.columns:
            piv = prob.pivot_table(index=["site_id", "species_id"], columns="wave",
                                   values="reference_occ", aggfunc="first")
            key = pd.MultiIndex.from_frame(trend[["site_id", "species_id"]])
            if "W0" in piv.columns:
                trend["reference_occ_w0"] = piv["W0"].reindex(key).to_numpy()
            if "W3" in piv.columns:
                trend["reference_occ_w3"] = piv["W3"].reindex(key).to_numpy()
        trend = trend.round({c: 6 for c in trend.select_dtypes(include=[float]).columns})

        regions = self._regional_summary(trend, marg_draws, loss_draws)
        field_plan = self._optimize_field_plan(trend, budget=30, min_per_region=2)
        bias = self._bias_table(prob)
        cv, validation = self.cross_validate()
        return PredictionResult(
            probabilities=prob,
            trends=trend,
            regions=regions,
            field_plan=field_plan,
            bias_table=bias,
            validation=validation,
            cv_predictions=cv,
            n_draws=n_draws,
        )

    # --- regional intelligence -------------------------------------------
    def _regional_summary(self, trends: pd.DataFrame, marg_draws: np.ndarray,
                          loss_draws: np.ndarray) -> list[dict[str, Any]]:
        blind = trends[trends["split"] == "BLIND"]
        rows: list[dict[str, Any]] = []
        for region in sorted(trends["region"].unique()):
            mask = ((trends["split"] == "BLIND") & (trends["region"] == region)).to_numpy()
            if not mask.any():
                continue
            cw = trends.loc[mask, "conservation_weight"].to_numpy(float)
            mean_occ_draws = marg_draws[:, mask, :].mean(axis=1)  # D x 4
            change_draws = mean_occ_draws[:, 3] - mean_occ_draws[:, 0]
            exp_loss_draws = (loss_draws[:, mask] * cw[None, :]).sum(axis=1)
            unc_draws = ((4.0 * loss_draws[:, mask] * (1.0 - loss_draws[:, mask]))
                         * cw[None, :]).sum(axis=1)
            sub = blind[blind["region"] == region]
            row = {
                "region": region,
                "scope": "BLIND",
                "sites": int(sub["site_id"].nunique()),
                "units": int(len(sub)),
                "mean_occ_w0": round(float(mean_occ_draws[:, 0].mean()), 4),
                "mean_occ_w1": round(float(mean_occ_draws[:, 1].mean()), 4),
                "mean_occ_w2": round(float(mean_occ_draws[:, 2].mean()), 4),
                "mean_occ_w3": round(float(mean_occ_draws[:, 3].mean()), 4),
                "occ_change": round(float(change_draws.mean()), 4),
                "occ_change_ci_low": round(float(np.quantile(change_draws, 0.05)), 4),
                "occ_change_ci_high": round(float(np.quantile(change_draws, 0.95)), 4),
                "expected_conservation_loss": round(float(exp_loss_draws.mean()), 4),
                "expected_conservation_loss_ci_low": round(float(np.quantile(exp_loss_draws, 0.05)), 4),
                "expected_conservation_loss_ci_high": round(float(np.quantile(exp_loss_draws, 0.95)), 4),
                "loss_uncertainty": round(float(unc_draws.mean()), 4),
                "priority_score": round(float(exp_loss_draws.mean() + 0.5 * unc_draws.mean()), 4),
                "genuine_losses": int(sub["genuine_loss"].sum()),
                "misleading_declines": int(sub["misleading_decline"].sum()),
                "hidden_losses": int(sub["hidden_loss"].sum()),
                "naive_presence_w0": round(float(sub["naive_presence_w0"].mean()), 4),
                "naive_presence_w3": round(float(sub["naive_presence_w3"].mean()), 4),
            }
            rows.append(row)
        rows.sort(key=lambda r: r["priority_score"], reverse=True)
        for i, row in enumerate(rows, start=1):
            row["priority_rank"] = i
        return rows

    # --- field verification optimisation ---------------------------------
    def _optimize_field_plan(self, trends: pd.DataFrame, budget: int,
                             min_per_region: int) -> dict[str, Any]:
        blind = trends[trends["split"] == "BLIND"]
        site_rows = (blind.groupby(["site_id", "region"], as_index=False)
                     .agg(expected_loss=("expected_conservation_loss", "sum"),
                          uncertainty=("loss_uncertainty", "sum"),
                          value=("priority_value", "sum")))
        sites = self.data.sites[["site_id", "region", "audit_cost"]]
        site_rows = site_rows.merge(
            sites, on=["site_id", "region"], how="left"
        )
        items_by_region: dict[str, list[dict[str, Any]]] = {}
        for _, row in site_rows.iterrows():
            items_by_region.setdefault(str(row["region"]), []).append({
                "site_id": str(row["site_id"]),
                "region": str(row["region"]),
                "audit_cost": int(row["audit_cost"]),
                "value": float(row["value"]),
                "expected_conservation_loss": float(row["expected_loss"]),
                "loss_uncertainty": float(row["uncertainty"]),
            })
        # Add top target species to each site.
        for region, items in items_by_region.items():
            for item in items:
                sub = blind[blind["site_id"] == item["site_id"]].copy()
                sub["target_score"] = (sub["expected_conservation_loss"]
                                       + 0.5 * sub["loss_uncertainty"])
                sub = sub.sort_values("target_score", ascending=False).head(3)
                item["targets"] = [
                    {"species_id": str(r["species_id"]),
                     "loss_probability": round(float(r["loss_prob"]), 3),
                     "conservation_weight": int(r["conservation_weight"])}
                    for _, r in sub.iterrows()
                ]
        regions = sorted(items_by_region)
        region_dp: dict[str, dict[tuple[int, int], tuple[float, tuple[int, ...]]]] = {}
        for region in regions:
            items = items_by_region[region]
            dp: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {(0, 0): (0.0, ())}
            for idx, item in enumerate(items):
                cost = item["audit_cost"]
                value = item["value"]
                new_dp = dict(dp)
                for (c, cnt), (val, chosen) in dp.items():
                    nc, ncnt = c + cost, cnt + 1
                    if nc > budget:
                        continue
                    key = (nc, ncnt)
                    cand = (val + value, chosen + (idx,))
                    if key not in new_dp or cand[0] > new_dp[key][0]:
                        new_dp[key] = cand
                dp = new_dp
            region_dp[region] = dp
        # Combine regions with the minimum representation rule.
        state: dict[int, tuple[float, list[tuple[str, int, int, float, tuple[int, ...]]]]] = {
            0: (0.0, [])
        }
        for region in regions:
            next_state: dict[int, tuple[float, list[tuple[str, int, int, float, tuple[int, ...]]]]] = {}
            for total_cost, (total_val, chosen) in state.items():
                for (c, cnt), (val, sel) in region_dp[region].items():
                    if cnt < min_per_region:
                        continue
                    nt = total_cost + c
                    if nt > budget:
                        continue
                    cand_val = total_val + val
                    if nt not in next_state or cand_val > next_state[nt][0]:
                        next_state[nt] = (cand_val, chosen + [(region, c, cnt, val, sel)])
            state = next_state
        if not state:
            raise ValueError("no feasible field verification plan under the budget")
        best_cost = max(state, key=lambda c: (state[c][0], -c))
        _, chosen_regions = state[best_cost]
        selected: list[dict[str, Any]] = []
        for region, c, cnt, val, sel in chosen_regions:
            for idx in sel:
                selected.append(items_by_region[region][idx])
        selected.sort(key=lambda x: (x["region"], -x["value"]))
        counts = {r: sum(1 for s in selected if s["region"] == r) for r in regions}
        total_cost = sum(s["audit_cost"] for s in selected)
        total_value = sum(s["value"] for s in selected)
        return {
            "scope": "BLIND",
            "method": "exact dynamic programming (budget = audit_cost units)",
            "budget": budget,
            "min_per_region": min_per_region,
            "budget_used": int(total_cost),
            "remaining": int(budget - total_cost),
            "n_sites": len(selected),
            "sites_per_region": counts,
            "total_value": round(float(total_value), 4),
            "selected": [
                {
                    "site_id": s["site_id"],
                    "region": s["region"],
                    "audit_cost": s["audit_cost"],
                    "priority_value": round(s["value"], 4),
                    "expected_conservation_loss": round(s["expected_conservation_loss"], 4),
                    "loss_uncertainty": round(s["loss_uncertainty"], 4),
                    "targets": s["targets"],
                }
                for s in selected
            ],
        }

    # --- sampling-bias diagnostics ----------------------------------------
    def _bias_table(self, prob: pd.DataFrame) -> list[dict[str, Any]]:
        surveys = self.data.surveys.copy()
        det = self.data.detections.merge(
            surveys[["survey_id", "site_id", "wave", "active_minutes", "modality"]],
            on="survey_id", how="left",
        )
        det["valid"] = det["active_minutes"].fillna(0) > 0
        raw_det = det[det["valid"]].groupby("wave")["y"].sum()
        presence = (det[det["valid"]].groupby(["site_id", "species_id", "wave"])["y"]
                    .max().reset_index().groupby("wave")["y"].mean())
        rows = []
        for wave in WAVES:
            s = surveys[surveys["wave"] == wave]
            effort_minutes = float(s["active_minutes"].fillna(0).sum())
            raw = float(raw_det.get(wave, 0.0))
            p_all = prob[prob["wave"] == wave]
            p_blind = p_all[p_all["split"] == "BLIND"]
            rows.append({
                "wave": wave,
                "surveys": int(len(s)),
                "active_minutes_total": round(effort_minutes, 1),
                "active_minutes_mean": round(float(s["active_minutes"].mean()), 1),
                "firmware_f2_share": round(float((s["firmware"] == "F2").mean()), 3),
                "noise_index_mean": round(float(s["noise_index"].mean()), 3),
                "raw_detections": int(raw),
                "detections_per_100_active_minutes": round(raw / effort_minutes * 100.0, 3)
                if effort_minutes else 0.0,
                "naive_site_species_presence_rate": round(float(presence.get(wave, 0.0)), 4),
                "corrected_occupancy_all": round(float(p_all["posterior_occupancy"].mean()), 4),
                "corrected_occupancy_blind": round(float(p_blind["posterior_occupancy"].mean()), 4),
            })
        return rows
