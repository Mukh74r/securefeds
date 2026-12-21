"""Load and clean the Ghost Population supplementary datasets.

The raw CSV files contain several data inconsistencies that would bias any
naive analysis if left in place:

* mixed case and stray spaces in ids, waves, modalities and firmware labels;
* 104 exact duplicate survey rows and their duplicate detector rows;
* detector flags written as 0/1 or false/true, plus missing reports;
* impossible values: negative minutes, indices outside [0, 1], habitat values
  below 0 or above 1, negative event counts, model scores outside [0, 1];
* missing effort, weather and habitat fields.

This module returns clean tables and a quality report. It does not touch the
BLIND reference occupancy (there is none in the supplied files). CAL sites are
identified as the sites present in ``reference_occupancy.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WAVES = ["W0", "W1", "W2", "W3"]
HABITAT_COLS = [
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
]
# Condition / effort columns in surveys.csv
CONDITION_COLS = ["noise_index", "obstruction_index", "rain_index"]


@dataclass
class GhostData:
    surveys: pd.DataFrame
    detections: pd.DataFrame
    sites: pd.DataFrame
    habitat: pd.DataFrame
    species: pd.DataFrame
    reference: pd.DataFrame
    quality: dict
    dataset_dir: Path


def _clean_text(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip outer spaces and upper-case text. Return the new series and fixes."""
    original = series.astype("string")
    cleaned = original.str.strip().str.upper()
    changed = int((original != cleaned).fillna(False).sum())
    return cleaned, changed


def _dataset_dir(base: Path) -> Path:
    """Find the folder that holds the six CSV files."""
    candidates = [
        base,
        base / "PS2_THE_GHOST_POPULATION_Datasets_Final",
        base / "ghost_population" / "PS2_THE_GHOST_POPULATION_Datasets_Final",
    ]
    wanted = {"species.csv", "sites.csv", "surveys.csv", "detector_outputs.csv",
              "reference_occupancy.csv", "habitat_by_wave.csv"}
    for candidate in candidates:
        if candidate.exists() and all((candidate / f).exists() for f in wanted):
            return candidate
    raise FileNotFoundError(
        "Ghost Population CSV files not found. Expected them in "
        f"{base} or {base / 'PS2_THE_GHOST_POPULATION_Datasets_Final'}."
    )


def load_ghost_datasets(base_dir: Path) -> GhostData:
    """Read the six CSV files, clean them and build a quality report."""
    dataset_dir = _dataset_dir(Path(base_dir))
    raw = {
        name: pd.read_csv(dataset_dir / f"{name}.csv")
        for name in ["species", "sites", "surveys", "detector_outputs",
                     "reference_occupancy", "habitat_by_wave"]
    }
    fixes: dict[str, int] = {}
    text_fixed = 0

    # --- species ---------------------------------------------------------
    species = raw["species"].copy()
    species["species_id"], n = _clean_text(species["species_id"])
    text_fixed += n
    species["guild"], n = _clean_text(species["guild"])
    text_fixed += n
    for col in ["audio_suitability", "camera_suitability", "conservation_weight"]:
        species[col] = pd.to_numeric(species[col], errors="coerce")
    species = species.sort_values("species_id").reset_index(drop=True)

    # --- sites -----------------------------------------------------------
    sites = raw["sites"].copy()
    for col in ["site_id", "region"]:
        sites[col], n = _clean_text(sites[col])
        text_fixed += n
    for col in ["elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]:
        sites[col] = pd.to_numeric(sites[col], errors="coerce")
    sites = sites.drop_duplicates(subset=["site_id"]).reset_index(drop=True)

    # --- reference occupancy (CAL labels) --------------------------------
    reference = raw["reference_occupancy"].copy()
    for col in ["site_id", "wave"]:
        reference[col], n = _clean_text(reference[col])
        text_fixed += n
    reference["species_id"], n = _clean_text(reference["species_id"])
    text_fixed += n
    reference["occupied"] = pd.to_numeric(reference["occupied"], errors="coerce").astype("Int64")
    reference = reference.drop_duplicates(subset=["site_id", "species_id", "wave"]).reset_index(drop=True)
    cal_sites = set(reference["site_id"].unique())
    sites["is_cal"] = sites["site_id"].isin(cal_sites)

    # --- surveys ---------------------------------------------------------
    surveys = raw["surveys"].copy()
    for col in ["survey_id", "site_id", "wave", "modality", "firmware", "time_of_day"]:
        surveys[col], n = _clean_text(surveys[col])
        text_fixed += n
    before = len(surveys)
    surveys = surveys.drop_duplicates().reset_index(drop=True)
    fixes["duplicate_survey_rows_removed"] = before - len(surveys)
    for col in ["scheduled_minutes", "active_minutes", "noise_index", "obstruction_index", "rain_index"]:
        surveys[col] = pd.to_numeric(surveys[col], errors="coerce")
    # Effort cannot be negative or above the scheduled minutes.
    active = surveys["active_minutes"]
    bad_active = int(((active < 0) | (active > surveys["scheduled_minutes"])).fillna(False).sum())
    fixes["active_minutes_out_of_range_fixed"] = bad_active
    surveys["active_minutes"] = active.clip(lower=0, upper=surveys["scheduled_minutes"])
    # Condition indices should be fractions between 0 and 1.
    bad_cond = 0
    missing_cond = 0
    for col in CONDITION_COLS:
        s = surveys[col]
        bad_cond += int(((s < 0) | (s > 1)).fillna(False).sum())
        missing_cond += int(s.isna().sum())
        surveys[col] = s.clip(0, 1)
    fixes["condition_index_out_of_range_fixed"] = bad_cond
    fixes["missing_condition_values_imputed_later"] = missing_cond
    fixes["missing_active_minutes"] = int(surveys["active_minutes"].isna().sum())

    # --- habitat by wave -------------------------------------------------
    habitat_raw = raw["habitat_by_wave"].copy()
    habitat = habitat_raw.copy()
    for col in ["site_id", "wave"]:
        habitat[col], n = _clean_text(habitat[col])
        text_fixed += n
    before = len(habitat)
    habitat = habitat.drop_duplicates(subset=["site_id", "wave"]).reset_index(drop=True)
    fixes["duplicate_habitat_rows_removed"] = before - len(habitat)
    bad_hab = 0
    missing_hab = 0
    for col in HABITAT_COLS:
        s = pd.to_numeric(habitat[col], errors="coerce")
        bad_hab += int(((s < 0) | (s > 1)).fillna(False).sum())
        missing_hab += int(s.isna().sum())
        habitat[col] = s.clip(0, 1)
    fixes["habitat_values_out_of_range_fixed"] = bad_hab
    fixes["missing_habitat_values_imputed"] = missing_hab
    # Fill a missing habitat value from the same site across waves, then from
    # the same wave, then from the overall median. This keeps the site profile.
    habitat = habitat.sort_values(["site_id", "wave"]).reset_index(drop=True)
    for col in HABITAT_COLS:
        habitat[col] = habitat.groupby("site_id")[col].transform(lambda s: s.fillna(s.mean()))
        habitat[col] = habitat[col].fillna(habitat.groupby("wave")[col].transform("mean"))
        habitat[col] = habitat[col].fillna(habitat[col].median())
    # Make sure every site has all four waves and add change since last wave.
    full_grid = pd.MultiIndex.from_product(
        [sorted(sites["site_id"].unique()), WAVES], names=["site_id", "wave"]
    ).to_frame(index=False)
    habitat = full_grid.merge(habitat, on=["site_id", "wave"], how="left")
    for col in HABITAT_COLS:
        habitat[col] = habitat.groupby("site_id")[col].transform(lambda s: s.fillna(s.mean()))
        habitat[col] = habitat[col].fillna(habitat[col].median())
        habitat["d_" + col] = habitat.groupby("site_id")[col].diff().fillna(0.0)

    # --- detector outputs ------------------------------------------------
    det_raw = raw["detector_outputs"].copy()
    det = det_raw.copy()
    for col in ["survey_id", "species_id"]:
        det[col], n = _clean_text(det[col])
        text_fixed += n
    tokens = det["reported_detection"].astype("string").str.strip().str.lower()
    text_bool = int(tokens.isin(["true", "false"]).fillna(False).sum())
    fixes["reported_detection_true_false_values_mapped"] = text_bool
    fixes["missing_reported_detection_values"] = int(tokens.isna().sum())
    det["y"] = pd.to_numeric(tokens.map({"1": "1", "0": "0", "true": "1", "false": "0"}),
                             errors="coerce")
    score = pd.to_numeric(det["model_score"], errors="coerce")
    fixes["model_score_out_of_range_clipped"] = int(((score < 0) | (score > 1)).fillna(False).sum())
    det["model_score"] = score.clip(0, 1)
    events = pd.to_numeric(det["event_count"], errors="coerce")
    fixes["negative_event_counts_fixed"] = int((events < 0).fillna(False).sum())
    det["event_count"] = events.clip(lower=0)

    # Deduplicate detector rows. Duplicate survey ids produced identical rows.
    pairs_before = len(det)
    conflicts = int(
        det.groupby(["survey_id", "species_id"])["y"].nunique().gt(1).sum()
    )
    det = det.drop_duplicates(subset=["survey_id", "species_id"], keep="first").reset_index(drop=True)
    fixes["duplicate_detector_rows_removed"] = pairs_before - len(det)
    fixes["conflicting_detector_duplicates"] = conflicts
    text_fixed_total = text_fixed
    fixes["text_values_normalised"] = text_fixed_total

    # Join surveys to detector outputs to count informative rows.
    joined = det.merge(surveys[["survey_id", "active_minutes"]], on="survey_id", how="left")
    no_effort = joined["active_minutes"].fillna(0) <= 0
    missing_with_effort = (~no_effort) & joined["y"].isna()
    informative = (~no_effort) & joined["y"].notna()
    fixes["detector_rows_with_no_effort_excluded"] = int(no_effort.sum())
    fixes["detector_rows_missing_flag_with_effort_excluded"] = int(missing_with_effort.sum())
    fixes["informative_detector_rows"] = int(informative.sum())

    quality = {
        "dataset_dir": str(dataset_dir),
        "raw_rows": {k: int(len(v)) for k, v in raw.items()},
        "clean_rows": {
            "species": int(len(species)),
            "sites": int(len(sites)),
            "surveys": int(len(surveys)),
            "detections": int(len(det)),
            "reference_occupancy": int(len(reference)),
            "habitat_by_wave": int(len(habitat)),
        },
        "fixes": fixes,
        "coverage": {
            "sites_total": int(sites["site_id"].nunique()),
            "cal_sites": int(sites["is_cal"].sum()),
            "blind_sites": int((~sites["is_cal"]).sum()),
            "species": int(species["species_id"].nunique()),
            "waves": WAVES,
            "surveys": int(surveys["survey_id"].nunique()),
            "site_species_wave_units": int(sites["site_id"].nunique() * species["species_id"].nunique() * len(WAVES)),
            "cal_labelled_units": int(len(reference)),
        },
    }

    return GhostData(
        surveys=surveys,
        detections=det[["survey_id", "species_id", "y", "model_score", "event_count"]],
        sites=sites,
        habitat=habitat,
        species=species,
        reference=reference,
        quality=quality,
        dataset_dir=dataset_dir,
    )
