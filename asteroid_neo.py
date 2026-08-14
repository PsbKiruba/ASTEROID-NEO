#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from tier_c_trust import evaluate_tier_c_trust


try:
    from astropy import constants as _astropy_constants  # type: ignore

    GM_SUN_M3_S2 = float(_astropy_constants.GM_sun.value)
    GM_EARTH_M3_S2 = float(_astropy_constants.GM_earth.value)
except Exception:
    # IAU 2015 nominal solar gravitational parameter, used only if astropy is
    # unavailable. This is a physical constant, not an object-specific input.
    GM_SUN_M3_S2 = 1.3271244e20
    GM_EARTH_M3_S2 = 3.98600435436e14


try:
    from scipy import constants as _scipy_constants  # type: ignore

    AU_M = float(_scipy_constants.astronomical_unit)
    G_SI = float(_scipy_constants.gravitational_constant)
    C_M_S = float(_scipy_constants.speed_of_light)
except Exception:
    # CODATA/IAU constants. Only used if scipy.constants is unavailable.
    AU_M = 149_597_870_700.0
    G_SI = 6.67430e-11
C_M_S = 299_792_458.0


AU_KM = AU_M / 1000.0
SECONDS_PER_DAY = 86_400.0
J2000_OBLIQUITY_RAD = math.radians(23.439291111)
ARCSEC_PER_RAD = 206_264.80624709636
EARTH_J2 = 1.08262668e-3
EARTH_EQUATORIAL_RADIUS_AU = 6_378_136.3 / AU_M

SBDB_API = "https://ssd-api.jpl.nasa.gov/sbdb.api"
CAD_API = "https://ssd-api.jpl.nasa.gov/cad.api"
SENTRY_API = "https://ssd-api.jpl.nasa.gov/sentry.api"
HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"


# Planetary gravitational parameters are IAU/JPL nominal values used by the
# optional N-body experiment when astropy is unavailable. The ephemeris positions
# are still retrieved live from JPL Horizons at runtime.
PLANETARY_PERTURBERS = {
    "sun": {"command": "10", "gm_m3_s2": GM_SUN_M3_S2},
    "mercury": {"command": "199", "gm_m3_s2": 2.2032e13},
    "venus": {"command": "299", "gm_m3_s2": 3.24858592e14},
    "earth": {"command": "399", "gm_m3_s2": GM_EARTH_M3_S2},
    "moon": {"command": "301", "gm_m3_s2": 4.9048695e12},
    "mars": {"command": "499", "gm_m3_s2": 4.2828375214e13},
    "jupiter": {"command": "599", "gm_m3_s2": 1.26686534e17},
    "saturn": {"command": "699", "gm_m3_s2": 3.7931187e16},
    "uranus": {"command": "799", "gm_m3_s2": 5.793939e15},
    "neptune": {"command": "899", "gm_m3_s2": 6.836529e15},
    # The trailing semicolon selects the numbered small body in Horizons.
    # Bare 200000x SPK IDs are interpreted as out-of-range asteroid numbers.
    "ceres": {"command": "1;", "gm_m3_s2": 6.262890e10},
    "pallas": {"command": "2;", "gm_m3_s2": 1.430000e10},
    "vesta": {"command": "4;", "gm_m3_s2": 1.728800e10},
}


# Values transcribed from the supplied NEO Hypothesis PDF gamma-rule tables.
# They are not empirical constants and are reported as hypothesis provenance.
PDF_SURFACE_GRAVITY = {
    "sun": 275.0,
    "mercury": 3.7,
    "venus": 8.87,
    "earth": 9.81,
    "moon": 1.62,
    "mars": 3.71,
}


PDF_SCALING = {
    "scale": 1.0e9,
    "time_norm": "up",
    "time_cause": "down",
    "acceleration_cause_inverse": "up",
    "trajectory_slip": "down_x2",
    "jsuncritical": "up",
    "neo_phasing": "up_x2",
}


LIKELIHOOD_BANDS = [
    (0.00, 0.20, "Feeble Chance"),
    (0.20, 0.30, "Fly-Bys"),
    (0.30, 0.50, "Transits"),
    (0.50, 0.80, "Maximal Threat: Close Zips"),
    (0.80, 0.90, "Imminent Threat"),
    (0.90, 1.00, "Catastrophe"),
]


N_RANGE_HIGH = tuple(range(11, 15))
N_RANGE_LOW = tuple(range(2, 9))


class SourceError(RuntimeError):
    """Raised when a required online source cannot be retrieved or parsed."""


class SchemaValidationError(RuntimeError):
    """Raised when a generated report or table does not match its expected schema."""


TABLE_SCHEMAS: dict[str, set[str]] = {
    "table_anchor_validation.csv": {
        "cad_date_tdb",
        "cad_jd_tdb",
        "cad_distance_km",
        "horizons_sample_date_tdb",
        "sample_time_offset_hours",
        "horizons_sample_minus_cad_km",
        "horizons_interpolated_minus_cad_km",
        "ml_minus_cad_km",
        "ml_interpolated_minus_cad_km",
    },
    "table_surrogate_timeseries.csv": {
        "jd_tdb",
        "calendar_tdb",
        "horizons_distance_au",
        "global_model_distance_au",
        "surrogate_distance_au",
        "conformal_lo_au",
        "conformal_hi_au",
        "residual_km",
        "locality_score",
    },
    "table_publication_orbital_physics.csv": {
        "jd_tdb",
        "calendar_tdb",
        "geocentric_distance_au",
        "heliocentric_distance_au",
        "geocentric_speed_km_s",
        "range_rate_km_s",
        "surrogate_distance_au",
    },
    "table_publication_hypothesis_parameters.csv": {
        "jd_tdb",
        "calendar_tdb",
        "gi_log10_abs",
        "oi_log10_abs",
        "jsuncritical_median",
        "time_norm_median",
        "locality_score",
    },
    "table_tensorflow_gate_diagnostics.csv": {
        "gate",
        "candidate_blend_strength",
        "candidate_rmse_km",
        "accepted_blend_strength",
        "gate_accepted",
        "reference_rmse_km",
        "best_candidate_rmse_km",
    },
    "table_tensorflow_anchor_synthesis.csv": {
        "cad_date_tdb",
        "cad_distance_km",
        "horizons_sample_date_tdb",
        "sample_time_offset_hours",
        "accepted_surrogate_minus_cad_km",
        "global_gate_accepted",
        "local_gate_accepted",
    },
    "table_covariance_gi_oi_cascade_uncertainty.csv": {
        "cad_date_tdb",
        "cad_distance_km",
        "nominal_two_body_distance_km",
        "two_body_nominal_minus_cad_km",
        "covariance_width90_km",
        "gi_oi_cascade_width90_km",
        "clone_count",
    },
    "table_tier_c_od_covariance_forecast.csv": {
        "jd_tdb",
        "calendar_tdb",
        "forecast_validation_sample",
        "nominal_integrated_distance_km",
        "od_covariance_p05_km",
        "od_covariance_p50_km",
        "od_covariance_p95_km",
        "od_covariance_width90_km",
        "sigma_point_count",
    },
    "table_tier_c_astrometry_residuals.csv": {
        "jd_tdb",
        "obsid",
        "station",
        "astcat",
        "fit_role",
        "sigma_arcsec",
        "residual_arcsec",
        "residual_raw_arcsec",
        "residual_debiased_arcsec",
        "residual_east_arcsec",
        "residual_north_arcsec",
        "residual_debiased_east_arcsec",
        "residual_debiased_north_arcsec",
        "debias_east_arcsec",
        "debias_north_arcsec",
        "light_time_days",
        "topocentric_range_au",
        "retained_for_fit",
        "held_out",
        "rejected",
    },
    "table_tier_c_state_substitution_diagnostics.csv": {
        "scenario",
        "horizon_days",
        "jd_tdb",
        "position_error_km",
        "velocity_error_m_s",
        "geocentric_range_error_km",
        "state_origin",
        "state_frame",
    },
    "table_tier_c_force_model_parity.csv": {
        "component",
        "horizons_state_acceleration_au_d2",
        "tier_c_state_acceleration_au_d2",
        "relative_norm_drift",
        "model_status",
    },
    "table_tier_c_encounter_validation.csv": {
        "window",
        "start_jd_tdb",
        "end_jd_tdb",
        "sample_count",
        "rmse_km",
        "mae_km",
        "max_abs_error_km",
        "gate_limit_km",
        "gate_accepted",
    },
    "table_tier_c_clone_bplane.csv": {
        "clone_id",
        "clone_kind",
        "tca_jd_tdb",
        "miss_distance_km",
        "bplane_xi_km",
        "bplane_zeta_km",
        "propagation_status",
    },
    "table_tier_c_radar_residuals.csv": {
        "jd_tdb",
        "measurement_type",
        "observed_value",
        "predicted_value",
        "sigma",
        "normalized_residual",
        "station",
    },
    "table_dynamical_integrator_timeseries.csv": {
        "jd_tdb",
        "calendar_tdb",
        "horizons_geocentric_distance_au",
        "integrated_geocentric_distance_au",
        "integrated_minus_horizons_km",
        "integrated_helio_x_au",
        "integrated_helio_y_au",
        "integrated_helio_z_au",
        "integrated_helio_vx_au_d",
        "integrated_helio_vy_au_d",
        "integrated_helio_vz_au_d",
        "gi_log10_abs",
        "oi_log10_abs",
    },
    "table_dynamical_integrator_anchor_validation.csv": {
        "cad_date_tdb",
        "cad_jd_tdb",
        "cad_distance_km",
        "nearest_sample_offset_hours",
        "integrated_minus_cad_km",
        "horizons_interpolated_minus_cad_km",
    },
}


REPORT_REQUIRED_TOP_LEVEL = {"generated_utc", "target", "standard", "hypothesis", "object"}
REPORT_DYNAMICS_REQUIRED = {
    "enabled",
    "method",
    "n_samples",
    "horizons_step",
    "integrator",
    "validation_mae_km",
    "validation_rmse_km",
    "numerical_diagnostics",
    "anchor_validation",
    "tables",
}

JSON_ARTIFACT_SCHEMAS: dict[str, dict[str, Any]] = {
    "astrometry_fetch_failure.json": {
        "root": dict,
        "required": {
            "status",
            "target",
            "cutoff_date",
            "output",
            "failure_type",
            "message",
            "fallback_used",
            "partial_output_committed",
        },
    },
    "synthetic_od_recovery_report.json": {
        "root": dict,
        "required": {
            "passed",
            "truth_state_au_d",
            "fitted_state_au_d",
            "position_error_km",
            "velocity_error_m_s",
            "fit_rms_arcsec",
            "holdout_rms_arcsec",
            "diagnostics",
        },
    },
    "threshold_report.json": {
        "root": dict,
        "required": {"thresholds", "rows", "checks", "passed"},
    },
    "benchmark_manifest.json": {
        "root": list,
        "item_required": {"target", "profile", "output_dir", "command"},
        "allow_empty": False,
    },
    "benchmark_failures.json": {
        "root": list,
        "item_required": {"target", "profile", "output_dir", "command"},
        "allow_empty": False,
    },
    "sweep_manifest.json": {
        "root": list,
        "item_required": {"name", "output_dir", "command"},
        "allow_empty": False,
    },
    "existing_bundle_sensitivity_summary.json": {
        "root": list,
        "item_required": {"bundle", "n_samples", "validation_rmse_km"},
        "allow_empty": False,
    },
}


def _strict_json_load(path: Path) -> Any:
    def reject_constant(value: str) -> Any:
        raise SchemaValidationError(f"{path} contains non-standard JSON constant {value}")

    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"{path} is not valid JSON: {exc}") from exc


def _validate_finite_json(value: Any, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise SchemaValidationError(f"{location} contains a non-finite number")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise SchemaValidationError(f"{location} contains an invalid object key")
            _validate_finite_json(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite_json(item, f"{location}[{index}]")


def validate_json_artifact(path: Path) -> None:
    """Validate one generated JSON artifact using strict JSON and a registered schema."""
    path = Path(path)
    if not path.exists():
        raise SchemaValidationError(f"Missing generated JSON artifact: {path}")
    payload = _strict_json_load(path)
    _validate_finite_json(payload, path.name)
    if path.name == "report.json":
        if not isinstance(payload, dict):
            raise SchemaValidationError(f"{path} must contain a JSON object")
        validate_report_dict(payload)
        return
    schema = JSON_ARTIFACT_SCHEMAS.get(path.name)
    if schema is None:
        raise SchemaValidationError(f"{path} has no registered JSON artifact schema")
    root_type = schema["root"]
    if not isinstance(payload, root_type):
        raise SchemaValidationError(f"{path} must contain a JSON {root_type.__name__}")
    required = set(schema.get("required", set()))
    if required:
        missing = sorted(required.difference(payload))
        if missing:
            raise SchemaValidationError(f"{path} is missing required keys: {', '.join(missing)}")
    if isinstance(payload, list):
        if not payload and not bool(schema.get("allow_empty", True)):
            raise SchemaValidationError(f"{path} must not contain an empty list")
        item_required = set(schema.get("item_required", set()))
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise SchemaValidationError(f"{path} item {index} must be an object")
            missing = sorted(item_required.difference(item))
            if missing:
                raise SchemaValidationError(f"{path} item {index} is missing keys: {', '.join(missing)}")


def validate_csv_table(path: Path) -> None:
    """Validate one generated CSV table against generic and known table schemas."""
    path = Path(path)
    if not path.exists():
        raise SchemaValidationError(f"Missing generated table: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            raise SchemaValidationError(f"{path} has no CSV header")
        if len(fieldnames) != len(set(fieldnames)):
            raise SchemaValidationError(f"{path} has duplicate columns: {fieldnames}")
        required = TABLE_SCHEMAS.get(path.name)
        if path.name.startswith("table_") and required is None:
            raise SchemaValidationError(f"{path} has no registered output schema")
        if required:
            missing = sorted(required.difference(fieldnames))
            if missing:
                raise SchemaValidationError(f"{path} is missing required columns: {', '.join(missing)}")
        boolean_columns = {
            "forecast_validation_sample",
            "retained_for_fit",
            "held_out",
            "rejected",
            "gate_accepted",
            "global_gate_accepted",
            "local_gate_accepted",
        }
        text_markers = (
            "date",
            "calendar",
            "model",
            "source",
            "role",
            "status",
            "obsid",
                "station",
                "astcat",
                "orbit_id",
                "clone_id",
                "gate",
                "scenario",
                "origin",
                "frame",
                "component",
                "kind",
                "window",
                "measurement_type",
                "propagation",
            )
        nonnegative_markers = (
            "distance",
            "width",
            "sigma",
            "light_time",
            "topocentric_range",
            "clone_count",
            "point_count",
        )
        parsed_rows: list[dict[str, str]] = []
        row_count = 0
        for row_count, row in enumerate(reader, start=1):
            extra_values = row.get(None)
            if extra_values:
                raise SchemaValidationError(f"{path} row {row_count} has extra CSV fields: {extra_values}")
            parsed_rows.append({str(key): str(value or "").strip() for key, value in row.items() if key is not None})
            for column in required or set():
                value = str(row.get(column, "") or "").strip()
                if not value:
                    raise SchemaValidationError(f"{path} row {row_count} has an empty required field: {column}")
                if column in boolean_columns:
                    if value.lower() not in {"true", "false", "1", "0", "yes", "no"}:
                        raise SchemaValidationError(f"{path} row {row_count} has an invalid boolean in {column}: {value}")
                    continue
                if any(marker in column.lower() for marker in text_markers):
                    continue
                try:
                    number = float(value)
                except ValueError as exc:
                    raise SchemaValidationError(
                        f"{path} row {row_count} has a nonnumeric value in {column}: {value}"
                    ) from exc
                if not math.isfinite(number):
                    raise SchemaValidationError(f"{path} row {row_count} has a non-finite value in {column}: {value}")
                if any(marker in column.lower() for marker in nonnegative_markers) and number < 0.0:
                    raise SchemaValidationError(f"{path} row {row_count} has a negative physical quantity in {column}: {value}")
        if row_count == 0:
            raise SchemaValidationError(f"{path} has a header but no data rows")
        if "jd_tdb" in fieldnames and len(parsed_rows) >= 2:
            jd_values = [float(row["jd_tdb"]) for row in parsed_rows]
            pairs = list(zip(jd_values, jd_values[1:]))
            shared_epoch_tables = {
                "table_tier_c_astrometry_residuals.csv",
                "table_tier_c_radar_residuals.csv",
                "table_tier_c_state_substitution_diagnostics.csv",
            }
            allows_shared_epochs = path.name in shared_epoch_tables
            invalid = (
                any(right < left for left, right in pairs)
                if allows_shared_epochs
                else any(right <= left for left, right in pairs)
            )
            if invalid:
                qualifier = "nondecreasing" if allows_shared_epochs else "strictly increasing"
                raise SchemaValidationError(f"{path} jd_tdb values must be {qualifier}")
        for row_number, row in enumerate(parsed_rows, start=1):
            if {"od_covariance_p05_km", "od_covariance_p50_km", "od_covariance_p95_km"}.issubset(row):
                p05 = float(row["od_covariance_p05_km"])
                p50 = float(row["od_covariance_p50_km"])
                p95 = float(row["od_covariance_p95_km"])
                if not p05 <= p50 <= p95:
                    raise SchemaValidationError(f"{path} row {row_number} has unordered covariance quantiles")
            if {"conformal_lo_au", "surrogate_distance_au", "conformal_hi_au"}.issubset(row):
                if not float(row["conformal_lo_au"]) <= float(row["surrogate_distance_au"]) <= float(row["conformal_hi_au"]):
                    raise SchemaValidationError(f"{path} row {row_number} has an invalid conformal interval")
            if path.name == "table_tier_c_astrometry_residuals.csv":
                role = row["fit_role"]
                retained = row["retained_for_fit"].lower() in {"true", "1", "yes"}
                held_out = row["held_out"].lower() in {"true", "1", "yes"}
                rejected = row["rejected"].lower() in {"true", "1", "yes"}
                if sum((retained, held_out, rejected)) != 1:
                    raise SchemaValidationError(f"{path} row {row_number} must have exactly one astrometry role")
                expected_role = "holdout" if held_out else "retained" if retained else "rejected"
                if role != expected_role:
                    raise SchemaValidationError(
                        f"{path} row {row_number} fit_role={role!r} disagrees with role booleans"
                    )


def validate_report_dict(report: dict[str, Any]) -> None:
    """Validate the machine-readable report shape used by downstream tools."""
    missing = sorted(REPORT_REQUIRED_TOP_LEVEL.difference(report))
    if missing:
        raise SchemaValidationError(f"report is missing required top-level keys: {', '.join(missing)}")
    for key in ("standard", "hypothesis", "object"):
        if not isinstance(report.get(key), dict):
            raise SchemaValidationError(f"report.{key} must be an object")
    if not str(report.get("generated_utc", "")).strip() or not str(report.get("target", "")).strip():
        raise SchemaValidationError("report generated_utc and target must be non-empty")
    dynamics = report.get("dynamics")
    if dynamics is not None:
        if not isinstance(dynamics, dict):
            raise SchemaValidationError("report.dynamics must be an object when present")
        missing_dyn = sorted(REPORT_DYNAMICS_REQUIRED.difference(dynamics))
        if missing_dyn:
            raise SchemaValidationError(f"report.dynamics is missing required keys: {', '.join(missing_dyn)}")
        diagnostics = dynamics.get("numerical_diagnostics", {})
        if not isinstance(diagnostics, dict):
            raise SchemaValidationError("report.dynamics.numerical_diagnostics must be an object")
        if diagnostics.get("benchmark_runtime_status") == "failed":
            if int(dynamics.get("n_samples", -1)) != 0:
                raise SchemaValidationError("benchmark failure reports must contain zero dynamics samples")
            if dynamics.get("validation_mae_km") is not None or dynamics.get("validation_rmse_km") is not None:
                raise SchemaValidationError("benchmark failure reports must not fabricate validation metrics")
            if not str(diagnostics.get("benchmark_failure_kind", "")).strip():
                raise SchemaValidationError("benchmark failure reports must identify the failure kind")
            if not str(diagnostics.get("trust_claim", "")).startswith("not forecast evidence"):
                raise SchemaValidationError("benchmark failure reports must reject forecast trust")
            return
        if int(dynamics.get("n_samples", 0)) <= 1:
            raise SchemaValidationError("report.dynamics.n_samples must be greater than one")
        for metric in ("validation_mae_km", "validation_rmse_km"):
            try:
                value = float(dynamics.get(metric))
            except (TypeError, ValueError) as exc:
                raise SchemaValidationError(f"report.dynamics.{metric} must be numeric") from exc
            if not math.isfinite(value) or value < 0.0:
                raise SchemaValidationError(f"report.dynamics.{metric} must be finite and nonnegative")
        if not isinstance(dynamics.get("tables"), list):
            raise SchemaValidationError("report.dynamics.tables must be a list")
        tier = str(diagnostics.get("forecast_tier", ""))
        if tier in {"A", "B", "C"}:
            required_diag = {
                "forecast_protocol",
                "future_object_state_use",
                "initial_state_source",
                "trust_claim",
            }
            missing_diag = sorted(required_diag.difference(diagnostics))
            if missing_diag:
                raise SchemaValidationError(
                    f"tiered dynamics report is missing diagnostics: {', '.join(missing_diag)}"
                )
        if tier in {"B", "C"}:
            if diagnostics.get("future_object_state_use") != "validation_only":
                raise SchemaValidationError("Tier B/C reports must mark future asteroid states as validation_only")
            if int(diagnostics.get("object_state_reference_rows_available_to_integrator", 0)) != 1:
                raise SchemaValidationError("Tier B/C reports must expose exactly one asteroid state row to the integrator")
            if not bool(diagnostics.get("forecast_origin_leq_cutoff")):
                raise SchemaValidationError("Tier B/C forecast origin must not be after the declared cutoff")
        if tier == "C":
            if diagnostics.get("initial_state_source") != "pre_cutoff_astrometry_fit":
                raise SchemaValidationError("Tier C reports must start from a pre-cutoff astrometry fit")
            if diagnostics.get("astrometry_uses_horizons_seed") is not False:
                raise SchemaValidationError("Tier C reports must not use a Horizons asteroid state as an OD seed")
            if diagnostics.get("astrometry_fit_initial_guess_source") != "observation_only_range_grid_multistart":
                raise SchemaValidationError("Tier C reports must use the observation-only OD seed initializer")
            required_tier_c = {
                "astrometry_fit_success",
                "astrometry_fit_exact_polish_status",
                "astrometry_fit_variational_equations_status",
                "astrometry_geometry_validation_status",
                "astrometry_observer_kernel_provenance_status",
                "astrometry_ephemeris_consistency_status",
                "astrometry_state_convention_status",
                "astrometry_state_convention_metadata_status",
                "state_convention_status",
                "astrometry_square_root_information_status",
                "astrometry_holdout_strategy",
                "astrometry_branch_accepted_count",
                "astrometry_state_covariance_transition_status",
                "od_covariance_forecast_status",
                "tier_c_state_substitution_status",
                "tier_c_clone_bplane_status",
                "tier_c_encounter_validation_status",
                "tier_c_forecast_trust_status",
            }
            missing_tier_c = sorted(required_tier_c.difference(diagnostics))
            if missing_tier_c:
                raise SchemaValidationError(
                    "Tier C report is missing trust-contract diagnostics: " + ", ".join(missing_tier_c)
                )
            if diagnostics.get("tier_c_forecast_trust_status") == "accepted":
                trust_metrics = dict(diagnostics)
                trust_metrics.update(
                    {
                        "validation_rmse_km": dynamics.get("validation_rmse_km"),
                        "cad_anchor_required": bool(
                            diagnostics.get("cad_anchor_required", True)
                        ),
                        "tier_c_plus_radar_required": str(
                            diagnostics.get("prediction_mode", "")
                        )
                        == "tier_c_plus_radar_pre_cutoff_forecast",
                        "cad_anchor_rmse_km": diagnostics.get("cad_anchor_integrated_rmse_km"),
                        "nearest_cad_error_km": dynamics.get("cad_validation_error_km"),
                    }
                )
                trust_result = evaluate_tier_c_trust(trust_metrics)
                if not trust_result["accepted"]:
                    raise SchemaValidationError(
                        "Tier C report claims acceptance but fails the shared trust contract: "
                        + ", ".join(trust_result["gate_failures"])
                    )
        if tier == "A" and diagnostics.get("trust_claim") != "not forecast evidence":
            raise SchemaValidationError("Tier A reports must be marked as not forecast evidence")


def validate_report_file(path: Path) -> None:
    path = Path(path)
    validate_json_artifact(path)
    for table_path in sorted(path.parent.glob("table_*.csv")):
        validate_csv_table(table_path)


def validate_output_artifacts(report: AnalysisReport, json_path: Path | None = None) -> None:
    """Validate generated JSON and CSV outputs referenced by a report object."""
    if json_path is not None:
        validate_report_file(json_path)
    validate_report_dict(_json_sanitize(report))
    generated_reports: list[Any] = []
    if report.dynamics is not None:
        generated_reports.append(report.dynamics)
    for generated in generated_reports:
        for table in getattr(generated, "tables", []):
            table_path = Path(table)
            if table_path.suffix.lower() == ".csv":
                validate_csv_table(table_path)


@dataclass(frozen=True)
class SourceRecord:
    name: str
    url: str
    version: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class OrbitElements:
    eccentricity: float
    semi_major_axis_au: float
    perihelion_au: float
    inclination_deg: float
    node_deg: float | None
    peri_arg_deg: float | None
    mean_anomaly_deg: float | None
    period_days: float
    aphelion_au: float
    moid_au: float | None
    epoch_jd: float | None
    orbit_id: str | None
    condition_code: str | None


@dataclass(frozen=True)
class PhysicalParameters:
    absolute_magnitude_h: float | None = None
    diameter_km: float | None = None
    rotation_period_h: float | None = None
    albedo: float | None = None
    non_grav_a1_au_d2: float | None = None
    non_grav_a2_au_d2: float | None = None
    non_grav_a3_au_d2: float | None = None
    non_grav_alpha: float | None = None
    non_grav_k: float | None = None
    non_grav_m: float | None = None
    non_grav_n: float | None = None
    non_grav_r0_au: float | None = None


@dataclass(frozen=True)
class CloseApproach:
    calendar_date_tdb: str
    jd_tdb: float
    distance_au: float
    distance_min_au: float | None
    distance_max_au: float | None
    v_rel_km_s: float | None
    v_inf_km_s: float | None
    t_sigma: str | None
    orbit_id: str | None


@dataclass(frozen=True)
class SentryStatus:
    active: bool
    removed_date: str | None = None
    summary: dict[str, Any] | None = None
    raw_status: str = "unknown"


@dataclass(frozen=True)
class NEOObject:
    designation: str
    fullname: str
    spkid: str | None
    orbit_class_code: str | None
    orbit_class_name: str | None
    neo: bool
    pha: bool
    elements: OrbitElements
    physical: PhysicalParameters
    close_approaches: list[CloseApproach]
    sentry: SentryStatus
    sources: list[SourceRecord]
    covariance: dict[str, Any] | None = None


class _NEOPhysicalProxy:
    def __init__(self, base: Any, physical: PhysicalParameters) -> None:
        self._base = base
        self.physical = physical

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _neo_with_non_grav_parameters(
    neo: Any,
    a1_au_d2: float | None,
    a2_au_d2: float | None,
    a3_au_d2: float | None,
) -> Any:
    physical = replace(
        neo.physical,
        non_grav_a1_au_d2=a1_au_d2,
        non_grav_a2_au_d2=a2_au_d2,
        non_grav_a3_au_d2=a3_au_d2,
    )
    try:
        return replace(neo, physical=physical)
    except TypeError:
        return _NEOPhysicalProxy(neo, physical)


@dataclass(frozen=True)
class RangeStats:
    values: list[float]
    low: float
    median: float
    high: float


@dataclass(frozen=True)
class HypothesisInputs:
    neo_group_from_orbit: str
    neo_group_from_sbdb: str | None
    gamma_ratio: float
    gamma_rule: str
    delta_t_s: float
    orbital_speed_m_s: float
    orbital_tilt_rad: float
    orbital_tilt_deg: float
    eccentricity: float
    focal_distance_m: float
    perihelion_m: float
    selected_approach_date: str | None
    selected_approach_distance_au: float | None


@dataclass(frozen=True)
class HypothesisTerms:
    inputs: HypothesisInputs
    jsuncritical: float
    time_norm: float
    time_cause: float
    acceleration_cause_inverse: float
    trajectory_slip: float
    trajectory_precession: float
    neo_phasing: float
    gravity_neo_phasing: float
    bound_factor: float
    precession_ratio: float
    time_slip: float
    lapse_factor: float
    sequence_1: float
    sequence_2: float
    sequence_3: float
    sequence_4: float
    sequence_5: float
    trajectory_loss: float
    seqcr: float
    new_eccentricity_raw: float
    new_perihelion_m: float
    new_aphelion_m: float
    new_semi_major_axis_m: float
    likelihood_proxy_raw: float
    likelihood_unit_interval: float
    likelihood_band: str
    gi_n_raw: float
    oi_n_raw: float
    oi_cascade: list[float]
    oi_cascade_sum: float
    scaled_terms: dict[str, float]
    range_terms: dict[str, RangeStats]
    caveats: list[str]


@dataclass(frozen=True)
class StandardAssessment:
    source: str
    nearest_approach: CloseApproach | None
    sentry_status: SentryStatus
    pha_by_cneos_rule: bool | None
    notes: list[str]


@dataclass(frozen=True)
class AnalysisReport:
    generated_utc: str
    target: str
    standard: StandardAssessment
    hypothesis: HypothesisTerms
    object: NEOObject
    dynamics: DynamicalPropagationReport | None = None


@dataclass(frozen=True)
class HorizonsVectors:
    center: str
    jd_tdb: list[float]
    calendar_tdb: list[str]
    state_au_d: list[list[float]]
    source: SourceRecord


@dataclass(frozen=True)
class DynamicalPropagationReport:
    enabled: bool
    method: str
    force_model: str
    n_samples: int
    horizons_step: str
    integrator: str
    validation_mae_km: float
    validation_rmse_km: float
    nearest_horizons_date: str
    nearest_horizons_distance_au: float
    nearest_integrated_date: str
    nearest_integrated_distance_au: float
    nearest_integrated_error_km: float
    cad_validation_error_km: float | None
    numerical_diagnostics: dict[str, Any]
    anchor_validation: list[dict[str, Any]]
    figures: list[str]
    tables: list[str]
    publication_assets: list[str]
    caveats: list[str]


@dataclass(frozen=True)
class MLSurrogateReport:
    enabled: bool
    method: str
    training_label_source: str
    feature_names: list[str]
    n_samples: int
    n_train: int
    n_calibration: int
    n_validation: int
    horizons_step: str
    validation_mae_km: float
    validation_rmse_km: float
    nearest_horizons_date: str
    nearest_horizons_distance_au: float
    nearest_ml_date: str
    nearest_ml_distance_au: float
    nearest_ml_error_km: float
    cad_validation_error_km: float | None
    model_scores: dict[str, dict[str, float]]
    ensemble_weights: dict[str, float]
    numerical_diagnostics: dict[str, Any]
    conformal_90_width_km_median: float
    conformal_90_coverage: float
    top_features: list[tuple[str, float]]
    anchor_validation: list[dict[str, Any]]
    figures: list[str]
    tables: list[str]
    publication_assets: list[str]
    caveats: list[str]


def _query_url(url: str, params: dict[str, Any]) -> str:
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    return f"{url}?{query}"


def _http_json(url: str, params: dict[str, Any], timeout: float = 90.0, attempts: int = 5) -> tuple[dict[str, Any], str]:
    full_url = _query_url(url, params)
    cache_dir = Path("outputs") / "jpl_http_cache"
    cache_key = hashlib.sha256(full_url.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{cache_key}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8")), full_url
        except (OSError, json.JSONDecodeError):
            pass
    request = urllib.request.Request(
        full_url,
        headers={
            "User-Agent": "clean-neo-hypothesis/6.0 (+https://ssd.jpl.nasa.gov/api.html)",
            "Accept": "application/json",
        },
    )
    retry_statuses = {429, 500, 502, 503, 504}
    last_error: str | None = None
    attempts = max(1, int(attempts))
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response)
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    tmp_path = cache_path.with_suffix(".tmp")
                    tmp_path.write_text(json.dumps(data), encoding="utf-8")
                    tmp_path.replace(cache_path)
                except OSError:
                    pass
                return data, full_url
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = f"{full_url} returned HTTP {exc.code}: {body[:500]}"
            if exc.code not in retry_statuses or attempt >= attempts:
                raise SourceError(last_error) from exc
        except urllib.error.URLError as exc:
            last_error = f"failed to retrieve {full_url}: {exc}"
            if attempt >= attempts:
                raise SourceError(last_error) from exc
        except TimeoutError as exc:
            last_error = f"failed to retrieve {full_url}: read timed out"
            if attempt >= attempts:
                raise SourceError(last_error) from exc
        except OSError as exc:
            last_error = f"failed to retrieve {full_url}: {exc}"
            if "timed out" not in str(exc).lower() or attempt >= attempts:
                raise SourceError(last_error) from exc
        except Exception as exc:
            raise SourceError(f"failed to retrieve {full_url}: {exc}") from exc
        time.sleep(min(2.0 * attempt * attempt, 30.0))
    raise SourceError(last_error or f"failed to retrieve {full_url}")


def _to_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _element_map(sbdb: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["name"]: item for item in sbdb["orbit"].get("elements", []) if "name" in item}


def _phys_map(sbdb: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["name"]: item for item in sbdb.get("phys_par", []) if "name" in item}


def _model_par_map(sbdb: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["name"]: item for item in sbdb["orbit"].get("model_pars", []) if "name" in item}


def fetch_sbdb(target: str) -> tuple[dict[str, Any], SourceRecord]:
    data, url = _http_json(
        SBDB_API,
        {"sstr": target, "full-prec": "1", "phys-par": "1", "cov": "mat"},
    )
    if "object" not in data or "orbit" not in data:
        raise SourceError(f"SBDB did not return a unique object for {target!r}: {data}")
    sig = data.get("signature", {})
    return data, SourceRecord("JPL SBDB API", url, sig.get("version"), sig.get("source"))


def fetch_cad(
    target: str,
    date_min: str,
    date_max: str,
    dist_max: str,
    *,
    allow_failure: bool = False,
) -> tuple[dict[str, Any], SourceRecord]:
    params = {
        "des": target,
        "date-min": date_min,
        "date-max": date_max,
        "dist-max": dist_max,
        "body": "Earth",
        "sort": "date",
        "diameter": "true",
        "fullname": "true",
    }
    try:
        timeout_seconds = 20.0 if allow_failure else 90.0
        attempts = 2 if allow_failure else 5
        data, url = _http_json(CAD_API, params, timeout=timeout_seconds, attempts=attempts)
    except SourceError as exc:
        if not allow_failure:
            raise
        url = _query_url(CAD_API, params)
        return (
            {"fields": [], "data": [], "error": str(exc)},
            SourceRecord("JPL SBDB Close Approach Data API (unavailable)", url, None, str(exc)),
        )
    sig = data.get("signature", {})
    return data, SourceRecord("JPL SBDB Close Approach Data API", url, sig.get("version"), sig.get("source"))


def fetch_sentry(target: str) -> tuple[dict[str, Any], SourceRecord]:
    data, url = _http_json(SENTRY_API, {"des": target})
    sig = data.get("signature", {})
    return data, SourceRecord("JPL Sentry API", url, sig.get("version"), sig.get("source"))


def _horizons_command(target: str) -> str:
    text = str(target).strip()
    major_body_commands = {str(spec["command"]) for spec in PLANETARY_PERTURBERS.values()}
    if text in major_body_commands or text.endswith(";"):
        return text
    return f"{text};"


def _horizons_date(text: str) -> str:
    value = str(text).strip()
    if value.lower() in {"now", "today"}:
        return dt.datetime.now(dt.timezone.utc).date().isoformat()
    return value


def fetch_horizons_vectors(
    target: str,
    center: str,
    date_min: str,
    date_max: str,
    step: str,
) -> HorizonsVectors:
    data, url = _http_json(
        HORIZONS_API,
        {
            "format": "json",
            "COMMAND": _horizons_command(target),
            "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "VECTORS",
            "CENTER": center,
            "START_TIME": _horizons_date(date_min),
            "STOP_TIME": _horizons_date(date_max),
            "STEP_SIZE": step,
            "OUT_UNITS": "AU-D",
            "VEC_TABLE": "3",
            "CSV_FORMAT": "YES",
            "REF_PLANE": "ECLIPTIC",
            "REF_SYSTEM": "ICRF",
            "VEC_CORR": "NONE",
        },
        timeout=60.0,
    )
    if "error" in data:
        raise SourceError(f"Horizons returned an error for center {center}: {data['error']}")
    result = data.get("result", "")
    if "$$SOE" not in result or "$$EOE" not in result:
        raise SourceError(f"Horizons result for center {center} did not contain vector table")

    lines = result.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip().splitlines()
    jd: list[float] = []
    cal: list[str] = []
    states: list[list[float]] = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            jd.append(float(parts[0]))
            cal.append(parts[1])
            states.append([float(parts[i]) for i in range(2, 8)])
        except ValueError:
            continue
    if not states:
        raise SourceError(f"Horizons vector table for center {center} parsed to zero rows")
    sig = data.get("signature", {})
    return HorizonsVectors(
        center=center,
        jd_tdb=jd,
        calendar_tdb=cal,
        state_au_d=states,
        source=SourceRecord(f"JPL Horizons VECTORS center={center}", url, sig.get("version"), sig.get("source")),
    )


def _jd_to_iso_date(jd: float) -> str:
    """Convert Julian Day to Gregorian date string good enough for Horizons windows."""
    # Fliegel-Van Flandern style conversion.
    z = int(jd + 0.5)
    f = (jd + 0.5) - z
    if z < 2299161:
        a = z
    else:
        alpha = int((z - 1867216.25) / 36524.25)
        a = z + 1 + alpha - int(alpha / 4)
    b = a + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)
    day = b - d - int(30.6001 * e) + f
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    return f"{year:04d}-{month:02d}-{int(day):02d}"


def _iso_date_to_jd(text: str) -> float:
    """Convert a Gregorian date string to Julian Day at 00:00 UTC/TDB-scale proxy."""
    value = _horizons_date(text).strip()
    try:
        date = dt.date.fromisoformat(value[:10])
    except ValueError as exc:
        raise SourceError(f"validation-start-date must be YYYY-MM-DD, got {text!r}") from exc
    year = date.year
    month = date.month
    day = date.day
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + (a // 4)
    return float(int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + b - 1524.5)


def _merge_horizons_vectors(base: HorizonsVectors, additions: list[HorizonsVectors]) -> HorizonsVectors:
    by_jd: dict[float, tuple[str, list[float]]] = {
        round(jd, 9): (cal, state)
        for jd, cal, state in zip(base.jd_tdb, base.calendar_tdb, base.state_au_d)
    }
    for add in additions:
        for jd, cal, state in zip(add.jd_tdb, add.calendar_tdb, add.state_au_d):
            by_jd[round(jd, 9)] = (cal, state)
    ordered = sorted(by_jd.items(), key=lambda item: item[0])
    return HorizonsVectors(
        center=base.center,
        jd_tdb=[item[0] for item in ordered],
        calendar_tdb=[item[1][0] for item in ordered],
        state_au_d=[item[1][1] for item in ordered],
        source=base.source,
    )


def _refinement_center_jds(
    coarse_geo: HorizonsVectors,
    window_days: float,
    max_windows: int = 4,
    anchor_jds: Iterable[float] | None = None,
) -> list[float]:
    import numpy as np

    states = np.asarray(coarse_geo.state_au_d, dtype=float)
    dist = np.linalg.norm(states[:, :3], axis=1)
    candidates: set[int] = set()
    for i in range(1, len(dist) - 1):
        if dist[i] <= dist[i - 1] and dist[i] <= dist[i + 1]:
            candidates.add(i)
    if not candidates:
        candidates.add(int(np.argmin(dist)))
    ranked = sorted(candidates, key=lambda i: dist[i])[:max_windows]
    center_jds = [float(coarse_geo.jd_tdb[i]) for i in ranked]
    if anchor_jds is not None:
        jd_min = min(coarse_geo.jd_tdb)
        jd_max = max(coarse_geo.jd_tdb)
        for anchor_jd in anchor_jds:
            if jd_min <= float(anchor_jd) <= jd_max:
                center_jds.append(float(anchor_jd))

    deduped: list[float] = []
    min_separation = max(float(window_days) * 0.5, 0.25)
    for center_jd in sorted(center_jds):
        if not deduped or all(abs(center_jd - old) > min_separation for old in deduped):
            deduped.append(center_jd)
    return deduped


def _refine_horizons_near_minima(
    target: str,
    coarse_geo: HorizonsVectors,
    coarse_helio: HorizonsVectors,
    refine_step: str,
    window_days: float,
    max_windows: int = 4,
    anchor_jds: Iterable[float] | None = None,
) -> tuple[HorizonsVectors, HorizonsVectors]:
    deduped = _refinement_center_jds(coarse_geo, window_days, max_windows=max_windows, anchor_jds=anchor_jds)

    geo_add: list[HorizonsVectors] = []
    helio_add: list[HorizonsVectors] = []
    for center_jd in deduped:
        start = _jd_to_iso_date(center_jd - window_days)
        stop = _jd_to_iso_date(center_jd + window_days)
        geo_add.append(fetch_horizons_vectors(target, "500@399", start, stop, refine_step))
        helio_add.append(fetch_horizons_vectors(target, "500@10", start, stop, refine_step))

    return _merge_horizons_vectors(coarse_geo, geo_add), _merge_horizons_vectors(coarse_helio, helio_add)


def parse_sbdb(sbdb: dict[str, Any]) -> tuple[OrbitElements, PhysicalParameters, dict[str, Any], dict[str, Any] | None]:
    elem = _element_map(sbdb)
    orbit = sbdb["orbit"]
    physical = _phys_map(sbdb)
    model = _model_par_map(sbdb)

    def evalue(name: str, required: bool = True) -> float | None:
        value = _to_float(elem.get(name, {}).get("value"))
        if value is None and required:
            raise SourceError(f"SBDB orbit element {name!r} is missing")
        return value

    a = evalue("a")
    e = evalue("e")
    q = evalue("q")
    inc = evalue("i")
    period = evalue("per")
    if None in (a, e, q, inc, period):
        raise SourceError("SBDB is missing one or more required orbital elements")

    ad = evalue("ad", required=False)
    if ad is None:
        ad = float(a) * (1.0 + float(e))

    elements = OrbitElements(
        eccentricity=float(e),
        semi_major_axis_au=float(a),
        perihelion_au=float(q),
        inclination_deg=float(inc),
        node_deg=evalue("om", required=False),
        peri_arg_deg=evalue("w", required=False),
        mean_anomaly_deg=evalue("ma", required=False),
        period_days=float(period),
        aphelion_au=float(ad),
        moid_au=_to_float(orbit.get("moid")),
        epoch_jd=_to_float(orbit.get("epoch")),
        orbit_id=orbit.get("orbit_id"),
        condition_code=orbit.get("condition_code"),
    )

    params = PhysicalParameters(
        absolute_magnitude_h=_to_float(physical.get("H", {}).get("value")),
        diameter_km=_to_float(physical.get("diameter", {}).get("value")),
        rotation_period_h=_to_float(physical.get("rot_per", {}).get("value")),
        albedo=_to_float(physical.get("albedo", {}).get("value")),
        non_grav_a1_au_d2=_to_float(model.get("A1", {}).get("value")),
        non_grav_a2_au_d2=_to_float(model.get("A2", {}).get("value")),
        non_grav_a3_au_d2=_to_float(model.get("A3", {}).get("value")),
        non_grav_alpha=_to_float(model.get("ALN", {}).get("value")),
        non_grav_k=_to_float(model.get("NK", {}).get("value")),
        non_grav_m=_to_float(model.get("NM", {}).get("value")),
        non_grav_n=_to_float(model.get("NN", {}).get("value")),
        non_grav_r0_au=_to_float(model.get("R0", {}).get("value")),
    )
    return elements, params, sbdb["object"], orbit.get("covariance")


def parse_cad(cad: dict[str, Any]) -> list[CloseApproach]:
    fields = cad.get("fields", [])
    rows = cad.get("data", [])
    approaches: list[CloseApproach] = []
    for row in rows:
        record = dict(zip(fields, row))
        approaches.append(
            CloseApproach(
                calendar_date_tdb=str(record.get("cd")),
                jd_tdb=float(record.get("jd")),
                distance_au=float(record.get("dist")),
                distance_min_au=_to_float(record.get("dist_min")),
                distance_max_au=_to_float(record.get("dist_max")),
                v_rel_km_s=_to_float(record.get("v_rel")),
                v_inf_km_s=_to_float(record.get("v_inf")),
                t_sigma=record.get("t_sigma_f"),
                orbit_id=record.get("orbit_id"),
            )
        )
    return approaches


def parse_sentry(sentry: dict[str, Any]) -> SentryStatus:
    if "removed" in sentry:
        return SentryStatus(
            active=False,
            removed_date=str(sentry["removed"]),
            raw_status="removed",
        )
    if "summary" in sentry or "data" in sentry:
        return SentryStatus(active=True, summary=sentry.get("summary"), raw_status="active")
    if "error" in sentry:
        return SentryStatus(active=False, raw_status=str(sentry.get("error")))
    return SentryStatus(active=False, raw_status="not-listed")


def load_neo(target: str, date_min: str, date_max: str, dist_max: str) -> NEOObject:
    sbdb, sbdb_source = fetch_sbdb(target)
    cad, cad_source = fetch_cad(target, date_min, date_max, dist_max, allow_failure=True)
    sentry, sentry_source = fetch_sentry(target)
    elements, physical, obj, covariance = parse_sbdb(sbdb)
    orbit_class = obj.get("orbit_class") or {}

    return NEOObject(
        designation=str(obj.get("des") or target),
        fullname=str(obj.get("fullname") or obj.get("shortname") or target),
        spkid=obj.get("spkid"),
        orbit_class_code=orbit_class.get("code"),
        orbit_class_name=orbit_class.get("name"),
        neo=bool(obj.get("neo")),
        pha=bool(obj.get("pha")),
        elements=elements,
        physical=physical,
        close_approaches=parse_cad(cad),
        sentry=parse_sentry(sentry),
        sources=[sbdb_source, cad_source, sentry_source],
        covariance=covariance,
    )


def classify_neo_group(a_au: float, q_au: float, Q_au: float) -> str:
    """Classify using CNEOS NEO group definitions."""
    if a_au < 1.0 and Q_au < 0.983:
        return "IEO"
    if a_au < 1.0 and Q_au > 0.983:
        return "ATE"
    if a_au >= 1.0 and q_au <= 1.017:
        return "APO"
    if 1.017 < q_au <= 1.3:
        return "AMO"
    if q_au > 1.3:
        return "NON_NEO"
    return "NEO_UNCLASSIFIED_BOUNDARY"


def gamma_from_pdf(group_code: str, inclination_deg: float) -> tuple[float, str]:
    """Return the PDF gamma ratio selected by NEO group and inclination."""
    g = PDF_SURFACE_GRAVITY
    sun = g["sun"]
    e_over_s = g["earth"] / sun
    inner_over_s = (g["mercury"] + g["venus"] + g["earth"] + g["moon"]) / sun
    moon_mars_over_s = (g["moon"] + g["mars"]) / sun
    apollo_mid = g["mercury"] / g["earth"] + g["venus"] / g["earth"] + g["moon"] / g["earth"] + g["mercury"] / g["venus"]

    code = group_code.upper()
    inc = inclination_deg
    if code == "AMO":
        return moon_mars_over_s, "AMOR: (Moon + Mars) / Sun"
    if code == "IEO":
        return e_over_s, "ATIRA/IEO: Earth / Sun"
    if code == "ATE":
        if inc > 10.0:
            return e_over_s, "ATEN, i > 10 deg: Earth / Sun"
        return inner_over_s, "ATEN, i <= 10 deg: (Mercury + Venus + Earth + Moon) / Sun"
    if code == "APO":
        if inc > 10.0:
            return e_over_s, "APOLLO, i > 10 deg: Earth / Sun"
        if inc > 8.0:
            return inner_over_s, "APOLLO, 8 < i <= 10 deg: inner bodies / Sun"
        if inc > 3.0:
            return apollo_mid, "APOLLO, 3 < i <= 8 deg: PDF mid-inclination rule"
        return inner_over_s, "APOLLO, i <= 3 deg: inner bodies / Sun"
    return inner_over_s, "Fallback PDF gamma: inner bodies / Sun"


def _poly_u(U: float) -> float:
    return ((((1.0 * U + 4.0) * U + 12.0) * U + 24.0) * U + 24.0)


def _poly_u_cubic(U: float) -> float:
    return (((1.0 * U + 3.0) * U + 6.0) * U + 6.0)


def _orbital_tilt_parameter_rad(inclination_deg: float) -> float:
    return max(abs(math.radians(float(inclination_deg))), 1.0e-12)


def _orbital_tilt_from_state_rad(r_au: Any, v_au_d: Any) -> float:
    import numpy as np

    h = np.cross(np.asarray(r_au, dtype=float), np.asarray(v_au_d, dtype=float))
    h_norm = float(np.linalg.norm(h))
    if not math.isfinite(h_norm) or h_norm <= 0.0:
        return 1.0e-12
    cos_i = max(-1.0, min(1.0, float(h[2]) / h_norm))
    return max(abs(math.acos(cos_i)), 1.0e-12)


def _inner_frac(orbital_tilt: float) -> float:
    if orbital_tilt == 0.0:
        raise ValueError("orbital_tilt must be non-zero")
    sq = math.sqrt(orbital_tilt * orbital_tilt + 2.0)
    denom = (orbital_tilt * orbital_tilt) * (5670.0 - 5076.0 * sq)
    if denom == 0.0:
        raise ValueError("inner denominator is zero")
    numer = sq * ((orbital_tilt * orbital_tilt + 2.0) ** 6) * ((sq - 1.5) ** 5)
    return numer / denom


def _range_stats(values: Iterable[float]) -> RangeStats:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("range has no values")
    sorted_vals = sorted(vals)
    mid = len(sorted_vals) // 2
    if len(sorted_vals) % 2:
        median = sorted_vals[mid]
    else:
        median = 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
    return RangeStats(vals, sorted_vals[0], median, sorted_vals[-1])


def _require_nonzero(value: float, name: str) -> None:
    if not math.isfinite(value) or abs(value) < 1e-300:
        raise ValueError(f"{name} must be finite and non-zero, got {value!r}")


def calc_jsuncrit(n: float, delta_t: float, ecc: float, f_dist: float, gamma: float, U: float) -> float:
    return n * delta_t * ecc * f_dist * gamma / math.sqrt(_poly_u(U))


def calc_time_norm(n: float, gamma: float, ecc: float, f_dist: float, orbital_tilt: float, U: float) -> float:
    denom = 32.0 * (gamma * ecc * f_dist) ** 2 * _inner_frac(orbital_tilt)
    _require_nonzero(denom, "time_norm denominator")
    return math.sqrt(abs((7.0 ** 4) * _poly_u(U) / denom)) / n


def calc_time_cause(gamma: float, ecc: float, f_dist: float, orbital_tilt: float, U: float, jsun: float) -> float:
    denom = gamma * ecc * f_dist
    _require_nonzero(denom, "time_cause gamma*ecc*f")
    inner = (orbital_tilt**2 + 1.0) / math.sqrt(1.5 + math.sqrt(orbital_tilt**2 + 2.0))
    return math.sqrt(math.sqrt(inner)) * (jsun / denom) * math.sqrt(_poly_u(U))


def calc_acceleration_cause_inverse(gamma: float, ecc: float, f_dist: float, U: float, jsun: float, orbital_tilt: float) -> float:
    denom = 2.0 * _poly_u_cubic(U)
    _require_nonzero(denom, "acceleration_cause_inverse polynomial denominator")
    inner = (orbital_tilt**2 + 1.0) / math.sqrt(1.5 + math.sqrt(orbital_tilt**2 + 2.0))
    return (gamma * ecc * f_dist * math.sqrt(_poly_u(U)) / denom) * jsun * math.sqrt(inner)


def calc_trajectory_slip(n: float, gamma: float, ecc: float, f_dist: float, orbital_tilt: float, U: float) -> float:
    denom = 32.0 * (gamma * ecc * f_dist) ** 2 * _inner_frac(orbital_tilt)
    _require_nonzero(denom, "trajectory_slip denominator")
    return math.sqrt(abs((7.0 ** 4) * _poly_u(U) / denom)) / (2.0 * _poly_u_cubic(U) * n)


def calc_trajectory_precession(n: float, delta_t: float, ecc: float, gamma: float, jsun: float, U: float) -> float:
    denom = jsun * math.sqrt(_poly_u(U))
    _require_nonzero(denom, "trajectory_precession denominator")
    return n * delta_t * ecc * gamma / denom


def calc_neo_phasing(U: float, orbital_tilt: float, delta_t: float, ecc: float, gamma: float) -> float:
    denom = 2.0 * delta_t * ecc * gamma * _poly_u_cubic(U)
    _require_nonzero(denom, "neo_phasing denominator")
    inner = math.sqrt(math.sqrt((orbital_tilt**2 + 1.0) / math.sqrt(1.5 + math.sqrt(orbital_tilt**2 + 2.0))))
    return (_poly_u(U) ** 1.5) * inner / denom


def calc_gravity_neo_phasing(G_val: float, delta_t: float, ecc: float, gamma: float, U: float, orbital_tilt: float) -> float:
    inner = math.sqrt(math.sqrt((orbital_tilt**2 + 1.0) / math.sqrt(1.5 + math.sqrt(orbital_tilt**2 + 2.0))))
    _require_nonzero(inner, "gravity_neo_phasing inner")
    return 2.0 * G_val * delta_t * ecc * gamma * _poly_u_cubic(U) / ((_poly_u(U) ** 1.5) * inner)


def calc_bound_factor(n: float, delta_t: float, ecc: float, gamma: float, U: float) -> float:
    denom = _poly_u(U)
    _require_nonzero(denom, "bound_factor denominator")
    return n * delta_t * ecc * gamma * 14.0 / denom


def calc_time_slip(n: float, gamma: float, ecc: float, f_dist: float, orbital_tilt: float, U: float, jsun: float) -> float:
    denom = 32.0 * (gamma * ecc * f_dist) ** 2 * _inner_frac(orbital_tilt)
    _require_nonzero(denom, "time_slip outer denominator")
    inner_fraction = math.sqrt(abs((7.0 ** 4) * _poly_u(U) / denom)) / n
    _require_nonzero(inner_fraction, "time_slip inner fraction")
    inner_sqrt = math.sqrt(math.sqrt(math.sqrt(orbital_tilt**2 + 1.0) / math.sqrt(1.5 + math.sqrt(orbital_tilt**2 + 2.0))))
    return abs(inner_sqrt * (jsun / (gamma * ecc * f_dist)) * math.sqrt(_poly_u(U)) / inner_fraction)


def calc_lapse_factor(n: float, delta_t: float, gamma: float, ecc: float, f_dist: float, orbital_tilt: float, U: float, jsun: float) -> float:
    outer = 32.0 * (gamma * ecc * f_dist) ** 2
    _require_nonzero(outer, "lapse_factor outer denominator")
    inner_sqrt = math.sqrt(math.sqrt((orbital_tilt**2 + 1.0) / math.sqrt(1.5 + math.sqrt(orbital_tilt**2 + 2.0))))
    denom_jsun = inner_sqrt * (jsun / (gamma * ecc * f_dist)) * math.sqrt(_poly_u(U))
    _require_nonzero(denom_jsun, "lapse_factor jsun denominator")
    ratio = math.sqrt(abs(((7.0 ** 4) * _poly_u(U) / outer) * _inner_frac(orbital_tilt)))
    return (delta_t * ratio / n) / denom_jsun


def _sequence_terms(tslp: float, tprec: float, neoph: float, lfac: float, gneoph: float, bfac: float, acinv: float) -> tuple[float, float, float, float, float, float, float]:
    _require_nonzero(neoph * tprec, "sequence_1 denominator")
    s1 = (tslp * lfac) / (neoph * tprec)
    _require_nonzero(tslp, "sequence_2 denominator")
    s2 = tprec / tslp
    _require_nonzero(bfac, "sequence_3 denominator")
    s3 = gneoph / bfac
    _require_nonzero(lfac, "sequence_4 denominator")
    s4 = neoph / lfac
    s5 = acinv * neoph * gneoph
    trajectory_loss = (lfac / bfac) * (gneoph / bfac)
    _require_nonzero(s1 * s4, "seqcr denominator")
    seqcr = (s3 * s2 * s5) / (s1 * s4)
    return s1, s2, s3, s4, s5, trajectory_loss, seqcr


def _unit_interval_from_positive(raw: float) -> float:
    if not math.isfinite(raw) or raw <= 0.0:
        return 0.0
    return raw / (1.0 + raw)


def _likelihood_band(value: float) -> str:
    bounded = max(0.0, min(1.0, value))
    for lo, hi, label in LIKELIHOOD_BANDS:
        if lo <= bounded < hi or (bounded == 1.0 and hi == 1.0):
            return label
    return "Unknown"


def _scaled(direction: str, value: float, scale: float) -> float:
    if direction == "up":
        return value * scale
    if direction == "down":
        return value / scale
    if direction == "up_x2":
        return value * scale * 2.0
    if direction == "down_x2":
        return value / scale / 2.0
    return value


def _nearest_approach(approaches: list[CloseApproach]) -> CloseApproach | None:
    if not approaches:
        return None
    return min(approaches, key=lambda item: item.distance_au)


def evaluate_hypothesis(neo: NEOObject) -> HypothesisTerms:
    elems = neo.elements
    group = classify_neo_group(elems.semi_major_axis_au, elems.perihelion_au, elems.aphelion_au)
    gamma, gamma_rule = gamma_from_pdf(group, elems.inclination_deg)
    closest = _nearest_approach(neo.close_approaches)

    if closest and closest.v_rel_km_s:
        U = closest.v_rel_km_s * 1000.0
        selected_date = closest.calendar_date_tdb
        selected_dist = closest.distance_au
    else:
        # Use mean orbital speed from period and semi-major axis as a sourced
        # fallback derived from SBDB elements, not a stored object constant.
        U = 2.0 * math.pi * elems.semi_major_axis_au * AU_M / (elems.period_days * SECONDS_PER_DAY)
        selected_date = None
        selected_dist = None

    delta_t = elems.period_days * SECONDS_PER_DAY
    orbital_tilt = _orbital_tilt_parameter_rad(elems.inclination_deg)
    ecc = elems.eccentricity
    f_dist = (elems.aphelion_au - elems.perihelion_au) * AU_M
    jsun = elems.perihelion_au * AU_M

    inputs = HypothesisInputs(
        neo_group_from_orbit=group,
        neo_group_from_sbdb=neo.orbit_class_code,
        gamma_ratio=gamma,
        gamma_rule=gamma_rule,
        delta_t_s=delta_t,
        orbital_speed_m_s=U,
        orbital_tilt_rad=orbital_tilt,
        orbital_tilt_deg=abs(float(elems.inclination_deg)),
        eccentricity=ecc,
        focal_distance_m=f_dist,
        perihelion_m=jsun,
        selected_approach_date=selected_date,
        selected_approach_distance_au=selected_dist,
    )

    high_jsun = _range_stats(calc_jsuncrit(n, delta_t, ecc, f_dist, gamma, U) for n in N_RANGE_HIGH)
    low_tnorm = _range_stats(calc_time_norm(n, gamma, ecc, f_dist, orbital_tilt, U) for n in N_RANGE_LOW)
    low_tslip = _range_stats(calc_trajectory_slip(n, gamma, ecc, f_dist, orbital_tilt, U) for n in N_RANGE_LOW)
    high_tprec = _range_stats(calc_trajectory_precession(n, delta_t, ecc, gamma, jsun, U) for n in N_RANGE_HIGH)
    high_bfac = _range_stats(calc_bound_factor(n, delta_t, ecc, gamma, U) for n in N_RANGE_HIGH)
    low_time_slip = _range_stats(calc_time_slip(n, gamma, ecc, f_dist, orbital_tilt, U, jsun) for n in N_RANGE_LOW)
    low_lfac = _range_stats(calc_lapse_factor(n, delta_t, gamma, ecc, f_dist, orbital_tilt, U, jsun) for n in N_RANGE_LOW)

    jcrit = high_jsun.median
    tnorm = low_tnorm.median
    tcause = calc_time_cause(gamma, ecc, f_dist, orbital_tilt, U, jsun)
    acinv = calc_acceleration_cause_inverse(gamma, ecc, f_dist, U, jsun, orbital_tilt)
    tslp = low_tslip.median
    tprec = high_tprec.median
    neoph = calc_neo_phasing(U, orbital_tilt, delta_t, ecc, gamma)
    gneoph = calc_gravity_neo_phasing(G_SI, delta_t, ecc, gamma, U, orbital_tilt)
    bfac = high_bfac.median
    prat = jsun / f_dist
    timeslip = low_time_slip.median
    lfac = low_lfac.median

    s1, s2, s3, s4, s5, trajectory_loss, seqcr = _sequence_terms(
        tslp, tprec, neoph, lfac, gneoph, bfac, acinv
    )

    _require_nonzero(seqcr, "new eccentricity seqcr")
    _require_nonzero(prat, "new eccentricity precession ratio")
    new_ecc = ((1.0 - trajectory_loss / seqcr) / prat) / 2.0
    new_peri = jcrit * math.sqrt(abs(lfac))
    denom = 1.0 - new_ecc
    new_aph = math.copysign(math.inf, new_peri) if abs(denom) < 1e-300 else new_peri * (1.0 + new_ecc) / denom
    new_sma = 0.5 * (new_peri + new_aph) if math.isfinite(new_aph) else math.inf

    # The extracted PDF text shows "Seq 12 -> Likelihood" and the likelihood
    # range table, but the displayed equation is not text-extractable. This
    # proxy preserves the previous algebra while labelling it as diagnostic.
    _require_nonzero(s4 * prat, "likelihood proxy denominator")
    likelihood_raw = (lfac / s4) / prat
    likelihood_unit = _unit_interval_from_positive(likelihood_raw)

    gi_n = gamma * (jsun * U) / (1.0 + orbital_tilt * orbital_tilt)
    specific_energy = 0.5 * U * U - GM_SUN_M3_S2 / jsun
    oi_n = (specific_energy**4) * (jsun * U) ** 2 * (gamma**2) - 1.0
    cascade = _oi_cascade(specific_energy, jsun * U, gamma, terms=9)

    scale = PDF_SCALING["scale"]
    scaled = {
        "time_norm": _scaled(PDF_SCALING["time_norm"], tnorm, scale),
        "time_cause": _scaled(PDF_SCALING["time_cause"], tcause, scale),
        "acceleration_cause_inverse": _scaled(PDF_SCALING["acceleration_cause_inverse"], acinv, scale),
        "trajectory_slip": _scaled(PDF_SCALING["trajectory_slip"], tslp, scale),
        "jsuncritical": _scaled(PDF_SCALING["jsuncritical"], jcrit, scale),
        "neo_phasing": _scaled(PDF_SCALING["neo_phasing"], neoph, scale),
    }

    caveats = [
        "Hypothesis terms are proprietary diagnostics from the supplied PDF, not peer-reviewed celestial mechanics.",
        "PDF gamma is the dimensionless ratio selected from the supplied NEO hypothesis gamma table; GI_N/OI_N use that same gamma and do not substitute GM_sun/c^2.",
        "GI_N and OI_N are not injected into the standard NASA/JPL facts; they enter only the optional dynamics-first cascade experiment when requested.",
        "Seq 12 likelihood equation is ambiguous in the PDF text extraction; the reported likelihood is a labelled proxy, not an impact probability.",
        "N ranges are preserved as PDF ranges (2-8 and 11-14); medians are used only to form a single summary line.",
    ]
    if group != (neo.orbit_class_code or group):
        caveats.append(f"Computed group {group} differs from SBDB orbit class {neo.orbit_class_code}.")
    if not (0.0 <= new_ecc < 1.0):
        caveats.append("Raw post-sequence eccentricity is outside [0,1); do not interpret as a physical orbit without calibration.")

    return HypothesisTerms(
        inputs=inputs,
        jsuncritical=jcrit,
        time_norm=tnorm,
        time_cause=tcause,
        acceleration_cause_inverse=acinv,
        trajectory_slip=tslp,
        trajectory_precession=tprec,
        neo_phasing=neoph,
        gravity_neo_phasing=gneoph,
        bound_factor=bfac,
        precession_ratio=prat,
        time_slip=timeslip,
        lapse_factor=lfac,
        sequence_1=s1,
        sequence_2=s2,
        sequence_3=s3,
        sequence_4=s4,
        sequence_5=s5,
        trajectory_loss=trajectory_loss,
        seqcr=seqcr,
        new_eccentricity_raw=new_ecc,
        new_perihelion_m=new_peri,
        new_aphelion_m=new_aph,
        new_semi_major_axis_m=new_sma,
        likelihood_proxy_raw=likelihood_raw,
        likelihood_unit_interval=likelihood_unit,
        likelihood_band=_likelihood_band(likelihood_unit),
        gi_n_raw=gi_n,
        oi_n_raw=oi_n,
        oi_cascade=cascade,
        oi_cascade_sum=sum(cascade),
        scaled_terms=scaled,
        range_terms={
            "jsuncritical_n_11_14": high_jsun,
            "time_norm_n_2_8": low_tnorm,
            "trajectory_slip_n_2_8": low_tslip,
            "trajectory_precession_n_11_14": high_tprec,
            "bound_factor_n_11_14": high_bfac,
            "time_slip_n_2_8": low_time_slip,
            "lapse_factor_n_2_8": low_lfac,
        },
        caveats=caveats,
    )


def _oi_cascade(U_energy: float, j_sun: float, gamma_pdf: float, terms: int = 9) -> list[float]:
    """PDF OI_N derivative cascade using exact polynomial derivatives."""
    # Raw OI_N + 1 = C * U^4, where C is constant for a single evaluated state.
    C = (j_sun * j_sun) * (gamma_pdf * gamma_pdf)

    def deriv(poly: dict[int, float]) -> dict[int, float]:
        return {p - 1: c * p for p, c in poly.items() if p > 0}

    def sub(a: dict[int, float], b: dict[int, float]) -> dict[int, float]:
        out = dict(a)
        for p, c in b.items():
            out[p] = out.get(p, 0.0) - c
        return {p: c for p, c in out.items() if c != 0.0}

    def mul(a: dict[int, float], b: dict[int, float]) -> dict[int, float]:
        out: dict[int, float] = {}
        for pa, ca in a.items():
            for pb, cb in b.items():
                out[pa + pb] = out.get(pa + pb, 0.0) + ca * cb
        return out

    def eval_poly(poly: dict[int, float]) -> float:
        return sum(c * (U_energy ** p) for p, c in poly.items())

    p0 = {4: C}
    polys = [deriv(p0)]
    for k in range(1, terms):
        prev = polys[k - 1]
        prev_prev = p0 if k == 1 else polys[k - 2]
        inner = sub(mul(deriv(prev), deriv(prev_prev)), deriv(prev_prev))
        polys.append(deriv(inner))
    return [eval_poly(poly) for poly in polys[:terms]]


def _safe_log10_abs(values: Any, floor: float = 1e-300) -> Any:
    import numpy as np

    return np.log10(np.maximum(np.abs(values), floor))


def _finite_array(values: Iterable[float], fallback: float = 0.0) -> Any:
    import numpy as np

    return np.nan_to_num(np.asarray(list(values), dtype=float), nan=fallback, posinf=fallback, neginf=fallback)


def _parse_step_days(step: str) -> float:
    import re

    text = str(step).strip().lower().replace("_", " ")
    match = re.match(r"^\s*([0-9]*\.?[0-9]+)\s*([a-z]+)?", text)
    if not match:
        return 1.0
    value = float(match.group(1))
    unit = (match.group(2) or "d").lower()
    if unit.startswith("min") or unit in {"m"}:
        return value / 1440.0
    if unit.startswith("h"):
        return value / 24.0
    if unit.startswith("w"):
        return value * 7.0
    if unit.startswith("mo"):
        return value * 30.436875
    if unit.startswith("y"):
        return value * 365.25636
    return value


def _local_poly_predict_log_distance(
    jd: Any,
    log_distance: Any,
    target_jd: float,
    min_points: int = 7,
    max_points: int = 15,
    max_degree: int = 4,
) -> tuple[float, int, float]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    y_arr = np.asarray(log_distance, dtype=float)
    if len(jd_arr) < 3:
        idx = int(np.argmin(np.abs(jd_arr - target_jd)))
        return float(y_arr[idx]), 0, 0.0

    order = np.argsort(np.abs(jd_arr - target_jd))
    k = min(max_points, max(min_points, min(len(order), max_degree + 2)))
    chosen = np.sort(order[:k])
    t = jd_arr[chosen] - float(target_jd)
    y = y_arr[chosen]
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]
    if len(t) < 3:
        idx = int(np.argmin(np.abs(jd_arr - target_jd)))
        return float(y_arr[idx]), 0, 0.0

    scale = max(float(np.max(np.abs(t))), 1e-9)
    x = t / scale
    degree = min(max_degree, len(x) - 1)
    weights = 1.0 / (1.0 + np.abs(x))
    try:
        coeff = np.polyfit(x, y, deg=degree, w=weights)
        prediction = float(np.polyval(coeff, 0.0))
    except Exception:
        idx = int(np.argmin(np.abs(jd_arr - target_jd)))
        prediction = float(y_arr[idx])
        degree = 0
    span_hours = float((np.max(t) - np.min(t)) * 24.0) if len(t) else 0.0
    return prediction, int(degree), span_hours


def _local_poly_predict_value(
    jd: Any,
    values: Any,
    target_jd: float,
    min_points: int = 7,
    max_points: int = 15,
    max_degree: int = 5,
) -> float:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    y_arr = np.asarray(values, dtype=float)
    if len(jd_arr) < 3:
        idx = int(np.argmin(np.abs(jd_arr - target_jd)))
        return float(y_arr[idx])
    order = np.argsort(np.abs(jd_arr - float(target_jd)))
    k = min(max_points, max(min_points, min(len(order), max_degree + 2)))
    chosen = np.sort(order[:k])
    t = jd_arr[chosen] - float(target_jd)
    y = y_arr[chosen]
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]
    if len(t) < 3:
        idx = int(np.argmin(np.abs(jd_arr - target_jd)))
        return float(y_arr[idx])
    scale = max(float(np.max(np.abs(t))), 1e-9)
    x = t / scale
    degree = min(max_degree, len(x) - 1)
    weights = 1.0 / (1.0 + np.abs(x))
    try:
        coeff = np.polyfit(x, y, deg=degree, w=weights)
        return float(np.polyval(coeff, 0.0))
    except Exception:
        idx = int(np.argmin(np.abs(jd_arr - target_jd)))
        return float(y_arr[idx])


def _tensorflow_kernel_ridge_distance_km(
    x_hours: Any,
    y_km: Any,
    target_hour: float,
    degree: int,
    use_rbf_fourier: bool,
    ridge: float,
) -> float:
    import numpy as np
    import tensorflow as tf  # type: ignore

    x = np.asarray(x_hours, dtype=float).reshape(-1)
    y = np.asarray(y_km, dtype=float).reshape(-1)
    if len(x) < 3 or len(y) != len(x):
        raise ValueError("TensorFlow kernel ridge encounter model needs at least three aligned samples")
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 3:
        raise ValueError("insufficient finite samples for TensorFlow encounter model")
    scale = max(float(np.max(np.abs(x))), 1.0e-9)
    z = x / scale
    z0 = np.asarray([float(target_hour) / scale], dtype=float)
    degree = int(np.clip(degree, 1, max(1, len(x) - 1)))

    columns = [np.ones_like(z)]
    target_columns = [np.ones_like(z0)]
    for power in range(1, degree + 1):
        columns.append(z ** power)
        target_columns.append(z0 ** power)
    if use_rbf_fourier:
        center_count = max(3, min(len(x), 11))
        centers = np.linspace(-1.0, 1.0, center_count)
        width = max(2.0 / max(center_count - 1, 1), 0.22)
        for center in centers:
            columns.append(np.exp(-0.5 * ((z - center) / width) ** 2))
            target_columns.append(np.exp(-0.5 * ((z0 - center) / width) ** 2))
        for harmonic in range(1, min(4, degree + 1)):
            columns.append(np.sin(np.pi * harmonic * z))
            target_columns.append(np.sin(np.pi * harmonic * z0))
            columns.append(np.cos(np.pi * harmonic * z))
            target_columns.append(np.cos(np.pi * harmonic * z0))

    basis = tf.constant(np.column_stack(columns), dtype=tf.float64)
    target_basis = tf.constant(np.column_stack(target_columns), dtype=tf.float64)
    y_mean = float(np.mean(y))
    y_scale = float(np.std(y))
    if not math.isfinite(y_scale) or y_scale < 1.0e-12:
        y_scale = 1.0
    y_norm = tf.constant(((y - y_mean) / y_scale).reshape(-1, 1), dtype=tf.float64)
    reg = np.eye(int(basis.shape[1]), dtype=float) * max(float(ridge), 0.0)
    reg[0, 0] = 0.0
    system = tf.matmul(basis, basis, transpose_a=True) + tf.constant(reg, dtype=tf.float64)
    rhs = tf.matmul(basis, y_norm, transpose_a=True)
    coeff = tf.linalg.solve(system, rhs)
    pred_norm = tf.matmul(target_basis, coeff)
    return float(pred_norm.numpy().reshape(-1)[0] * y_scale + y_mean)


def _tensorflow_encounter_reconstruction(
    jd: Any,
    distance_au: Any,
    target_jd: float,
) -> dict[str, Any]:
    import numpy as np

    _tensorflow_available_version()
    jd_arr = np.asarray(jd, dtype=float)
    dist_km = np.asarray(distance_au, dtype=float) * AU_KM
    order_all = np.argsort(np.abs(jd_arr - float(target_jd)))
    local_for_cadence = np.sort(order_all[: min(len(order_all), 31)])
    local_step = np.diff(np.sort(jd_arr[local_for_cadence])) if len(local_for_cadence) >= 2 else np.asarray([], dtype=float)
    finite_step = local_step[np.isfinite(local_step) & (local_step > 0.0)]
    if len(finite_step) == 0:
        finite_step = np.diff(np.sort(jd_arr[np.isfinite(jd_arr)]))
    finite_step = finite_step[np.isfinite(finite_step) & (finite_step > 0.0)]
    cadence_hours = float(np.nanmedian(finite_step) * 24.0) if len(finite_step) else 1.0
    cadence_hours = max(cadence_hours, 1.0e-6)
    base_points = int(2 * math.ceil(4.0 / cadence_hours) + 1)
    candidate_points = sorted(
        {
            int(np.clip(base_points + offset, 5, min(21, len(jd_arr))))
            for offset in (-4, -2, 0, 2, 4)
        }
        | {int(np.clip(value, 5, min(21, len(jd_arr)))) for value in (7, 9, 11, 13)}
    )
    ridge_values = (1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2)
    best: dict[str, Any] | None = None
    for n_points in candidate_points:
        if n_points < 5 or n_points > len(order_all):
            continue
        chosen = np.sort(order_all[:n_points])
        x = (jd_arr[chosen] - float(target_jd)) * 24.0
        y = dist_km[chosen]
        max_degree = min(6, max(2, n_points - 2))
        for degree in sorted({min(4, max_degree), max_degree}):
            for use_rbf_fourier in (False, True):
                for ridge in ridge_values:
                    loo_sq: list[float] = []
                    for i in range(len(x)):
                        mask = np.ones(len(x), dtype=bool)
                        mask[i] = False
                        try:
                            pred_i = _tensorflow_kernel_ridge_distance_km(
                                x[mask],
                                y[mask],
                                float(x[i]),
                                degree,
                                use_rbf_fourier,
                                ridge,
                            )
                            loo_sq.append(float((pred_i - y[i]) ** 2))
                        except Exception:
                            loo_sq.append(float("inf"))
                    cv_rmse = float(np.sqrt(np.mean(loo_sq))) if loo_sq else float("inf")
                    if not math.isfinite(cv_rmse):
                        continue
                    try:
                        pred = _tensorflow_kernel_ridge_distance_km(
                            x,
                            y,
                            0.0,
                            degree,
                            use_rbf_fourier,
                            ridge,
                        )
                    except Exception:
                        continue
                    span_hours = float(np.max(x) - np.min(x)) if len(x) else 0.0
                    model_name = f"TF_KRR_poly{degree}{'_rbf_fourier' if use_rbf_fourier else ''}"
                    row = {
                        "distance_km": float(pred),
                        "model": model_name,
                        "cv_rmse_km": cv_rmse,
                        "points": float(n_points),
                        "span_hours": span_hours,
                        "ridge": float(ridge),
                        "cadence_hours": float(cadence_hours),
                    }
                    if best is None or (row["cv_rmse_km"], row["points"], row["ridge"]) < (
                        best["cv_rmse_km"],
                        best["points"],
                        best["ridge"],
                    ):
                        best = row
    if best is not None:
        return best
    idx = int(np.argmin(np.abs(jd_arr - float(target_jd))))
    return {
        "distance_km": float(dist_km[idx]),
        "model": "nearest_sample_fallback",
        "cv_rmse_km": float("nan"),
        "points": 1.0,
        "span_hours": 0.0,
        "ridge": float("nan"),
        "cadence_hours": float(cadence_hours),
    }


def _estimate_local_curve_minimum(
    jd: Any,
    log_distance: Any,
    center_jd: float,
    window_days: float | None = None,
    min_points: int = 7,
    max_points: int = 19,
    max_degree: int = 4,
) -> tuple[float, float, int, float]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    y_arr = np.asarray(log_distance, dtype=float)
    finite = np.isfinite(jd_arr) & np.isfinite(y_arr)
    jd_arr = jd_arr[finite]
    y_arr = y_arr[finite]
    if window_days is not None:
        keep = np.abs(jd_arr - float(center_jd)) <= float(window_days)
        jd_arr = jd_arr[keep]
        y_arr = y_arr[keep]
    if len(jd_arr) < 3:
        idx = int(np.argmin(y_arr))
        return float(jd_arr[idx]), float(y_arr[idx]), 0, 0.0

    min_idx = int(np.argmin(y_arr))
    local_center = float(jd_arr[min_idx])
    order = np.argsort(np.abs(jd_arr - local_center))
    k = min(max_points, max(min_points, min(len(order), max_degree + 3)))
    chosen = np.sort(order[:k])
    t = jd_arr[chosen] - local_center
    y = y_arr[chosen]
    if len(t) < 3:
        return float(local_center), float(y_arr[min_idx]), 0, 0.0

    scale = max(float(np.max(np.abs(t))), 1e-9)
    x = t / scale
    degree = min(max_degree, len(x) - 1)
    weights = 1.0 / (1.0 + np.abs(x))
    try:
        coeff = np.polyfit(x, y, deg=degree, w=weights)
        candidates = [float(np.min(x)), float(np.max(x)), 0.0]
        deriv = np.polyder(coeff)
        roots = np.roots(deriv)
        for root in roots:
            if abs(root.imag) < 1e-9:
                xr = float(root.real)
                if float(np.min(x)) <= xr <= float(np.max(x)):
                    candidates.append(xr)
        values = [float(np.polyval(coeff, xr)) for xr in candidates]
        best_idx = int(np.argmin(values))
        best_x = float(candidates[best_idx])
        best_y = float(values[best_idx])
        best_jd = float(local_center + best_x * scale)
        span_hours = float((np.max(t) - np.min(t)) * 24.0)
        return best_jd, best_y, int(degree), span_hours
    except Exception:
        return float(local_center), float(y_arr[min_idx]), 0, float((np.max(t) - np.min(t)) * 24.0)


def _solve_state_taylor_minimum(
    pos_au: Any,
    vel_au_d: Any,
    accel_au_d2: Any,
    jerk_au_d3: Any | None,
    max_abs_days: float,
) -> tuple[float, float]:
    import numpy as np

    r0 = np.asarray(pos_au, dtype=float)
    v0 = np.asarray(vel_au_d, dtype=float)
    a0 = np.asarray(accel_au_d2, dtype=float)
    if jerk_au_d3 is None:
        j0 = np.zeros_like(a0)
    else:
        j0 = np.asarray(jerk_au_d3, dtype=float)
    radius0 = float(np.linalg.norm(r0))
    if not np.all(np.isfinite(r0)) or not np.all(np.isfinite(v0)) or not np.all(np.isfinite(a0)) or not np.all(np.isfinite(j0)):
        return 0.0, radius0

    max_abs = max(float(max_abs_days), 1.0 / 24.0)

    def radius_at(dt_days: float) -> float:
        vec = r0 + v0 * dt_days + 0.5 * a0 * dt_days * dt_days + (j0 * dt_days * dt_days * dt_days) / 6.0
        return float(np.linalg.norm(vec))

    pos_coeff = np.stack([r0, v0, 0.5 * a0, j0 / 6.0], axis=1)
    vel_coeff = np.stack([v0, a0, 0.5 * j0], axis=1)
    deriv_coeff = np.zeros(6, dtype=float)
    for axis in range(pos_coeff.shape[0]):
        deriv_coeff[: pos_coeff.shape[1] + vel_coeff.shape[1] - 1] += np.convolve(pos_coeff[axis], vel_coeff[axis])
    candidates = [-max_abs, 0.0, max_abs]
    try:
        trimmed = np.trim_zeros(deriv_coeff[::-1], trim="f")
        if len(trimmed) > 1:
            roots = np.roots(trimmed)
        else:
            roots = []
        for root in roots:
            if abs(root.imag) < 1e-10:
                dt = float(root.real)
                if -max_abs <= dt <= max_abs:
                    candidates.append(dt)
    except Exception:
        pass

    best_dt = 0.0
    best_radius = radius0
    for dt in candidates:
        radius = radius_at(float(dt))
        if radius < best_radius:
            best_dt = float(dt)
            best_radius = float(radius)
    return best_dt, max(best_radius, 1e-12)


def _fit_local_state_osculating_center(
    jd: Any,
    pos_au: Any,
    center_jd: float,
    window_days: float,
    max_points: int = 21,
    max_degree: int = 5,
) -> dict[str, Any]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    pos_arr = np.asarray(pos_au, dtype=float)
    finite = np.isfinite(jd_arr) & np.all(np.isfinite(pos_arr), axis=1)
    jd_arr = jd_arr[finite]
    pos_arr = pos_arr[finite]
    if len(jd_arr) < 4:
        idx = int(np.argmin(np.abs(jd_arr - float(center_jd))))
        return {
            "center_jd": float(jd_arr[idx]),
            "pos": np.asarray(pos_arr[idx], dtype=float),
            "vel": np.zeros(3, dtype=float),
            "acc": np.zeros(3, dtype=float),
            "jerk": np.zeros(3, dtype=float),
            "degree": 0,
            "span_hours": 0.0,
        }

    mask = np.abs(jd_arr - float(center_jd)) <= float(window_days)
    subset_jd = jd_arr[mask]
    subset_pos = pos_arr[mask]
    if len(subset_jd) < 6:
        order = np.argsort(np.abs(jd_arr - float(center_jd)))
        chosen = np.sort(order[: min(max_points, len(order))])
        subset_jd = jd_arr[chosen]
        subset_pos = pos_arr[chosen]

    order = np.argsort(np.abs(subset_jd - float(center_jd)))
    chosen = np.sort(order[: min(max_points, len(order))])
    subset_jd = subset_jd[chosen]
    subset_pos = subset_pos[chosen]
    t = subset_jd - float(center_jd)
    if len(t) < 4:
        idx = int(np.argmin(np.abs(jd_arr - float(center_jd))))
        return {
            "center_jd": float(jd_arr[idx]),
            "pos": np.asarray(pos_arr[idx], dtype=float),
            "vel": np.zeros(3, dtype=float),
            "acc": np.zeros(3, dtype=float),
            "jerk": np.zeros(3, dtype=float),
            "degree": 0,
            "span_hours": 0.0,
        }

    degree = min(max_degree, len(t) - 1)
    scale = max(float(np.max(np.abs(t))), 1e-9)
    x = t / scale
    weights = 1.0 / (1.0 + np.abs(x))
    polys = []
    for axis in range(3):
        try:
            coeff = np.polyfit(x, subset_pos[:, axis], deg=degree, w=weights)
            polys.append(np.poly1d(coeff))
        except Exception:
            idx = int(np.argmin(np.abs(jd_arr - float(center_jd))))
            return {
                "center_jd": float(jd_arr[idx]),
                "pos": np.asarray(pos_arr[idx], dtype=float),
                "vel": np.zeros(3, dtype=float),
                "acc": np.zeros(3, dtype=float),
                "jerk": np.zeros(3, dtype=float),
                "degree": 0,
                "span_hours": float((np.max(t) - np.min(t)) * 24.0),
            }

    def eval_state(x0: float) -> tuple[Any, Any, Any, Any]:
        pos0 = np.asarray([float(poly(x0)) for poly in polys], dtype=float)
        vel0 = np.asarray([float(np.polyder(poly, 1)(x0)) / scale for poly in polys], dtype=float)
        acc0 = np.asarray([float(np.polyder(poly, 2)(x0)) / (scale * scale) for poly in polys], dtype=float)
        jerk0 = np.asarray([float(np.polyder(poly, 3)(x0)) / (scale * scale * scale) for poly in polys], dtype=float)
        return pos0, vel0, acc0, jerk0

    pos0, vel0, acc0, jerk0 = eval_state(0.0)
    dt_min, _ = _solve_state_taylor_minimum(pos0, vel0, acc0, jerk0, min(float(window_days), scale))
    x_min = float(np.clip(dt_min / scale, float(np.min(x)), float(np.max(x))))
    pos_min, vel_min, acc_min, jerk_min = eval_state(x_min)
    return {
        "center_jd": float(center_jd + dt_min),
        "pos": pos_min,
        "vel": vel_min,
        "acc": acc_min,
        "jerk": jerk_min,
        "degree": int(degree),
        "span_hours": float((np.max(t) - np.min(t)) * 24.0),
    }


def _encounter_center_objective(
    jd: Any,
    true_log_distance: Any,
    pred_log_distance: Any,
    encounter_center_jd: Any,
    encounter_speed_km_s: Any,
    window_days: float,
) -> dict[str, Any]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    true_arr = np.asarray(true_log_distance, dtype=float)
    pred_arr = np.asarray(pred_log_distance, dtype=float)
    center_arr = np.asarray(encounter_center_jd, dtype=float)
    speed_arr = np.asarray(encounter_speed_km_s, dtype=float)
    finite = (
        np.isfinite(jd_arr)
        & np.isfinite(true_arr)
        & np.isfinite(pred_arr)
        & np.isfinite(center_arr)
        & np.isfinite(speed_arr)
    )
    jd_arr = jd_arr[finite]
    true_arr = true_arr[finite]
    pred_arr = pred_arr[finite]
    center_arr = center_arr[finite]
    speed_arr = speed_arr[finite]
    if len(jd_arr) == 0:
        return {
            "encounter_count": 0.0,
            "timing_hours_mean": float("nan"),
            "timing_hours_median": float("nan"),
            "depth_error_km_mean": float("nan"),
            "depth_error_km_median": float("nan"),
            "combined_km_mean": float("nan"),
            "combined_km_median": float("nan"),
            "records": [],
        }

    records: list[dict[str, float]] = []
    for center_jd in np.unique(center_arr):
        mask = center_arr == center_jd
        mask &= np.abs(jd_arr - center_jd) <= float(window_days)
        if int(np.count_nonzero(mask)) < 5:
            continue
        true_min_jd, true_min_log, _, span_hours = _estimate_local_curve_minimum(
            jd_arr[mask],
            true_arr[mask],
            float(center_jd),
            window_days=float(window_days),
        )
        pred_min_jd, pred_min_log, _, _ = _estimate_local_curve_minimum(
            jd_arr[mask],
            pred_arr[mask],
            float(center_jd),
            window_days=float(window_days),
        )
        timing_hours = abs(pred_min_jd - true_min_jd) * 24.0
        depth_error_km = abs((10.0 ** pred_min_log - 10.0 ** true_min_log) * AU_KM)
        speed_km_s = float(np.nanmedian(speed_arr[mask]))
        timing_equiv_km = abs(pred_min_jd - true_min_jd) * SECONDS_PER_DAY * max(speed_km_s, 0.0)
        combined_km = math.sqrt(depth_error_km * depth_error_km + timing_equiv_km * timing_equiv_km)
        records.append(
            {
                "center_jd": float(center_jd),
                "timing_hours": float(timing_hours),
                "depth_error_km": float(depth_error_km),
                "timing_equiv_km": float(timing_equiv_km),
                "combined_km": float(combined_km),
                "window_span_hours": float(span_hours),
            }
        )

    if not records:
        return {
            "encounter_count": 0.0,
            "timing_hours_mean": float("nan"),
            "timing_hours_median": float("nan"),
            "depth_error_km_mean": float("nan"),
            "depth_error_km_median": float("nan"),
            "combined_km_mean": float("nan"),
            "combined_km_median": float("nan"),
            "records": [],
        }

    timing = np.asarray([row["timing_hours"] for row in records], dtype=float)
    depth = np.asarray([row["depth_error_km"] for row in records], dtype=float)
    combined = np.asarray([row["combined_km"] for row in records], dtype=float)
    return {
        "encounter_count": float(len(records)),
        "timing_hours_mean": float(np.mean(timing)),
        "timing_hours_median": float(np.median(timing)),
        "depth_error_km_mean": float(np.mean(depth)),
        "depth_error_km_median": float(np.median(depth)),
        "combined_km_mean": float(np.mean(combined)),
        "combined_km_median": float(np.median(combined)),
        "records": records,
    }


def _build_time_block_partitions(
    jd: Any,
    neo: NEOObject,
    refine_step: str,
    refine_window_days: float,
) -> tuple[Any, Any, Any, dict[str, float]]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    n = len(jd_arr)
    idx = np.arange(n)
    block_count = int(np.clip(n // 160, 8, 18))
    block_edges = np.linspace(0, n, block_count + 1, dtype=int)
    train_mask = np.ones(n, dtype=bool)
    calib_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    for block in range(block_count):
        start = block_edges[block]
        stop = block_edges[block + 1]
        role = block % 6
        if role == 2:
            val_mask[start:stop] = True
        elif role == 4:
            calib_mask[start:stop] = True
    train_mask &= ~(calib_mask | val_mask)

    step_days = max(_parse_step_days(refine_step), 1.0 / 1440.0)
    embargo_days = max(3.0 * step_days, min(float(refine_window_days) / 12.0, 0.35))
    forced_anchor_points = 0
    for ca in neo.close_approaches:
        if jd_arr[0] <= ca.jd_tdb <= jd_arr[-1]:
            near = np.abs(jd_arr - ca.jd_tdb) <= embargo_days
            if not np.any(near):
                near[int(np.argmin(np.abs(jd_arr - ca.jd_tdb)))] = True
            forced_anchor_points += int(np.count_nonzero(near & ~val_mask))
            val_mask |= near
            calib_mask &= ~near
    train_mask = ~(calib_mask | val_mask)

    if int(np.count_nonzero(val_mask)) < max(10, n // 10):
        val_mask |= (idx % 7) == 3
        calib_mask &= ~val_mask
    if int(np.count_nonzero(calib_mask)) < max(20, n // 12):
        candidate = np.flatnonzero(~val_mask)
        stride = max(9, len(candidate) // max(n // 14, 1))
        extra = candidate[::stride]
        calib_mask[extra] = True
        calib_mask &= ~val_mask
    train_mask = ~(calib_mask | val_mask)
    diagnostics = {
        "validation_blocks": float(block_count),
        "cad_embargo_days": float(embargo_days),
        "cad_forced_validation_points": float(forced_anchor_points),
        "train_fraction": float(np.mean(train_mask)),
        "calibration_fraction": float(np.mean(calib_mask)),
        "validation_fraction": float(np.mean(val_mask)),
    }
    return train_mask, calib_mask, val_mask, diagnostics


def _numerical_training_weights(meta: dict[str, Any], train_mask: Any) -> Any:
    import numpy as np

    jd = np.asarray(meta["jd"], dtype=float)
    dist = np.asarray(meta["dist_au"], dtype=float)
    dt = np.gradient(jd)
    density = np.clip(dt / max(float(np.nanmedian(dt)), 1e-9), 0.25, 4.0)
    log_dist = np.log(np.maximum(dist, 1e-300))
    first = np.gradient(log_dist, jd)
    second = np.gradient(first, jd)
    curvature = np.abs(second)
    curvature_scale = float(np.nanmedian(curvature[train_mask])) or float(np.nanmean(curvature)) or 1.0
    curvature_weight = 1.0 + np.clip(curvature / max(curvature_scale, 1e-18), 0.0, 8.0) / 4.0
    close_scale = max(float(np.nanpercentile(dist[train_mask], 15)), 1e-6)
    close_weight = 1.0 + 2.0 / (1.0 + (dist / close_scale) ** 2)
    weights = density * curvature_weight * close_weight
    train_median = float(np.nanmedian(weights[train_mask])) or 1.0
    weights = np.clip(weights / train_median, 0.1, 10.0)
    return weights


def _fit_model_with_weights(model: Any, X_train: Any, y_train: Any, sample_weight: Any) -> None:
    try:
        model.fit(X_train, y_train, sample_weight=sample_weight)
        return
    except (TypeError, ValueError):
        pass
    if hasattr(model, "steps") and getattr(model, "steps"):
        final_name = model.steps[-1][0]
        try:
            model.fit(X_train, y_train, **{f"{final_name}__sample_weight": sample_weight})
            return
        except (TypeError, ValueError):
            pass
    model.fit(X_train, y_train)


def _localized_conformal_widths(
    jd: Any,
    dist_au: Any,
    val_mask: Any,
    abs_log_error: Any,
    quantile: float = 0.90,
) -> Any:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    log_dist = np.log10(np.maximum(np.asarray(dist_au, dtype=float), 1e-300))
    val_idx = np.flatnonzero(val_mask)
    val_err = np.asarray(abs_log_error, dtype=float)
    if len(val_idx) == 0:
        return np.zeros_like(jd_arr)
    global_q = float(np.quantile(val_err, quantile))
    tj = jd_arr[val_idx]
    td = log_dist[val_idx]
    tj_scale = max(float(np.nanstd(tj)), 1e-9)
    td_scale = max(float(np.nanstd(td)), 1e-9)
    widths = np.empty_like(jd_arr)
    for i, (jdi, ldi) in enumerate(zip(jd_arr, log_dist)):
        d2 = ((tj - jdi) / tj_scale) ** 2 + ((td - ldi) / td_scale) ** 2
        k = min(len(val_idx), max(12, int(math.sqrt(len(val_idx)))))
        near = np.argpartition(d2, k - 1)[:k]
        local_q = float(np.quantile(val_err[near], quantile))
        widths[i] = max(global_q, local_q)
    return widths


def _build_purged_time_splits(
    jd: Any,
    n_splits: int,
    embargo_days: float,
    min_train_points: int = 120,
) -> list[tuple[Any, Any]]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    idx = np.arange(len(jd_arr))
    if len(idx) < max(min_train_points + 20, 80):
        return []
    edges = np.linspace(0, len(idx), n_splits + 1, dtype=int)
    splits: list[tuple[Any, Any]] = []
    for fold in range(n_splits):
        test_idx = idx[edges[fold] : edges[fold + 1]]
        if len(test_idx) < 12:
            continue
        left = float(jd_arr[test_idx[0]] - embargo_days)
        right = float(jd_arr[test_idx[-1]] + embargo_days)
        train_idx = idx[(jd_arr < left) | (jd_arr > right)]
        if len(train_idx) < min_train_points:
            continue
        splits.append((train_idx, test_idx))
    return splits


def _r2_score_np(y_true: Any, y_pred: Any) -> float:
    import numpy as np

    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((pred - true) ** 2))
    centered = true - float(np.mean(true))
    ss_tot = float(np.sum(centered * centered))
    return 1.0 - ss_res / max(ss_tot, 1e-18)


def _median_absolute_error_np(y_true: Any, y_pred: Any) -> float:
    import numpy as np

    return float(np.median(np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))))


def _tensorflow_available_version() -> str:
    try:
        import tensorflow as tf  # type: ignore
    except Exception as exc:
        raise SourceError(
            "TensorFlow is required for the legacy neural residual helpers in this build. "
            "Install it in the project environment, e.g. `/Users/sebastianp/Asteroid-NEO/.venv/bin/pip install tensorflow`."
        ) from exc
    return str(tf.__version__)


class _TensorFlowTabularRegressor:
    def __init__(
        self,
        name: str,
        hidden_layers: tuple[int, ...],
        learning_rate: float,
        dropout: float,
        l2: float,
        epochs: int,
        batch_size: int,
        seed: int,
        loss: str = "huber",
    ) -> None:
        self.name = name
        self.hidden_layers = hidden_layers
        self.learning_rate = float(learning_rate)
        self.dropout = float(dropout)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.loss = loss
        self.model: Any | None = None
        self.x_mean: Any | None = None
        self.x_scale: Any | None = None
        self.feature_importances_: Any | None = None
        self.y_mean = 0.0
        self.y_scale = 1.0

    def _build_model(self, n_features: int) -> Any:
        import tensorflow as tf  # type: ignore

        try:
            tf.keras.utils.set_random_seed(self.seed)
        except Exception:
            pass
        regularizer = tf.keras.regularizers.l2(self.l2) if self.l2 > 0.0 else None
        layers: list[Any] = [tf.keras.layers.Input(shape=(n_features,))]
        for width in self.hidden_layers:
            layers.append(
                tf.keras.layers.Dense(
                    int(width),
                    activation="swish",
                    kernel_regularizer=regularizer,
                )
            )
            layers.append(tf.keras.layers.LayerNormalization())
            if self.dropout > 0.0:
                layers.append(tf.keras.layers.Dropout(self.dropout))
        layers.append(tf.keras.layers.Dense(1))
        model = tf.keras.Sequential(layers, name=self.name)
        try:
            optimizer = tf.keras.optimizers.AdamW(learning_rate=self.learning_rate, weight_decay=self.l2)
        except Exception:
            optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        if self.loss == "mse":
            loss_obj: Any = tf.keras.losses.MeanSquaredError()
        else:
            loss_obj = tf.keras.losses.Huber(delta=1.0)
        model.compile(optimizer=optimizer, loss=loss_obj)
        return model

    def fit(self, X_train: Any, y_train: Any, sample_weight: Any | None = None) -> "_TensorFlowTabularRegressor":
        import numpy as np
        import tensorflow as tf  # type: ignore

        X = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train, dtype=float).reshape(-1, 1)
        if len(X) == 0:
            raise ValueError("cannot fit TensorFlow model on empty data")
        self.x_mean = np.nanmean(X, axis=0)
        self.x_scale = np.nanstd(X, axis=0)
        self.x_scale = np.where(np.asarray(self.x_scale) > 1e-12, self.x_scale, 1.0)
        Xn = (np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0) - self.x_mean) / self.x_scale
        self.y_mean = float(np.nanmean(y))
        self.y_scale = float(np.nanstd(y)) or 1.0
        if not math.isfinite(self.y_scale) or self.y_scale < 1e-12:
            self.y_scale = 1.0
        yn = (y - self.y_mean) / self.y_scale
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights is not None:
            weights = np.clip(weights, 1e-9, None)

        self.model = self._build_model(Xn.shape[1])
        callbacks: list[Any] = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=18,
                restore_best_weights=True,
                min_delta=1e-5,
            )
        ]
        validation_split = 0.12 if len(Xn) >= 240 else 0.0
        fit_kwargs: dict[str, Any] = {
            "epochs": self.epochs,
            "batch_size": min(self.batch_size, max(16, len(Xn))),
            "verbose": 0,
            "shuffle": False,
        }
        if validation_split > 0.0:
            fit_kwargs["validation_split"] = validation_split
            fit_kwargs["callbacks"] = callbacks
        if weights is not None:
            fit_kwargs["sample_weight"] = weights
        self.model.fit(Xn, yn, **fit_kwargs)
        try:
            first_kernel = self.model.layers[0].get_weights()[0]
            salience = np.mean(np.abs(first_kernel), axis=1)
            total = float(np.sum(salience))
            self.feature_importances_ = salience / total if total > 0.0 else salience
        except Exception:
            self.feature_importances_ = None
        return self

    def predict(self, X: Any) -> Any:
        import numpy as np

        if self.model is None or self.x_mean is None or self.x_scale is None:
            raise ValueError("TensorFlow model has not been fitted")
        arr = np.asarray(X, dtype=float)
        Xn = (np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0) - self.x_mean) / self.x_scale
        pred = self.model.predict(Xn, verbose=0).reshape(-1)
        return pred * self.y_scale + self.y_mean


def _bootstrap_metric_band(
    y_true: Any,
    y_pred: Any,
    metric_name: str,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> dict[str, float]:
    import numpy as np

    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    n = len(y_true_arr)
    if n == 0:
        return {"low": float("nan"), "median": float("nan"), "high": float("nan")}

    rng = np.random.default_rng(seed)
    values = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample = rng.integers(0, n, size=n)
        err = y_pred_arr[sample] - y_true_arr[sample]
        if metric_name == "mae":
            values[i] = float(np.mean(np.abs(err)))
        elif metric_name == "rmse":
            values[i] = float(np.sqrt(np.mean(err * err)))
        else:
            raise ValueError(f"unsupported metric_name={metric_name!r}")
    q = np.quantile(values, [0.05, 0.50, 0.95])
    return {"low": float(q[0]), "median": float(q[1]), "high": float(q[2])}


def _coverage_by_distance_regime(
    dist_au: Any,
    covered: Any,
    pred_km: Any,
    true_km: Any,
) -> dict[str, dict[str, float]]:
    import numpy as np

    dist_arr = np.asarray(dist_au, dtype=float)
    covered_arr = np.asarray(covered, dtype=bool)
    pred_arr = np.asarray(pred_km, dtype=float)
    true_arr = np.asarray(true_km, dtype=float)
    if len(dist_arr) == 0:
        return {}
    q1, q2 = np.quantile(dist_arr, [1.0 / 3.0, 2.0 / 3.0])
    regimes = {
        "near": dist_arr <= q1,
        "mid": (dist_arr > q1) & (dist_arr <= q2),
        "far": dist_arr > q2,
    }
    summary: dict[str, dict[str, float]] = {}
    for name, mask in regimes.items():
        if not np.any(mask):
            continue
        err = pred_arr[mask] - true_arr[mask]
        summary[name] = {
            "n": float(np.count_nonzero(mask)),
            "coverage": float(np.mean(covered_arr[mask])),
            "mae_km": float(np.mean(np.abs(err))),
            "rmse_km": float(np.sqrt(np.mean(err * err))),
            "median_distance_km": float(np.median(true_arr[mask])),
        }
    return summary


def _select_primary_tensorflow_model(
    X_train: Any,
    y_train: Any,
    train_weight: Any,
    jd_train: Any,
    embargo_days: float,
    baseline_log_train: Any | None = None,
) -> tuple[str, Any, dict[str, dict[str, float]], int]:
    import numpy as np

    _tensorflow_available_version()
    baseline = np.zeros_like(np.asarray(y_train, dtype=float)) if baseline_log_train is None else np.asarray(baseline_log_train, dtype=float)
    residual_target = np.asarray(y_train, dtype=float) - baseline
    candidate_factories: dict[str, Any] = {
        "TF_MLP_Huber_compact": lambda: _TensorFlowTabularRegressor(
            name="tf_mlp_huber_compact",
            hidden_layers=(96, 48),
            learning_rate=8.0e-4,
            dropout=0.04,
            l2=1.0e-5,
            epochs=260,
            batch_size=96,
            seed=37,
            loss="huber",
        ),
        "TF_MLP_Huber_deep": lambda: _TensorFlowTabularRegressor(
            name="tf_mlp_huber_deep",
            hidden_layers=(192, 96, 48),
            learning_rate=6.0e-4,
            dropout=0.06,
            l2=2.0e-5,
            epochs=320,
            batch_size=128,
            seed=41,
            loss="huber",
        ),
        "TF_MLP_MSE_wide": lambda: _TensorFlowTabularRegressor(
            name="tf_mlp_mse_wide",
            hidden_layers=(256, 128, 64),
            learning_rate=5.0e-4,
            dropout=0.05,
            l2=2.0e-5,
            epochs=300,
            batch_size=128,
            seed=43,
            loss="mse",
        ),
    }
    split_count = int(np.clip(len(y_train) // 900, 3, 4))
    splits = _build_purged_time_splits(jd_train, split_count, embargo_days=max(float(embargo_days), 1.0 / 24.0))
    if not splits:
        fallback_name = "TF_MLP_Huber_compact"
        fallback_model = candidate_factories[fallback_name]()
        _fit_model_with_weights(fallback_model, X_train, residual_target, train_weight)
        return fallback_name, fallback_model, {}, 0

    scores: dict[str, dict[str, float]] = {}
    for name, factory in candidate_factories.items():
        fold_mae: list[float] = []
        fold_rmse: list[float] = []
        fold_r2: list[float] = []
        for fit_idx, test_idx in splits:
            model = factory()
            _fit_model_with_weights(model, X_train[fit_idx], residual_target[fit_idx], train_weight[fit_idx])
            pred = baseline[test_idx] + np.asarray(model.predict(X_train[test_idx]), dtype=float)
            true_km = 10.0 ** y_train[test_idx] * AU_KM
            pred_km = 10.0 ** pred * AU_KM
            err = pred_km - true_km
            fold_mae.append(float(np.mean(np.abs(err))))
            fold_rmse.append(float(np.sqrt(np.mean(err * err))))
            fold_r2.append(_r2_score_np(y_train[test_idx], pred))
        scores[name] = {
            "cv_mae_km_mean": float(np.mean(fold_mae)),
            "cv_mae_km_std": float(np.std(fold_mae)),
            "cv_rmse_km_mean": float(np.mean(fold_rmse)),
            "cv_rmse_km_std": float(np.std(fold_rmse)),
            "cv_r2_log_mean": float(np.mean(fold_r2)),
            "cv_r2_log_std": float(np.std(fold_r2)),
        }

    best_name = min(
        scores,
        key=lambda name: (
            scores[name]["cv_rmse_km_mean"],
            scores[name]["cv_rmse_km_std"],
            scores[name]["cv_mae_km_mean"],
        ),
    )
    best_model = candidate_factories[best_name]()
    _fit_model_with_weights(best_model, X_train, residual_target, train_weight)
    return best_name, best_model, scores, len(splits)


def _build_local_refinement_design(
    meta: dict[str, Any],
    neo: NEOObject,
    refine_window_days: float,
    base_X: Any | None = None,
    base_feature_names: list[str] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    import numpy as np

    jd = np.asarray(meta["jd"], dtype=float)
    dist = np.asarray(meta["dist_au"], dtype=float)
    geo_pos = np.asarray(meta["geo_pos_au"], dtype=float)
    geo_vel = np.asarray(meta["geo_vel_au_d"], dtype=float)
    geo_accel_vec = np.asarray(meta["geo_accel_au_d2"], dtype=float)
    geo_jerk_vec = np.asarray(meta["geo_jerk_au_d3"], dtype=float)
    helio_pos = np.asarray(meta["helio_pos_au"], dtype=float)
    helio_vel = np.asarray(meta["helio_vel_au_d"], dtype=float)
    range_rate = np.asarray(meta["geo_range_rate_au_d"], dtype=float)
    transverse = np.asarray(meta["geo_transverse_speed_au_d"], dtype=float)
    geo_speed = np.asarray(meta["geo_speed_au_d"], dtype=float)
    geo_accel = np.asarray(meta["geo_accel_norm_au_d2"], dtype=float)
    range_accel = np.asarray(meta["geo_range_accel_au_d2"], dtype=float)
    range_jerk = np.asarray(meta["geo_range_jerk_au_d3"], dtype=float)
    curvature = np.asarray(meta["geo_log_range_curvature_d2"], dtype=float)
    third = np.asarray(meta["geo_log_range_third_d3"], dtype=float)
    geo_speed_slope = np.asarray(meta["geo_speed_slope_au_d2"], dtype=float)
    helio_speed = np.asarray(meta["helio_speed_au_d"], dtype=float)
    helio_accel = np.asarray(meta["helio_accel_norm_au_d2"], dtype=float)
    helio_speed_slope = np.asarray(meta["helio_speed_slope_au_d2"], dtype=float)
    helio_energy = np.asarray(meta["helio_specific_energy_m2_s2"], dtype=float)
    helio_ecc = np.asarray(meta["helio_eccentricity_inst"], dtype=float)
    helio_sma = np.asarray(meta["helio_sma_inst_au"], dtype=float)
    cos_geo_helio = np.asarray(meta["cos_geo_helio"], dtype=float)
    gi = np.asarray(meta["gi_log"], dtype=float)
    oi = np.asarray(meta["oi_log"], dtype=float)
    pdf_arrays = {
        name: np.asarray(values, dtype=float)
        for name, values in sorted(meta.get("pdf_arrays", {}).items())
    }

    if neo.close_approaches:
        cad_jd = np.asarray([float(ca.jd_tdb) for ca in neo.close_approaches], dtype=float)
        cad_dist = np.asarray([float(ca.distance_au) for ca in neo.close_approaches], dtype=float)
        delta = jd[:, None] - cad_jd[None, :]
        nearest = np.argmin(np.abs(delta), axis=1)
        nearest_cad_distance_au = cad_dist[nearest]
    else:
        fallback_idx = int(np.argmin(dist))
        cad_jd = np.asarray([float(jd[fallback_idx])], dtype=float)
        cad_dist = np.asarray([float(dist[fallback_idx])], dtype=float)
        nearest = np.zeros(len(jd), dtype=int)
        nearest_cad_distance_au = np.full(len(jd), cad_dist[0], dtype=float)

    encounter_sample_idx = np.asarray([int(np.argmin(np.abs(jd - center_jd))) for center_jd in cad_jd], dtype=int)
    encounter_sample_jd = jd[encounter_sample_idx]

    def _normalize_rows(values: Any, fallback: Any) -> Any:
        arr = np.asarray(values, dtype=float)
        out = np.asarray(fallback, dtype=float).copy()
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        np.divide(arr, np.maximum(norms, 1e-300), out=out, where=norms > 1e-300)
        return out

    current_r_hat = geo_pos / np.maximum(dist[:, None], 1e-300)
    current_h_hat = _normalize_rows(
        np.cross(geo_pos, geo_vel),
        np.repeat(np.array([[0.0, 0.0, 1.0]], dtype=float), len(jd), axis=0),
    )
    current_t_hat = _normalize_rows(
        np.cross(current_h_hat, current_r_hat),
        _normalize_rows(
            geo_vel,
            np.repeat(np.array([[1.0, 0.0, 0.0]], dtype=float), len(jd), axis=0),
        ),
    )

    ref_geo_pos = geo_pos[encounter_sample_idx][nearest]
    ref_geo_vel = geo_vel[encounter_sample_idx][nearest]
    ref_geo_accel_vec = geo_accel_vec[encounter_sample_idx][nearest]
    ref_geo_jerk_vec = geo_jerk_vec[encounter_sample_idx][nearest]
    ref_helio_pos = helio_pos[encounter_sample_idx][nearest]
    ref_helio_vel = helio_vel[encounter_sample_idx][nearest]
    ref_dist = dist[encounter_sample_idx][nearest]
    ref_geo_speed = geo_speed[encounter_sample_idx][nearest]
    ref_helio_r = np.linalg.norm(helio_pos[encounter_sample_idx], axis=1)[nearest]
    ref_helio_speed = helio_speed[encounter_sample_idx][nearest]
    ref_helio_energy = helio_energy[encounter_sample_idx][nearest]
    ref_helio_ecc = helio_ecc[encounter_sample_idx][nearest]
    ref_helio_sma = helio_sma[encounter_sample_idx][nearest]
    ref_gi = gi[encounter_sample_idx][nearest]
    ref_oi = oi[encounter_sample_idx][nearest]
    ref_range_rate = range_rate[encounter_sample_idx][nearest]
    ref_range_accel = range_accel[encounter_sample_idx][nearest]
    ref_range_jerk = range_jerk[encounter_sample_idx][nearest]
    ref_transverse = transverse[encounter_sample_idx][nearest]
    subhour_window_days = min(max(float(refine_window_days) * 0.25, 2.0 / 24.0), 1.0)
    encounter_state_min_dt = np.asarray(
        [
            _solve_state_taylor_minimum(
                geo_pos[idx],
                geo_vel[idx],
                geo_accel_vec[idx],
                geo_jerk_vec[idx],
                subhour_window_days,
            )[0]
            for idx in encounter_sample_idx
        ],
        dtype=float,
    )
    encounter_state_min_dist = np.asarray(
        [
            _solve_state_taylor_minimum(
                geo_pos[idx],
                geo_vel[idx],
                geo_accel_vec[idx],
                geo_jerk_vec[idx],
                subhour_window_days,
            )[1]
            for idx in encounter_sample_idx
        ],
        dtype=float,
    )
    encounter_center_jd_by_row = (encounter_sample_jd + encounter_state_min_dt)[nearest]
    encounter_sample_jd_by_row = encounter_sample_jd[nearest]
    baseline_min_distance_au = encounter_state_min_dist[nearest]
    encounter_speed_km_s_by_row = ref_geo_speed * AU_KM / SECONDS_PER_DAY
    signed_dt_to_cad_days = jd - cad_jd[nearest]
    signed_dt_from_sample_days = jd - encounter_sample_jd_by_row
    signed_dt_days = jd - encounter_center_jd_by_row
    abs_dt_days = np.abs(signed_dt_days)

    ref_r_hat = _normalize_rows(ref_geo_pos, current_r_hat)
    ref_h_hat = _normalize_rows(np.cross(ref_geo_pos, ref_geo_vel), current_h_hat)
    ref_t_hat = _normalize_rows(np.cross(ref_h_hat, ref_r_hat), current_t_hat)

    delta_geo_pos = geo_pos - ref_geo_pos
    delta_geo_vel = geo_vel - ref_geo_vel
    delta_helio_pos = helio_pos - ref_helio_pos
    delta_helio_vel = helio_vel - ref_helio_vel

    delta_geo_pos_rad = np.einsum("ij,ij->i", delta_geo_pos, ref_r_hat)
    delta_geo_pos_tan = np.einsum("ij,ij->i", delta_geo_pos, ref_t_hat)
    delta_geo_pos_norm = np.einsum("ij,ij->i", delta_geo_pos, ref_h_hat)
    delta_geo_vel_rad = np.einsum("ij,ij->i", delta_geo_vel, ref_r_hat)
    delta_geo_vel_tan = np.einsum("ij,ij->i", delta_geo_vel, ref_t_hat)
    delta_geo_vel_norm = np.einsum("ij,ij->i", delta_geo_vel, ref_h_hat)
    delta_helio_pos_norm = np.linalg.norm(delta_helio_pos, axis=1)
    delta_helio_vel_norm = np.linalg.norm(delta_helio_vel, axis=1)
    signed_dt_sample_col = signed_dt_from_sample_days[:, None]
    physics_taylor_pos = (
        ref_geo_pos
        + ref_geo_vel * signed_dt_sample_col
        + 0.5 * ref_geo_accel_vec * (signed_dt_sample_col * signed_dt_sample_col)
        + (ref_geo_jerk_vec * signed_dt_sample_col * signed_dt_sample_col * signed_dt_sample_col) / 6.0
    )
    physics_taylor_dist = np.linalg.norm(physics_taylor_pos, axis=1)
    scalar_taylor_dist = (
        ref_dist
        + ref_range_rate * signed_dt_from_sample_days
        + 0.5 * ref_range_accel * signed_dt_from_sample_days * signed_dt_from_sample_days
        + (ref_range_jerk * signed_dt_from_sample_days * signed_dt_from_sample_days * signed_dt_from_sample_days) / 6.0
    )
    taylor_floor = np.maximum(ref_dist * 1.0e-6, 1e-12)
    physics_taylor_dist = np.maximum(physics_taylor_dist, taylor_floor)
    scalar_taylor_dist = np.maximum(scalar_taylor_dist, taylor_floor)
    physics_taylor_log = np.log10(np.maximum(physics_taylor_dist, 1e-300))
    scalar_taylor_log = np.log10(np.maximum(scalar_taylor_dist, 1e-300))

    range_scale_au = max(float(np.nanquantile(dist, 0.20)), 1e-6)
    near_mask = dist <= float(np.nanquantile(dist, 0.30))
    time_reference = abs_dt_days[near_mask] if np.any(near_mask) else abs_dt_days
    finite_time = time_reference[np.isfinite(time_reference) & (time_reference > 0.0)]
    if len(finite_time):
        time_scale_days = max(float(refine_window_days), float(np.nanquantile(finite_time, 0.35)))
    else:
        time_scale_days = max(float(refine_window_days), 1.0)
    objective_window_days = max(float(refine_window_days), 1.0 / 24.0)

    range_gate = 1.0 / (1.0 + (dist / range_scale_au) ** 2)
    time_gate = 1.0 / (1.0 + (abs_dt_days / max(time_scale_days, 1e-9)) ** 2)
    window_sigma_days = max(objective_window_days * 0.50, 1.0 / 24.0)
    window_gaussian = np.exp(-0.5 * (abs_dt_days / window_sigma_days) ** 2)
    baseline_distance_ratio = dist / np.maximum(baseline_min_distance_au, 1e-300)
    anchor_distance_gate = 1.0 / (1.0 + baseline_distance_ratio * baseline_distance_ratio)
    locality_score = np.sqrt(np.clip(range_gate * time_gate, 0.0, 1.0))
    proposal_taper = np.clip(
        np.sqrt(np.clip(window_gaussian, 0.0, 1.0)) * np.sqrt(np.clip(anchor_distance_gate, 0.0, 1.0)),
        0.0,
        1.0,
    )
    encounter_window_mask = abs_dt_days <= objective_window_days
    local_objective_weight = (
        (0.35 + 0.65 * window_gaussian)
        * (0.35 + 0.65 * np.sqrt(np.clip(anchor_distance_gate, 0.0, 1.0)))
        * (0.50 + 0.50 * locality_score)
    )
    local_objective_weight = np.clip(local_objective_weight, 0.15, 4.0)

    feature_columns: list[Any] = []
    feature_names: list[str] = []

    def add_feature(name: str, values: Any) -> None:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            arr = np.full(len(jd), float(arr))
        feature_columns.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
        feature_names.append(name)

    if base_X is not None and base_feature_names is not None:
        base_arr = np.asarray(base_X, dtype=float)
        for i, name in enumerate(base_feature_names):
            add_feature(f"global__{name}", base_arr[:, i])

    for name, values in [
        ("signed_dt_days", signed_dt_days),
        ("signed_dt_to_sample_days", signed_dt_from_sample_days),
        ("signed_dt_to_cad_days", signed_dt_to_cad_days),
        ("abs_dt_days", abs_dt_days),
        ("signed_dt_over_scale", signed_dt_days / max(time_scale_days, 1e-9)),
        ("signed_dt_sq_over_scale2", (signed_dt_days / max(time_scale_days, 1e-9)) ** 2),
        ("signed_dt_cu_over_scale3", (signed_dt_days / max(time_scale_days, 1e-9)) ** 3),
        ("log_abs_dt_days", np.log10(np.maximum(abs_dt_days + 1e-6, 1e-6))),
        ("time_gate", time_gate),
        ("window_gaussian_gate", window_gaussian),
        ("range_gate", range_gate),
        ("anchor_distance_gate", anchor_distance_gate),
        ("locality_score", locality_score),
        ("encounter_window_indicator", encounter_window_mask.astype(float)),
        ("log_nearest_cad_distance_au", np.log10(np.maximum(nearest_cad_distance_au, 1e-300))),
        ("log_baseline_min_distance_au", np.log10(np.maximum(baseline_min_distance_au, 1e-300))),
        ("log_geo_to_anchor_distance_ratio", np.log10(np.maximum(baseline_distance_ratio, 1e-300))),
        ("delta_log_geo_distance_to_anchor", np.log10(np.maximum(dist, 1e-300)) - np.log10(np.maximum(baseline_min_distance_au, 1e-300))),
        ("baseline_center_offset_from_sample_hours", (encounter_center_jd_by_row - encounter_sample_jd_by_row) * 24.0),
        ("baseline_center_offset_from_cad_hours", (encounter_center_jd_by_row - cad_jd[nearest]) * 24.0),
        ("log_state_taylor_distance_au", physics_taylor_log),
        ("log_scalar_taylor_distance_au", scalar_taylor_log),
        ("delta_log_state_taylor_to_anchor", physics_taylor_log - np.log10(np.maximum(baseline_min_distance_au, 1e-300))),
        ("delta_log_state_taylor_to_scalar", physics_taylor_log - scalar_taylor_log),
        ("ref_range_rate_dt_au", ref_range_rate * signed_dt_from_sample_days),
        ("ref_range_accel_dt2_au", 0.5 * ref_range_accel * signed_dt_from_sample_days * signed_dt_from_sample_days),
        ("ref_range_jerk_dt3_au", (ref_range_jerk * signed_dt_from_sample_days * signed_dt_from_sample_days * signed_dt_from_sample_days) / 6.0),
        (
            "ref_local_taylor_shift_au",
            ref_range_rate * signed_dt_from_sample_days
            + 0.5 * ref_range_accel * signed_dt_from_sample_days * signed_dt_from_sample_days
            + (ref_range_jerk * signed_dt_from_sample_days * signed_dt_from_sample_days * signed_dt_from_sample_days) / 6.0,
        ),
        ("delta_geo_pos_radial_au", delta_geo_pos_rad),
        ("delta_geo_pos_transverse_au", delta_geo_pos_tan),
        ("delta_geo_pos_normal_au", delta_geo_pos_norm),
        ("delta_geo_pos_radial_norm", delta_geo_pos_rad / np.maximum(ref_dist, range_scale_au)),
        ("delta_geo_pos_transverse_norm", delta_geo_pos_tan / np.maximum(ref_dist, range_scale_au)),
        ("delta_geo_pos_normal_norm", delta_geo_pos_norm / np.maximum(ref_dist, range_scale_au)),
        ("delta_geo_vel_radial_au_d", delta_geo_vel_rad),
        ("delta_geo_vel_transverse_au_d", delta_geo_vel_tan),
        ("delta_geo_vel_normal_au_d", delta_geo_vel_norm),
        ("delta_geo_vel_radial_norm", delta_geo_vel_rad / np.maximum(ref_geo_speed, 1e-300)),
        ("delta_geo_vel_transverse_norm", delta_geo_vel_tan / np.maximum(ref_geo_speed, 1e-300)),
        ("delta_geo_vel_normal_norm", delta_geo_vel_norm / np.maximum(ref_geo_speed, 1e-300)),
        ("delta_helio_pos_norm_au", delta_helio_pos_norm),
        ("delta_helio_vel_norm_au_d", delta_helio_vel_norm),
        ("delta_log_helio_r", np.log10(np.maximum(np.linalg.norm(helio_pos, axis=1), 1e-300)) - np.log10(np.maximum(ref_helio_r, 1e-300))),
        ("delta_helio_speed_au_d", helio_speed - ref_helio_speed),
        ("delta_helio_speed_slope_au_d2", helio_speed_slope - helio_speed_slope[encounter_sample_idx][nearest]),
        ("delta_helio_accel_norm_au_d2", helio_accel - helio_accel[encounter_sample_idx][nearest]),
        ("delta_log_helio_energy", _safe_log10_abs(helio_energy) - _safe_log10_abs(ref_helio_energy)),
        ("delta_helio_eccentricity", helio_ecc - ref_helio_ecc),
        ("delta_log_helio_sma", _safe_log10_abs(helio_sma) - _safe_log10_abs(ref_helio_sma)),
        ("delta_cos_geo_helio", cos_geo_helio - cos_geo_helio[encounter_sample_idx][nearest]),
        ("delta_gi_log10_abs", gi - ref_gi),
        ("delta_oi_log10_abs", oi - ref_oi),
        ("delta_range_rate_au_d", range_rate - ref_range_rate),
        ("delta_transverse_speed_au_d", transverse - ref_transverse),
        ("delta_geo_speed_au_d", geo_speed - ref_geo_speed),
        ("delta_geo_speed_slope_au_d2", geo_speed_slope - geo_speed_slope[encounter_sample_idx][nearest]),
        ("delta_geo_accel_norm_au_d2", geo_accel - geo_accel[encounter_sample_idx][nearest]),
        ("delta_geo_jerk_norm_au_d3", np.linalg.norm(geo_jerk_vec, axis=1) - np.linalg.norm(geo_jerk_vec[encounter_sample_idx][nearest], axis=1)),
        ("delta_geo_range_accel_au_d2", range_accel - range_accel[encounter_sample_idx][nearest]),
        ("delta_geo_range_jerk_au_d3", range_jerk - range_jerk[encounter_sample_idx][nearest]),
        ("delta_geo_log_range_curvature_d2", curvature - curvature[encounter_sample_idx][nearest]),
        ("delta_geo_log_range_third_d3", third - third[encounter_sample_idx][nearest]),
        ("range_rate_dt_au", range_rate * signed_dt_days),
        ("range_accel_dt2_au", 0.5 * range_accel * signed_dt_days * signed_dt_days),
        ("range_jerk_dt3_au", (range_jerk * signed_dt_days * signed_dt_days * signed_dt_days) / 6.0),
        (
            "local_taylor_range_shift_au",
            range_rate * signed_dt_days
            + 0.5 * range_accel * signed_dt_days * signed_dt_days
            + (range_jerk * signed_dt_days * signed_dt_days * signed_dt_days) / 6.0,
        ),
        ("local_objective_weight", local_objective_weight),
    ]:
        add_feature(name, values)

    for name, values in pdf_arrays.items():
        log_values = _safe_log10_abs(values)
        ref_values = log_values[encounter_sample_idx][nearest]
        add_feature(f"local_delta_log_pdf_{name}", log_values - ref_values)

    X_local = np.column_stack(feature_columns)
    diagnostics = {
        "local_range_scale_au": float(range_scale_au),
        "local_time_scale_days": float(time_scale_days),
        "local_objective_window_days": float(objective_window_days),
        "local_encounter_count": float(len(cad_jd)),
        "local_window_fraction": float(np.mean(encounter_window_mask)),
        "local_subhour_search_window_hours": float(subhour_window_days * 24.0),
        "local_baseline_center_offset_from_sample_hours_median": float(np.median(np.abs(encounter_state_min_dt)) * 24.0),
        "local_baseline_center_offset_from_cad_hours_median": float(np.median(np.abs((encounter_sample_jd + encounter_state_min_dt) - cad_jd)) * 24.0),
        "locality_score_median": float(np.nanmedian(locality_score)),
        "locality_score_p90": float(np.nanquantile(locality_score, 0.90)),
        "local_proposal_taper_median": float(np.nanmedian(proposal_taper)),
        "local_proposal_taper_p90": float(np.nanquantile(proposal_taper, 0.90)),
        "local_objective_weight_median": float(np.nanmedian(local_objective_weight)),
        "local_objective_weight_p90": float(np.nanquantile(local_objective_weight, 0.90)),
        "local_taylor_state_scalar_gap_km_median": float(np.nanmedian(np.abs(physics_taylor_dist - scalar_taylor_dist)) * AU_KM),
        "local_basis_feature_count": float(len(feature_names)),
    }
    return X_local, {
        "locality_score": locality_score,
        "proposal_taper": proposal_taper,
        "encounter_window_mask": encounter_window_mask,
        "objective_weight": local_objective_weight,
        "physics_taylor_baseline_log": physics_taylor_log,
        "encounter_center_jd": encounter_center_jd_by_row,
        "encounter_speed_km_s": encounter_speed_km_s_by_row,
        "signed_dt_days": signed_dt_days,
        "abs_dt_days": abs_dt_days,
        "nearest_encounter_index": nearest,
        "diagnostics": diagnostics,
    }, feature_names


def _select_local_refinement_model(
    X_local: Any,
    y_true: Any,
    base_pred_log: Any,
    local_baseline_log: Any,
    locality_score: Any,
    proposal_taper: Any,
    encounter_center_jd: Any,
    encounter_speed_km_s: Any,
    sample_weight: Any,
    jd_local: Any,
    embargo_days: float,
    objective_window_days: float,
) -> tuple[str, Any, dict[str, dict[str, float]], int, float]:
    import numpy as np

    _tensorflow_available_version()

    correction_target = np.asarray(y_true, dtype=float) - np.asarray(local_baseline_log, dtype=float)
    base_pred = np.asarray(base_pred_log, dtype=float)
    local_baseline = np.asarray(local_baseline_log, dtype=float)
    gate = np.asarray(locality_score, dtype=float)
    taper = np.asarray(proposal_taper, dtype=float)
    encounter_jd = np.asarray(encounter_center_jd, dtype=float)
    encounter_speed = np.asarray(encounter_speed_km_s, dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    y_arr = np.asarray(y_true, dtype=float)

    factories: dict[str, Any] = {
        "TF_Local_Huber_compact": lambda: _TensorFlowTabularRegressor(
            name="tf_local_huber_compact",
            hidden_layers=(96, 48),
            learning_rate=8.0e-4,
            dropout=0.05,
            l2=2.0e-5,
            epochs=220,
            batch_size=64,
            seed=73,
            loss="huber",
        ),
        "TF_Local_Huber_expressive": lambda: _TensorFlowTabularRegressor(
            name="tf_local_huber_expressive",
            hidden_layers=(160, 80, 40),
            learning_rate=6.0e-4,
            dropout=0.08,
            l2=3.0e-5,
            epochs=260,
            batch_size=64,
            seed=79,
            loss="huber",
        ),
    }

    split_count = int(np.clip(len(y_arr) // 180, 3, 4))
    splits = _build_purged_time_splits(
        jd_local,
        split_count,
        embargo_days=max(float(embargo_days), 1.0 / 24.0),
        min_train_points=max(60, len(y_arr) // 3),
    )
    if not splits:
        fallback_name = "TF_Local_Huber_compact"
        fallback_model = factories[fallback_name]()
        _fit_model_with_weights(fallback_model, X_local, correction_target, weights)
        clip_scale = float(np.quantile(np.abs(correction_target), 0.98))
        return fallback_name, fallback_model, {}, 0, clip_scale

    scores: dict[str, dict[str, float]] = {}
    for name, factory in factories.items():
        fold_mae: list[float] = []
        fold_rmse: list[float] = []
        fold_center_combined: list[float] = []
        fold_center_timing: list[float] = []
        fold_center_depth: list[float] = []
        for fit_idx, test_idx in splits:
            model = factory()
            _fit_model_with_weights(model, X_local[fit_idx], correction_target[fit_idx], weights[fit_idx])
            fold_clip = float(np.quantile(np.abs(correction_target[fit_idx]), 0.98))
            pred_corr = np.asarray(model.predict(X_local[test_idx]), dtype=float)
            pred_corr = np.clip(pred_corr, -fold_clip, fold_clip)
            local_proposal_log = local_baseline[test_idx] + pred_corr
            pred_log = base_pred[test_idx] + gate[test_idx] * taper[test_idx] * (local_proposal_log - base_pred[test_idx])
            true_km = 10.0 ** y_arr[test_idx] * AU_KM
            pred_km = 10.0 ** pred_log * AU_KM
            err = pred_km - true_km
            metric_weight = np.clip(weights[test_idx], 1e-9, None)
            fold_mae.append(float(np.average(np.abs(err), weights=metric_weight)))
            fold_rmse.append(float(np.sqrt(np.average(err * err, weights=metric_weight))))
            center_stats = _encounter_center_objective(
                jd_local[test_idx],
                y_arr[test_idx],
                pred_log,
                encounter_jd[test_idx],
                encounter_speed[test_idx],
                objective_window_days,
            )
            if int(center_stats.get("encounter_count", 0.0)) > 0:
                fold_center_combined.append(float(center_stats["combined_km_mean"]))
                fold_center_timing.append(float(center_stats["timing_hours_mean"]))
                fold_center_depth.append(float(center_stats["depth_error_km_mean"]))
        scores[name] = {
            "cv_mae_km_mean": float(np.mean(fold_mae)),
            "cv_mae_km_std": float(np.std(fold_mae)),
            "cv_rmse_km_mean": float(np.mean(fold_rmse)),
            "cv_rmse_km_std": float(np.std(fold_rmse)),
            "cv_center_combined_km_mean": float(np.mean(fold_center_combined)) if fold_center_combined else float("nan"),
            "cv_center_combined_km_std": float(np.std(fold_center_combined)) if fold_center_combined else float("nan"),
            "cv_center_timing_hours_mean": float(np.mean(fold_center_timing)) if fold_center_timing else float("nan"),
            "cv_center_depth_error_km_mean": float(np.mean(fold_center_depth)) if fold_center_depth else float("nan"),
        }

    best_rmse = min(scores[name]["cv_rmse_km_mean"] for name in scores)
    rmse_tolerance = max(best_rmse * 0.02, 5.0e3)
    eligible = [
        name
        for name in scores
        if scores[name]["cv_rmse_km_mean"] <= best_rmse + rmse_tolerance
    ]
    best_name = min(
        eligible or list(scores.keys()),
        key=lambda name: (
            scores[name]["cv_center_combined_km_mean"] if math.isfinite(scores[name]["cv_center_combined_km_mean"]) else float("inf"),
            scores[name]["cv_rmse_km_mean"],
            scores[name]["cv_mae_km_mean"],
        ),
    )
    best_model = factories[best_name]()
    _fit_model_with_weights(best_model, X_local, correction_target, weights)
    clip_scale = float(np.quantile(np.abs(correction_target), 0.98))
    return best_name, best_model, scores, len(splits), clip_scale


def _build_anchor_validation_rows(
    neo: NEOObject,
    meta: dict[str, Any],
    pred_log: Any,
    lo_log: Any,
    hi_log: Any,
    global_pred_log: Any | None = None,
) -> list[dict[str, Any]]:
    import numpy as np

    jd = meta["jd"]
    true_dist = meta["dist_au"]
    pred = 10.0 ** pred_log
    lo = 10.0 ** lo_log
    hi = 10.0 ** hi_log
    global_pred = 10.0 ** np.asarray(global_pred_log, dtype=float) if global_pred_log is not None else None
    true_log = np.log10(np.maximum(true_dist, 1e-300))
    rows: list[dict[str, Any]] = []
    for i, ca in enumerate(neo.close_approaches, start=1):
        idx = int(np.argmin(np.abs(jd - ca.jd_tdb)))
        dt_hours = float((jd[idx] - ca.jd_tdb) * 24.0)
        cad_km = ca.distance_au * AU_KM
        horizons_km = float(true_dist[idx] * AU_KM)
        pred_km = float(pred[idx] * AU_KM)
        global_pred_km = float(global_pred[idx] * AU_KM) if global_pred is not None else float("nan")
        lo_km = float(lo[idx] * AU_KM)
        hi_km = float(hi[idx] * AU_KM)
        interp_true_log, interp_degree, interp_span_hours = _local_poly_predict_log_distance(jd, true_log, ca.jd_tdb)
        interp_pred_log, _, _ = _local_poly_predict_log_distance(jd, pred_log, ca.jd_tdb)
        interp_global_log = _local_poly_predict_log_distance(jd, np.log10(np.maximum(global_pred, 1e-300)), ca.jd_tdb)[0] if global_pred is not None else float("nan")
        interp_lo_log, _, _ = _local_poly_predict_log_distance(jd, lo_log, ca.jd_tdb)
        interp_hi_log, _, _ = _local_poly_predict_log_distance(jd, hi_log, ca.jd_tdb)
        interp_true_km = float((10.0 ** interp_true_log) * AU_KM)
        interp_pred_km = float((10.0 ** interp_pred_log) * AU_KM)
        interp_global_km = float((10.0 ** interp_global_log) * AU_KM) if global_pred is not None else float("nan")
        interp_lo_km = float((10.0 ** min(interp_lo_log, interp_hi_log)) * AU_KM)
        interp_hi_km = float((10.0 ** max(interp_lo_log, interp_hi_log)) * AU_KM)
        tf_recon = _tensorflow_encounter_reconstruction(jd, true_dist, ca.jd_tdb)
        tf_recon_km = float(tf_recon["distance_km"])
        rows.append(
            {
                "anchor_id": i,
                "cad_date_tdb": ca.calendar_date_tdb,
                "cad_jd_tdb": ca.jd_tdb,
                "cad_distance_au": ca.distance_au,
                "cad_distance_km": cad_km,
                "horizons_sample_date_tdb": meta["calendar"][idx],
                "horizons_sample_jd_tdb": float(jd[idx]),
                "sample_time_offset_hours": dt_hours,
                "horizons_sample_distance_au": float(true_dist[idx]),
                "horizons_sample_distance_km": horizons_km,
                "horizons_interpolated_distance_km": interp_true_km,
                "horizons_interpolated_minus_cad_km": interp_true_km - cad_km,
                "ml_global_predicted_distance_km": global_pred_km,
                "ml_global_minus_cad_km": global_pred_km - cad_km,
                "ml_predicted_distance_au": float(pred[idx]),
                "ml_predicted_distance_km": pred_km,
                "ml_minus_cad_km": pred_km - cad_km,
                "ml_global_interpolated_distance_km": interp_global_km,
                "ml_global_interpolated_minus_cad_km": interp_global_km - cad_km,
                "ml_interpolated_distance_km": interp_pred_km,
                "ml_interpolated_minus_cad_km": interp_pred_km - cad_km,
                "tensorflow_continuous_distance_km": tf_recon_km,
                "tensorflow_continuous_minus_cad_km": tf_recon_km - cad_km,
                "tensorflow_continuous_model": tf_recon["model"],
                "tensorflow_continuous_cv_rmse_km": float(tf_recon["cv_rmse_km"]),
                "tensorflow_continuous_points": float(tf_recon["points"]),
                "tensorflow_continuous_span_hours": float(tf_recon["span_hours"]),
                "tensorflow_continuous_ridge": float(tf_recon["ridge"]),
                "horizons_sample_minus_cad_km": horizons_km - cad_km,
                "conformal_lo_km": lo_km,
                "conformal_hi_km": hi_km,
                "conformal_interpolated_lo_km": interp_lo_km,
                "conformal_interpolated_hi_km": interp_hi_km,
                "cad_inside_conformal_band": bool(lo_km <= cad_km <= hi_km),
                "cad_inside_interpolated_conformal_band": bool(interp_lo_km <= cad_km <= interp_hi_km),
                "anchor_interpolation_degree": interp_degree,
                "anchor_interpolation_span_hours": interp_span_hours,
                "v_rel_km_s": ca.v_rel_km_s,
                "v_inf_km_s": ca.v_inf_km_s,
                "t_sigma": ca.t_sigma,
                "orbit_id": ca.orbit_id,
            }
        )
    return rows


def _write_anchor_tables(output_dir: Path, rows: list[dict[str, Any]]) -> list[str]:
    import csv

    if not rows:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    paths: list[str] = []

    csv_path = output_dir / "table_anchor_validation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    paths.append(str(csv_path))

    md_path = output_dir / "table_anchor_validation.md"
    md_cols = [
        "cad_date_tdb",
        "cad_distance_km",
        "horizons_sample_date_tdb",
        "sample_time_offset_hours",
        "horizons_sample_minus_cad_km",
        "horizons_interpolated_minus_cad_km",
        "ml_minus_cad_km",
        "ml_interpolated_minus_cad_km",
        "tensorflow_continuous_minus_cad_km",
        "cad_inside_conformal_band",
        "cad_inside_interpolated_conformal_band",
        "v_rel_km_s",
    ]
    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(md_cols) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(md_cols)) + " |\n")
        for row in rows:
            vals = []
            for col in md_cols:
                value = row[col]
                if isinstance(value, float):
                    vals.append(f"{value:.6g}")
                else:
                    vals.append(str(value))
            fh.write("| " + " | ".join(vals) + " |\n")
    paths.append(str(md_path))

    tex_path = output_dir / "table_anchor_validation.tex"
    with tex_path.open("w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{lrrrrrrrr}\n")
        fh.write("\\hline\n")
        fh.write("CAD epoch & CAD km & $\\Delta t$ h & H samp-CAD km & H interp-CAD km & ML samp-CAD km & ML interp-CAD km & TF cont-CAD km & $v_{rel}$ km/s\\\\\n")
        fh.write("\\hline\n")
        for row in rows:
            fh.write(
                f"{row['cad_date_tdb']} & "
                f"{row['cad_distance_km']:.0f} & "
                f"{row['sample_time_offset_hours']:.2f} & "
                f"{row['horizons_sample_minus_cad_km']:.0f} & "
                f"{row['horizons_interpolated_minus_cad_km']:.0f} & "
                f"{row['ml_minus_cad_km']:.0f} & "
                f"{row['ml_interpolated_minus_cad_km']:.0f} & "
                f"{row['tensorflow_continuous_minus_cad_km']:.0f} & "
                f"{(row['v_rel_km_s'] if row['v_rel_km_s'] is not None else float('nan')):.3f}\\\\\n"
            )
        fh.write("\\hline\n")
        fh.write("\\end{tabular}\n")
    paths.append(str(tex_path))
    return paths


def _write_publication_tables(
    output_dir: Path,
    meta: dict[str, Any],
    pred_log: Any,
    lo_log: Any,
    hi_log: Any,
    global_pred_log: Any,
    locality_score: Any,
    calib_mask: Any,
    val_mask: Any,
) -> list[str]:
    import csv
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    jd = np.asarray(meta["jd"], dtype=float)
    calendar = list(meta["calendar"])
    t_year = (jd - jd[0]) / 365.25636
    global_pred = 10.0 ** np.asarray(global_pred_log, dtype=float)
    pred = 10.0 ** np.asarray(pred_log, dtype=float)
    lo = 10.0 ** np.asarray(lo_log, dtype=float)
    hi = 10.0 ** np.asarray(hi_log, dtype=float)
    locality = np.asarray(locality_score, dtype=float)

    seconds_per_day = float(SECONDS_PER_DAY)
    au_d_to_km_s = AU_KM / seconds_per_day
    au_d2_to_mm_s2 = AU_M * 1.0e3 / (seconds_per_day * seconds_per_day)
    au2_d_to_gkm2_s = (AU_KM * AU_KM) / seconds_per_day / 1.0e9

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(str(path))

    surrogate_rows: list[dict[str, Any]] = []
    residual_km = (pred - np.asarray(meta["dist_au"], dtype=float)) * AU_KM
    for i in range(len(jd)):
        surrogate_rows.append(
            {
                "jd_tdb": float(jd[i]),
                "calendar_tdb": calendar[i],
                "years_from_start": float(t_year[i]),
                "is_training_sample": bool((not bool(calib_mask[i])) and (not bool(val_mask[i]))),
                "is_calibration_sample": bool(calib_mask[i]),
                "is_validation_sample": bool(val_mask[i]),
                "horizons_distance_au": float(meta["dist_au"][i]),
                "global_model_distance_au": float(global_pred[i]),
                "surrogate_distance_au": float(pred[i]),
                "conformal_lo_au": float(lo[i]),
                "conformal_hi_au": float(hi[i]),
                "residual_km": float(residual_km[i]),
                "locality_score": float(locality[i]),
                "gi_log10_abs": float(meta["gi_log"][i]),
                "oi_log10_abs": float(meta["oi_log"][i]),
            }
        )
    _write_csv(output_dir / "table_surrogate_timeseries.csv", surrogate_rows)

    geo_speed_km_s = np.asarray(meta["geo_speed_au_d"], dtype=float) * au_d_to_km_s
    range_rate_km_s = np.asarray(meta["geo_range_rate_au_d"], dtype=float) * au_d_to_km_s
    transverse_km_s = np.asarray(meta["geo_transverse_speed_au_d"], dtype=float) * au_d_to_km_s
    helio_speed_km_s = np.asarray(meta["helio_speed_au_d"], dtype=float) * au_d_to_km_s
    geo_accel_mm_s2 = np.asarray(meta["geo_accel_norm_au_d2"], dtype=float) * au_d2_to_mm_s2
    range_accel_mm_s2 = np.asarray(meta["geo_range_accel_au_d2"], dtype=float) * au_d2_to_mm_s2
    speed_slope_mm_s2 = np.asarray(meta["geo_speed_slope_au_d2"], dtype=float) * au_d2_to_mm_s2
    helio_accel_mm_s2 = np.asarray(meta["helio_accel_norm_au_d2"], dtype=float) * au_d2_to_mm_s2
    geo_h_gkm2_s = np.asarray(meta["geo_ang_mom_au2_d"], dtype=float) * au2_d_to_gkm2_s
    helio_h_gkm2_s = np.linalg.norm(np.asarray(meta["helio_h_vec_au2_d"], dtype=float), axis=1) * au2_d_to_gkm2_s
    helio_energy_mj_kg = np.asarray(meta["helio_specific_energy_m2_s2"], dtype=float) / 1.0e6
    helio_orbital_tilt_deg = np.degrees(np.asarray(meta["helio_orbital_tilt_rad"], dtype=float))
    geo_xy_mkm = np.asarray(meta["geo_pos_au"], dtype=float)[:, :2] * AU_KM / 1.0e6

    orbital_rows: list[dict[str, Any]] = []
    for i in range(len(jd)):
        orbital_rows.append(
            {
                "jd_tdb": float(jd[i]),
                "calendar_tdb": calendar[i],
                "years_from_start": float(t_year[i]),
                "geocentric_distance_au": float(meta["dist_au"][i]),
                "heliocentric_distance_au": float(meta["r_helio_au"][i]),
                "geocentric_speed_km_s": float(geo_speed_km_s[i]),
                "range_rate_km_s": float(range_rate_km_s[i]),
                "transverse_speed_km_s": float(transverse_km_s[i]),
                "heliocentric_speed_km_s": float(helio_speed_km_s[i]),
                "geocentric_acceleration_mm_s2": float(geo_accel_mm_s2[i]),
                "range_acceleration_mm_s2": float(range_accel_mm_s2[i]),
                "speed_slope_mm_s2": float(speed_slope_mm_s2[i]),
                "heliocentric_acceleration_mm_s2": float(helio_accel_mm_s2[i]),
                "geo_specific_angular_momentum_gkm2_s": float(geo_h_gkm2_s[i]),
                "helio_specific_angular_momentum_gkm2_s": float(helio_h_gkm2_s[i]),
                "heliocentric_orbital_tilt_deg": float(helio_orbital_tilt_deg[i]),
                "heliocentric_eccentricity_inst": float(meta["helio_eccentricity_inst"][i]),
                "helio_specific_energy_mj_kg": float(helio_energy_mj_kg[i]),
                "geocentric_x_million_km": float(geo_xy_mkm[i, 0]),
                "geocentric_y_million_km": float(geo_xy_mkm[i, 1]),
                "global_model_distance_au": float(global_pred[i]),
                "surrogate_distance_au": float(pred[i]),
                "conformal_lo_au": float(lo[i]),
                "conformal_hi_au": float(hi[i]),
                "locality_score": float(locality[i]),
            }
        )
    _write_csv(output_dir / "table_publication_orbital_physics.csv", orbital_rows)

    pdf = meta.get("pdf_arrays", {})

    def _pdf(name: str) -> Any:
        arr = pdf.get(name)
        if arr is None:
            return np.full(len(jd), np.nan, dtype=float)
        return np.asarray(arr, dtype=float)

    hypothesis_rows: list[dict[str, Any]] = []
    for i in range(len(jd)):
        hypothesis_rows.append(
            {
                "jd_tdb": float(jd[i]),
                "calendar_tdb": calendar[i],
                "years_from_start": float(t_year[i]),
                "orbital_tilt_rad": float(hypothesis.inputs.orbital_tilt_rad),
                "orbital_tilt_deg": float(hypothesis.inputs.orbital_tilt_deg),
                "gi_log10_abs": float(meta["gi_log"][i]),
                "oi_log10_abs": float(meta["oi_log"][i]),
                "jsuncritical_low": float(_pdf("jsuncritical_low")[i]),
                "jsuncritical_median": float(_pdf("jsuncritical_median")[i]),
                "jsuncritical_high": float(_pdf("jsuncritical_high")[i]),
                "time_norm_median": float(_pdf("time_norm_median")[i]),
                "time_cause": float(_pdf("time_cause")[i]),
                "time_slip_median": float(_pdf("time_slip_median")[i]),
                "lapse_factor_median": float(_pdf("lapse_factor_median")[i]),
                "trajectory_slip_median": float(_pdf("trajectory_slip_median")[i]),
                "trajectory_precession_median": float(_pdf("trajectory_precession_median")[i]),
                "neo_phasing": float(_pdf("neo_phasing")[i]),
                "gravity_neo_phasing": float(_pdf("gravity_neo_phasing")[i]),
                "bound_factor_median": float(_pdf("bound_factor_median")[i]),
                "sequence_1": float(_pdf("sequence_1")[i]),
                "sequence_2": float(_pdf("sequence_2")[i]),
                "sequence_3": float(_pdf("sequence_3")[i]),
                "sequence_4": float(_pdf("sequence_4")[i]),
                "sequence_5": float(_pdf("sequence_5")[i]),
                "trajectory_loss": float(_pdf("trajectory_loss")[i]),
                "seqcr": float(_pdf("seqcr")[i]),
                "likelihood_proxy": float(_pdf("likelihood_proxy")[i]),
                "new_eccentricity_proxy": float(_pdf("new_eccentricity_proxy")[i]),
                "new_sma_au_proxy": float(_pdf("new_sma_au_proxy")[i]),
                "scaled_jsuncritical": float(_pdf("scaled_jsuncritical")[i]),
                "scaled_time_norm": float(_pdf("scaled_time_norm")[i]),
                "scaled_neo_phasing": float(_pdf("scaled_neo_phasing")[i]),
                "locality_score": float(locality[i]),
            }
        )
    _write_csv(output_dir / "table_publication_hypothesis_parameters.csv", hypothesis_rows)
    return paths


def _write_tensorflow_gate_tables(
    output_dir: Path,
    numerical_diagnostics: dict[str, Any],
    anchor_rows: list[dict[str, Any]],
    meta: dict[str, Any],
    global_residual_full_log: Any,
) -> list[str]:
    import csv
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(str(path))

    gate_rows: list[dict[str, Any]] = []
    for source_key, gate_name, accepted_key, accepted_blend_key, ref_key, best_key in [
        (
            "global_residual_blend_selection",
            "global_residual_to_state_vector_baseline",
            "global_residual_gate_accepted",
            "global_residual_blend_strength",
            "global_residual_gate_reference_rmse_km",
            "global_residual_gate_best_rmse_km",
        ),
        (
            "local_blend_selection",
            "local_encounter_refinement_to_global_baseline",
            "local_gate_accepted",
            "local_blend_strength",
            "local_gate_reference_rmse_km",
            "local_gate_best_rmse_km",
        ),
    ]:
        rows = numerical_diagnostics.get(source_key, [])
        for row in rows if isinstance(rows, list) else []:
            gate_rows.append(
                {
                    "gate": gate_name,
                    "candidate_blend_strength": float(row.get("blend_strength", float("nan"))),
                    "candidate_rmse_km": float(row.get("rmse_km", float("nan"))),
                    "candidate_mae_km": float(row.get("mae_km", float("nan"))),
                    "center_combined_km_mean": float(row.get("center_combined_km_mean", float("nan"))),
                    "center_timing_hours_mean": float(row.get("center_timing_hours_mean", float("nan"))),
                    "center_depth_error_km_mean": float(row.get("center_depth_error_km_mean", float("nan"))),
                    "accepted_blend_strength": float(numerical_diagnostics.get(accepted_blend_key, 0.0)),
                    "gate_accepted": bool(numerical_diagnostics.get(accepted_key, False)),
                    "reference_rmse_km": float(numerical_diagnostics.get(ref_key, float("nan"))),
                    "best_candidate_rmse_km": float(numerical_diagnostics.get(best_key, float("nan"))),
                }
            )
    _write_csv(output_dir / "table_tensorflow_gate_diagnostics.csv", gate_rows)

    proposal_log = np.asarray(global_residual_full_log, dtype=float)
    jd = np.asarray(meta["jd"], dtype=float)
    anchor_synthesis_rows: list[dict[str, Any]] = []
    for row in anchor_rows:
        sample_jd = float(row.get("horizons_sample_jd_tdb", row.get("cad_jd_tdb", float("nan"))))
        idx = int(np.argmin(np.abs(jd - sample_jd)))
        proposal_km = float((10.0 ** proposal_log[idx]) * AU_KM)
        cad_km = float(row["cad_distance_km"])
        anchor_synthesis_rows.append(
            {
                "cad_date_tdb": row["cad_date_tdb"],
                "cad_distance_km": cad_km,
                "horizons_sample_date_tdb": row["horizons_sample_date_tdb"],
                "sample_time_offset_hours": float(row["sample_time_offset_hours"]),
                "horizons_sample_minus_cad_km": float(row["horizons_sample_minus_cad_km"]),
                "tensorflow_full_global_proposal_minus_cad_km": proposal_km - cad_km,
                "accepted_surrogate_minus_cad_km": float(row["ml_minus_cad_km"]),
                "tensorflow_continuous_reconstruction_minus_cad_km": float(row.get("tensorflow_continuous_minus_cad_km", float("nan"))),
                "tensorflow_continuous_model": row.get("tensorflow_continuous_model", ""),
                "tensorflow_continuous_cv_rmse_km": float(row.get("tensorflow_continuous_cv_rmse_km", float("nan"))),
                "global_gate_accepted": bool(numerical_diagnostics.get("global_residual_gate_accepted", False)),
                "local_gate_accepted": bool(numerical_diagnostics.get("local_gate_accepted", False)),
            }
        )
    _write_csv(output_dir / "table_tensorflow_anchor_synthesis.csv", anchor_synthesis_rows)
    return paths


def _sbdb_covariance_nominal_map(neo: NEOObject) -> dict[str, float]:
    cov = neo.covariance or {}
    out: dict[str, float] = {}
    for item in cov.get("elements", []) if isinstance(cov.get("elements"), list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("label") or item.get("title") or "")
        value = _to_float(item.get("value"))
        if name and value is not None:
            out[name] = float(value)

    e = neo.elements.eccentricity
    q = neo.elements.perihelion_au
    a = neo.elements.semi_major_axis_au
    mu_sun_au3_d2 = GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3)
    n_rad_d = math.sqrt(mu_sun_au3_d2 / max(a**3, 1e-300))
    epoch = neo.elements.epoch_jd
    ma = neo.elements.mean_anomaly_deg
    if "tp" not in out and epoch is not None and ma is not None and n_rad_d > 0.0:
        out["tp"] = float(epoch) - math.radians(float(ma)) / n_rad_d

    out.setdefault("e", e)
    out.setdefault("q", q)
    if neo.elements.node_deg is not None:
        out.setdefault("node", float(neo.elements.node_deg))
        out.setdefault("om", float(neo.elements.node_deg))
    if neo.elements.peri_arg_deg is not None:
        out.setdefault("peri", float(neo.elements.peri_arg_deg))
        out.setdefault("w", float(neo.elements.peri_arg_deg))
    out.setdefault("i", float(neo.elements.inclination_deg))
    if neo.physical.non_grav_a1_au_d2 is not None:
        out.setdefault("A1", float(neo.physical.non_grav_a1_au_d2))
    if neo.physical.non_grav_a2_au_d2 is not None:
        out.setdefault("A2", float(neo.physical.non_grav_a2_au_d2))
    if neo.physical.non_grav_a3_au_d2 is not None:
        out.setdefault("A3", float(neo.physical.non_grav_a3_au_d2))
    return out


def _solve_kepler_vectorized(mean_anomaly_rad: Any, eccentricity: Any) -> Any:
    import numpy as np

    m = (np.asarray(mean_anomaly_rad, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    e = np.asarray(eccentricity, dtype=float)
    ecc = np.clip(e, 0.0, 0.999999)
    guess = np.where(ecc < 0.8, m, np.pi * np.sign(np.where(m == 0.0, 1.0, m)))
    E = guess.astype(float, copy=True)
    for _ in range(16):
        f = E - ecc * np.sin(E) - m
        fp = 1.0 - ecc * np.cos(E)
        step = f / np.maximum(np.abs(fp), 1e-14) * np.sign(fp)
        E -= np.clip(step, -0.75, 0.75)
    return E


def _propagate_covariance_elements_to_position_au(samples: Any, labels: list[str], jd: float, nominal: dict[str, float]) -> Any:
    import numpy as np

    label_index = {label: i for i, label in enumerate(labels)}

    def col(name: str, fallback: float) -> Any:
        idx = label_index.get(name)
        if idx is None:
            return np.full(samples.shape[0], float(fallback), dtype=float)
        return np.asarray(samples[:, idx], dtype=float)

    e = np.clip(col("e", nominal["e"]), 1.0e-8, 0.985)
    q = np.maximum(col("q", nominal["q"]), 1.0e-8)
    tp = col("tp", nominal["tp"])
    node = np.deg2rad(col("node", nominal.get("node", nominal.get("om", 0.0))))
    peri = np.deg2rad(col("peri", nominal.get("peri", nominal.get("w", 0.0))))
    inc = np.deg2rad(col("i", nominal["i"]))
    a = q / np.maximum(1.0 - e, 1.0e-8)
    mu_sun_au3_d2 = GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3)
    n_rad_d = np.sqrt(mu_sun_au3_d2 / np.maximum(a**3, 1e-300))
    mean_anomaly = n_rad_d * (float(jd) - tp)
    E = _solve_kepler_vectorized(mean_anomaly, e)

    x_orb = a * (np.cos(E) - e)
    y_orb = a * np.sqrt(np.maximum(1.0 - e * e, 0.0)) * np.sin(E)

    cos_o = np.cos(node)
    sin_o = np.sin(node)
    cos_i = np.cos(inc)
    sin_i = np.sin(inc)
    cos_w = np.cos(peri)
    sin_w = np.sin(peri)

    x1 = cos_w * x_orb - sin_w * y_orb
    y1 = sin_w * x_orb + cos_w * y_orb
    x = cos_o * x1 - sin_o * cos_i * y1
    y = sin_o * x1 + cos_o * cos_i * y1
    z = sin_i * y1
    return np.column_stack([x, y, z])


def _covariance_clone_matrix(neo: NEOObject, sample_count: int, date_min: str, date_max: str) -> tuple[Any, list[str], dict[str, Any]]:
    import numpy as np

    cov = neo.covariance or {}
    labels = [str(label) for label in cov.get("labels", [])] if isinstance(cov.get("labels"), list) else []
    raw_matrix = cov.get("data")
    if not labels or raw_matrix is None:
        raise SourceError("SBDB covariance matrix is unavailable for this object")
    matrix = np.asarray(raw_matrix, dtype=float)
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] != len(labels):
        raise SourceError("SBDB covariance matrix shape does not match covariance labels")

    nominal_map = _sbdb_covariance_nominal_map(neo)
    required = ["e", "q", "tp", "i"]
    if not all(name in nominal_map for name in required):
        raise SourceError("SBDB covariance nominal elements are insufficient for clone propagation")
    if "node" not in nominal_map and "om" not in nominal_map:
        raise SourceError("SBDB covariance nominal node is missing")
    if "peri" not in nominal_map and "w" not in nominal_map:
        raise SourceError("SBDB covariance nominal perihelion argument is missing")

    nominal = np.asarray([float(nominal_map.get(label, 0.0)) for label in labels], dtype=float)
    sym = 0.5 * (matrix + matrix.T)
    eigval, eigvec = np.linalg.eigh(sym)
    min_eig = float(np.min(eigval))
    clipped = np.clip(eigval, 0.0, None)
    repaired = (eigvec * clipped) @ eigvec.T

    seed_material = f"{neo.designation}|{neo.elements.orbit_id}|{date_min}|{date_max}|{','.join(labels)}"
    seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16) % (2**32)
    rng = np.random.default_rng(seed)

    draws_needed = max(int(sample_count), 64)
    accepted: list[Any] = []
    attempts = 0
    while sum(len(chunk) for chunk in accepted) < draws_needed and attempts < 8:
        attempts += 1
        trial = rng.multivariate_normal(nominal, repaired, size=draws_needed)
        trial_map = {label: trial[:, i] for i, label in enumerate(labels)}
        e = trial_map.get("e", np.full(len(trial), nominal_map["e"]))
        q = trial_map.get("q", np.full(len(trial), nominal_map["q"]))
        finite = np.all(np.isfinite(trial), axis=1)
        physical = finite & (e > 0.0) & (e < 0.985) & (q > 0.0)
        if np.any(physical):
            accepted.append(trial[physical])

    if not accepted:
        raise SourceError("SBDB covariance sampling produced no physically admissible clones")
    clones = np.vstack(accepted)[:draws_needed]
    all_samples = np.vstack([nominal[None, :], clones])
    diagnostics = {
        "covariance_labels": labels,
        "covariance_epoch_jd": _to_float(cov.get("epoch")),
        "covariance_min_eigenvalue": min_eig,
        "covariance_condition_number": float(np.max(clipped) / max(np.min(clipped[clipped > 0.0]) if np.any(clipped > 0.0) else 1.0, 1e-300)),
        "covariance_clone_seed": float(seed),
        "covariance_requested_clones": float(sample_count),
        "covariance_accepted_clones": float(len(all_samples) - 1),
        "covariance_eigenvalue_clipped": bool(min_eig < 0.0),
    }
    return all_samples, labels, diagnostics


def _hypothesis_cascade_clone_score(samples: Any, labels: list[str], nominal: dict[str, float], positions_au: Any, gamma: float) -> Any:
    import numpy as np

    label_index = {label: i for i, label in enumerate(labels)}

    def col(name: str, fallback: float) -> Any:
        idx = label_index.get(name)
        if idx is None:
            return np.full(samples.shape[0], float(fallback), dtype=float)
        return np.asarray(samples[:, idx], dtype=float)

    e = np.clip(col("e", nominal["e"]), 1.0e-8, 0.985)
    q = np.maximum(col("q", nominal["q"]), 1.0e-8)
    orbital_tilt = np.maximum(np.radians(np.abs(col("i", nominal.get("i", 0.0)))), 1.0e-12)
    a_au = q / np.maximum(1.0 - e, 1.0e-8)
    r_m = np.linalg.norm(np.asarray(positions_au, dtype=float), axis=1) * AU_M
    a_m = a_au * AU_M
    speed_sq = GM_SUN_M3_S2 * np.maximum(2.0 / np.maximum(r_m, 1e-300) - 1.0 / np.maximum(a_m, 1e-300), 0.0)
    speed_m_s = np.sqrt(speed_sq)
    j_m2_s = np.sqrt(np.maximum(GM_SUN_M3_S2 * a_m * (1.0 - e * e), 0.0))
    energy = 0.5 * speed_sq - GM_SUN_M3_S2 / np.maximum(r_m, 1e-300)
    gi_n = gamma * j_m2_s / (1.0 + orbital_tilt * orbital_tilt)
    oi_n = (energy**4) * (j_m2_s**2) * (gamma**2) - 1.0
    cascade_first = 4.0 * (j_m2_s * j_m2_s) * (gamma * gamma) * (energy**3)
    a1 = np.abs(col("A1", nominal.get("A1", 0.0)))
    a2 = np.abs(col("A2", nominal.get("A2", 0.0)))
    nongrav = np.sqrt(a1 * a1 + a2 * a2)
    return (
        np.log10(1.0 + np.abs(gi_n))
        + np.log10(1.0 + np.abs(oi_n))
        + np.log10(1.0 + np.abs(cascade_first))
        + np.log10(1.0 + nongrav)
    )


def _write_uncertainty_propagation(
    output_dir: Path,
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    geo: HorizonsVectors,
    helio: HorizonsVectors,
    anchor_rows: list[dict[str, Any]],
    sample_count: int,
    numerical_diagnostics: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    import csv
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    table_paths: list[str] = []
    figure_paths: list[str] = []
    publication_assets: list[str] = []
    if not anchor_rows or int(sample_count) <= 0:
        numerical_diagnostics["covariance_uncertainty_status"] = "skipped-no-anchors-or-zero-samples"
        return table_paths, figure_paths, publication_assets

    try:
        samples, labels, cov_diag = _covariance_clone_matrix(neo, int(sample_count), str(anchor_rows[0]["cad_jd_tdb"]), str(anchor_rows[-1]["cad_jd_tdb"]))
    except SourceError as exc:
        numerical_diagnostics["covariance_uncertainty_status"] = f"skipped: {exc}"
        return table_paths, figure_paths, publication_assets

    numerical_diagnostics.update(cov_diag)
    nominal_map = _sbdb_covariance_nominal_map(neo)
    geo_jd = np.asarray(geo.jd_tdb, dtype=float)
    geo_state = np.asarray(geo.state_au_d, dtype=float)
    helio_state = np.asarray(helio.state_au_d, dtype=float)
    n = min(len(geo_jd), len(geo_state), len(helio_state))
    geo_jd = geo_jd[:n]
    earth_helio_au = helio_state[:n, :3] - geo_state[:n, :3]

    def earth_at(jd_value: float) -> Any:
        return np.asarray([np.interp(jd_value, geo_jd, earth_helio_au[:, dim]) for dim in range(3)], dtype=float)

    rows: list[dict[str, Any]] = []
    for row in anchor_rows:
        cad_jd = float(row["cad_jd_tdb"])
        cad_km = float(row["cad_distance_km"])
        positions = _propagate_covariance_elements_to_position_au(samples, labels, cad_jd, nominal_map)
        earth = earth_at(cad_jd)
        distance_km = np.linalg.norm(positions - earth[None, :], axis=1) * AU_KM
        nominal_distance = float(distance_km[0])
        clone_delta = distance_km[1:] - nominal_distance

        score = _hypothesis_cascade_clone_score(samples, labels, nominal_map, positions, hypothesis.inputs.gamma_ratio)[1:]
        score_med = float(np.median(score))
        score_mad = float(np.median(np.abs(score - score_med)))
        robust_scale = max(1.4826 * score_mad, float(np.std(score)), 1e-12)
        score_z = (score - score_med) / robust_scale
        z_var = float(np.var(score_z))
        beta = float(np.cov(clone_delta, score_z, bias=True)[0, 1] / max(z_var, 1e-12))
        hypothesis_delta = clone_delta + beta * score_z

        cov_centered = cad_km + clone_delta
        hyp_centered = cad_km + hypothesis_delta
        cov_q = np.quantile(cov_centered, [0.05, 0.16, 0.5, 0.84, 0.95])
        hyp_q = np.quantile(hyp_centered, [0.05, 0.16, 0.5, 0.84, 0.95])
        cov_width90 = float(cov_q[4] - cov_q[0])
        hyp_width90 = float(hyp_q[4] - hyp_q[0])
        rows.append(
            {
                "anchor_id": row["anchor_id"],
                "cad_date_tdb": row["cad_date_tdb"],
                "cad_jd_tdb": cad_jd,
                "cad_distance_km": cad_km,
                "nominal_two_body_distance_km": nominal_distance,
                "two_body_nominal_minus_cad_km": nominal_distance - cad_km,
                "covariance_p05_km": float(cov_q[0]),
                "covariance_p16_km": float(cov_q[1]),
                "covariance_p50_km": float(cov_q[2]),
                "covariance_p84_km": float(cov_q[3]),
                "covariance_p95_km": float(cov_q[4]),
                "covariance_width90_km": cov_width90,
                "gi_oi_cascade_p05_km": float(hyp_q[0]),
                "gi_oi_cascade_p16_km": float(hyp_q[1]),
                "gi_oi_cascade_p50_km": float(hyp_q[2]),
                "gi_oi_cascade_p84_km": float(hyp_q[3]),
                "gi_oi_cascade_p95_km": float(hyp_q[4]),
                "gi_oi_cascade_width90_km": hyp_width90,
                "cascade_uncertainty_inflation_ratio": hyp_width90 / max(cov_width90, 1e-12),
                "cascade_score_median": score_med,
                "cascade_score_mad": score_mad,
                "adaptive_cascade_beta_km_per_sigma": beta,
                "clone_count": int(len(clone_delta)),
            }
        )

    csv_path = output_dir / "table_covariance_gi_oi_cascade_uncertainty.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    table_paths.append(str(csv_path))

    widths = np.asarray([r["covariance_width90_km"] for r in rows], dtype=float)
    hyp_widths = np.asarray([r["gi_oi_cascade_width90_km"] for r in rows], dtype=float)
    betas = np.asarray([r["adaptive_cascade_beta_km_per_sigma"] for r in rows], dtype=float)
    infl = np.asarray([r["cascade_uncertainty_inflation_ratio"] for r in rows], dtype=float)
    numerical_diagnostics["covariance_uncertainty_status"] = "ok"
    numerical_diagnostics["covariance_width90_km_median"] = float(np.median(widths))
    numerical_diagnostics["gi_oi_cascade_width90_km_median"] = float(np.median(hyp_widths))
    numerical_diagnostics["gi_oi_cascade_inflation_ratio_median"] = float(np.median(infl))
    nearest = min(rows, key=lambda r: float(r["cad_distance_km"]))
    numerical_diagnostics["nearest_cad_covariance_width90_km"] = float(nearest["covariance_width90_km"])
    numerical_diagnostics["nearest_cad_gi_oi_cascade_width90_km"] = float(nearest["gi_oi_cascade_width90_km"])
    numerical_diagnostics["nearest_cad_adaptive_cascade_beta_km_per_sigma"] = float(nearest["adaptive_cascade_beta_km_per_sigma"])

    import matplotlib.pyplot as plt

    x = np.arange(len(rows))
    labels_short = [str(r["cad_date_tdb"]).split()[0] for r in rows]

    def _save(fig: Any, stem: str, dpi: int = 230) -> None:
        for suffix in ["png", "svg", "pdf"]:
            path = output_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=dpi if suffix == "png" else None, bbox_inches="tight")
            figure_paths.append(str(path))
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.8, 6.6))
    ax.fill_between(x, [r["covariance_p05_km"] for r in rows], [r["covariance_p95_km"] for r in rows], color="#2a9d8f", alpha=0.20, label="SBDB covariance 5-95%")
    ax.plot(x, [r["covariance_p50_km"] for r in rows], color="#1b6f68", lw=1.8, label="SBDB covariance median")
    ax.fill_between(x, [r["gi_oi_cascade_p05_km"] for r in rows], [r["gi_oi_cascade_p95_km"] for r in rows], color="#d1495b", alpha=0.18, label="GI_N/OI_N cascade-adjusted 5-95%")
    ax.plot(x, [r["gi_oi_cascade_p50_km"] for r in rows], color="#9d1f33", lw=1.5, label="GI_N/OI_N cascade-adjusted median")
    ax.scatter(x, [r["cad_distance_km"] for r in rows], s=34, color="#1d3557", edgecolor="white", linewidth=0.6, label="CAD anchor")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Geocentric distance at CAD epoch (km)")
    ax.set_title("Covariance Propagation and GI_N/OI_N Cascade Uncertainty at CAD Anchors")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _save(fig, "fig_covariance_gi_oi_cascade_anchor_bands")

    fig, ax1 = plt.subplots(figsize=(12.8, 6.2))
    ax1.plot(x, widths, marker="o", color="#2a9d8f", lw=1.8, label="SBDB covariance 90% width")
    ax1.plot(x, hyp_widths, marker="s", color="#d1495b", lw=1.6, label="GI_N/OI_N cascade-adjusted 90% width")
    ax1.set_yscale("log")
    ax1.set_ylabel("90% interval width (km)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_short, rotation=35, ha="right", fontsize=8)
    ax1.grid(True, which="both", alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(x, infl, color="#6a4c93", lw=1.2, alpha=0.85, label="cascade inflation ratio")
    ax2.plot(x, np.abs(betas), color="#f4a261", lw=1.2, alpha=0.85, label="|adaptive beta|")
    ax2.set_ylabel("Cascade coupling diagnostics")
    lines, names = ax1.get_legend_handles_labels()
    lines2, names2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, names + names2, loc="best", fontsize=8)
    ax1.set_title("Adaptive Hypothesis Coupling in the Dynamical Uncertainty Field")
    _save(fig, "fig_covariance_gi_oi_cascade_diagnostics")

    caption_path = output_dir / "covariance_uncertainty_captions.md"
    caption_path.write_text(
        "\n\n".join(
            [
                "# Covariance and GI_N/OI_N Cascade Uncertainty Figures",
                "Figure: Covariance Propagation and GI_N/OI_N Cascade Uncertainty at CAD Anchors. SBDB covariance clones are propagated in the native element basis to each CAD epoch, centered on the authoritative CAD range, and compared with an adaptive GI_N/OI_N/cascade adjustment estimated from clone-level score-distance covariance.",
                "Figure: Adaptive Hypothesis Coupling in the Dynamical Uncertainty Field. The plot reports the ordinary covariance interval width, the GI_N/OI_N cascade-adjusted interval width, and the inferred robust coupling between the hypothesis score and clone distance perturbations.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    publication_assets.append(str(caption_path))
    return table_paths, figure_paths, publication_assets


def _parse_vector_weights(text: str) -> tuple[float, float, float]:
    parts = [part.strip() for part in str(text).replace(";", ",").split(",") if part.strip()]
    if len(parts) != 3:
        raise SourceError("cascade vector weights must be three comma-separated values: velocity,radial,normal")
    try:
        weights = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise SourceError("cascade vector weights must be numeric") from exc
    return weights  # type: ignore[return-value]


def _interp_vector(jd_grid: Any, values: Any, jd_value: float) -> Any:
    import numpy as np

    jd = np.asarray(jd_grid, dtype=float)
    arr = np.asarray(values, dtype=float)
    x = float(jd_value)
    if len(jd) == 0:
        return np.zeros(arr.shape[1] if arr.ndim == 2 else 3, dtype=float)
    if len(jd) == 1 or x <= float(jd[0]):
        return np.asarray(arr[0], dtype=float)
    if x >= float(jd[-1]):
        return np.asarray(arr[-1], dtype=float)
    idx = int(np.searchsorted(jd, x, side="right") - 1)
    idx = max(0, min(idx, len(jd) - 2))
    span = float(jd[idx + 1] - jd[idx])
    if abs(span) <= 1.0e-300:
        return np.asarray(arr[idx], dtype=float)
    frac = (x - float(jd[idx])) / span
    return np.asarray(arr[idx] + frac * (arr[idx + 1] - arr[idx]), dtype=float)


def _make_vector_interpolator(jd_grid: Any, values: Any) -> Any:
    import numpy as np

    jd = np.asarray(jd_grid, dtype=float)
    arr = np.asarray(values, dtype=float)
    n = int(len(jd))
    if n == 0:
        width = arr.shape[1] if arr.ndim == 2 else 3

        def empty_interp(_: float) -> Any:
            return np.zeros(width, dtype=float)

        return empty_interp
    if n == 1:

        def single_interp(_: float) -> Any:
            return np.asarray(arr[0], dtype=float)

        return single_interp

    last_idx = 0

    def interp(jd_value: float) -> Any:
        nonlocal last_idx
        x = float(jd_value)
        if x <= float(jd[0]):
            last_idx = 0
            return np.asarray(arr[0], dtype=float)
        if x >= float(jd[-1]):
            last_idx = n - 2
            return np.asarray(arr[-1], dtype=float)
        if x < float(jd[last_idx]):
            while last_idx > 0 and x < float(jd[last_idx]):
                last_idx -= 1
        else:
            while last_idx < n - 2 and x > float(jd[last_idx + 1]):
                last_idx += 1
        span = float(jd[last_idx + 1] - jd[last_idx])
        if abs(span) <= 1.0e-300:
            return np.asarray(arr[last_idx], dtype=float)
        frac = (x - float(jd[last_idx])) / span
        return np.asarray(arr[last_idx] + frac * (arr[last_idx + 1] - arr[last_idx]), dtype=float)

    return interp


def _interp_state_on_grid(source: HorizonsVectors, jd_grid: Any) -> Any:
    import numpy as np

    jd = np.asarray(jd_grid, dtype=float)
    source_jd = np.asarray(source.jd_tdb, dtype=float)
    source_state = np.asarray(source.state_au_d, dtype=float)
    return np.column_stack([np.interp(jd, source_jd, source_state[:, dim]) for dim in range(6)])


def _cascade_direction(r_au: Any, v_au_d: Any, weights: tuple[float, float, float]) -> Any:
    import numpy as np

    r = np.asarray(r_au, dtype=float)
    v = np.asarray(v_au_d, dtype=float)
    rhat = r / max(float(np.linalg.norm(r)), 1e-300)
    vhat = v / max(float(np.linalg.norm(v)), 1e-300)
    nhat = np.cross(r, v)
    nhat = nhat / max(float(np.linalg.norm(nhat)), 1e-300)
    direction = weights[0] * vhat + weights[1] * rhat + weights[2] * nhat
    return direction / max(float(np.linalg.norm(direction)), 1e-300)


def _cascade_acceleration_au_d2(
    r_au: Any,
    v_au_d: Any,
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    weights: tuple[float, float, float],
    cascade_accel_au_d2: float | None,
) -> Any:
    import numpy as np

    r = np.asarray(r_au, dtype=float)
    v = np.asarray(v_au_d, dtype=float)
    sourced_scale = math.hypot(
        math.hypot(neo.physical.non_grav_a1_au_d2 or 0.0, neo.physical.non_grav_a2_au_d2 or 0.0),
        neo.physical.non_grav_a3_au_d2 or 0.0,
    )
    scale = float(cascade_accel_au_d2) if cascade_accel_au_d2 is not None else sourced_scale
    if not math.isfinite(scale) or scale <= 0.0:
        return np.zeros(3, dtype=float)
    direction = _cascade_direction(r, v, weights)

    v_m_s = float(np.linalg.norm(v)) * AU_M / SECONDS_PER_DAY
    r_m = max(float(np.linalg.norm(r)) * AU_M, 1e-300)
    j_m2_s = float(np.linalg.norm(np.cross(r, v))) * (AU_M * AU_M) / SECONDS_PER_DAY
    gamma = hypothesis.inputs.gamma_ratio
    orbital_tilt = _orbital_tilt_from_state_rad(r, v)
    energy = 0.5 * v_m_s * v_m_s - GM_SUN_M3_S2 / r_m
    gi_n = gamma * j_m2_s / (1.0 + orbital_tilt * orbital_tilt)
    oi_n = (energy**4) * (j_m2_s**2) * (gamma**2) - 1.0
    cascade_first = 4.0 * (j_m2_s * j_m2_s) * (gamma * gamma) * (energy**3)
    score = (
        math.log1p(abs(gi_n))
        + math.log1p(abs(oi_n))
        + math.log1p(abs(cascade_first))
    )
    reference = max(
        math.log1p(abs(hypothesis.gi_n_raw))
        + math.log1p(abs(hypothesis.oi_n_raw))
        + math.log1p(abs(hypothesis.oi_cascade[0] if hypothesis.oi_cascade else 0.0)),
        1e-300,
    )
    modulation = math.tanh(score / reference)
    return direction * scale * modulation


def _phase_warp_displacement_au(
    acceleration_au_d2: Any,
    dt_days: float,
    hypothesis: HypothesisTerms,
    phase_warp_gain: float,
) -> Any:
    import numpy as np

    if phase_warp_gain <= 0.0:
        return np.zeros(3, dtype=float)
    phasing = abs(hypothesis.scaled_terms.get("neo_phasing", 0.0)) + abs(hypothesis.scaled_terms.get("gravity_neo_phasing", 0.0))
    gate = math.tanh(math.log1p(phasing))
    return 0.5 * np.asarray(acceleration_au_d2, dtype=float) * (float(dt_days) ** 2) * gate * float(phase_warp_gain)


def _phase_modulated_acceleration_au_d2(acceleration_au_d2: Any, hypothesis: HypothesisTerms, phase_warp_gain: float) -> Any:
    import numpy as np

    if phase_warp_gain <= 0.0:
        return np.zeros(3, dtype=float)
    phasing = abs(hypothesis.scaled_terms.get("neo_phasing", 0.0)) + abs(hypothesis.scaled_terms.get("gravity_neo_phasing", 0.0))
    gate = math.tanh(math.log1p(phasing))
    return np.asarray(acceleration_au_d2, dtype=float) * gate * float(phase_warp_gain)


def _solar_relativistic_correction_au_d2(r_rel_au: Any, v_rel_au_d: Any, mu_au3_d2: float) -> Any:
    import numpy as np

    r = np.asarray(r_rel_au, dtype=float)
    v = np.asarray(v_rel_au_d, dtype=float)
    r_norm = max(float(np.linalg.norm(r)), 1e-300)
    v2 = float(np.dot(v, v))
    rv = float(np.dot(r, v))
    c_au_d = C_M_S * SECONDS_PER_DAY / AU_M
    factor = float(mu_au3_d2) / ((c_au_d * c_au_d) * (r_norm**3))
    return factor * ((4.0 * float(mu_au3_d2) / r_norm - v2) * r + 4.0 * rv * v)


def _point_mass_object_position_jacobian_au_d2(relative_body_minus_object_au: Any, mu_au3_d2: float) -> Any:
    """Derivative of ``mu * (body-object) / |body-object|^3`` by object position."""
    import numpy as np

    rel = np.asarray(relative_body_minus_object_au, dtype=float)
    radius = max(float(np.linalg.norm(rel)), 1.0e-300)
    identity = np.eye(3, dtype=float)
    return float(mu_au3_d2) * (-identity / radius**3 + 3.0 * np.outer(rel, rel) / radius**5)


def _earth_j2_acceleration_and_jacobian_au_d2(object_minus_earth_ecliptic_au: Any) -> tuple[Any, Any]:
    """Earth J2 acceleration and analytic position Jacobian in J2000 ecliptic axes."""
    import numpy as np

    rel_ecl = np.asarray(object_minus_earth_ecliptic_au, dtype=float)
    rel_eq = np.asarray(_ecliptic_to_equatorial(rel_ecl), dtype=float)
    x, y, z = [float(value) for value in rel_eq]
    radius2 = max(x * x + y * y + z * z, 1.0e-30)
    q = z * z / radius2
    coefficient = (
        1.5
        * EARTH_J2
        * (GM_EARTH_M3_S2 * SECONDS_PER_DAY * SECONDS_PER_DAY / (AU_M**3))
        * EARTH_EQUATORIAL_RADIUS_AU**2
    )
    scale = coefficient * radius2 ** (-2.5)
    a_term = 5.0 * q - 1.0
    b_term = 5.0 * q - 3.0
    base = np.asarray([x * a_term, y * a_term, z * b_term], dtype=float)
    acceleration_eq = scale * base

    dq = np.asarray(
        [
            -2.0 * x * z * z / (radius2 * radius2),
            -2.0 * y * z * z / (radius2 * radius2),
            2.0 * z / radius2 - 2.0 * z * z * z / (radius2 * radius2),
        ],
        dtype=float,
    )
    dbase = np.asarray(
        [
            [a_term + 5.0 * x * dq[0], 5.0 * x * dq[1], 5.0 * x * dq[2]],
            [5.0 * y * dq[0], a_term + 5.0 * y * dq[1], 5.0 * y * dq[2]],
            [5.0 * z * dq[0], 5.0 * z * dq[1], b_term + 5.0 * z * dq[2]],
        ],
        dtype=float,
    )
    coordinates = np.asarray([x, y, z], dtype=float)
    dscale = -5.0 * scale * coordinates / radius2
    jacobian_eq = np.outer(base, dscale) + scale * dbase

    rotation = np.asarray(
        [
            _equatorial_to_ecliptic([1.0, 0.0, 0.0]),
            _equatorial_to_ecliptic([0.0, 1.0, 0.0]),
            _equatorial_to_ecliptic([0.0, 0.0, 1.0]),
        ],
        dtype=float,
    ).T
    return rotation @ acceleration_eq, rotation @ jacobian_eq @ rotation.T


def _earth_hyperbolic_asymptote_b_vector(
    relative_position_km: Any,
    relative_velocity_km_s: Any,
) -> tuple[Any, Any, float, float]:
    """Return incoming asymptote direction, B vector, v-infinity, and eccentricity."""
    import numpy as np

    position = np.asarray(relative_position_km, dtype=float)
    velocity = np.asarray(relative_velocity_km_s, dtype=float)
    radius_km = max(float(np.linalg.norm(position)), 1.0e-300)
    speed2_km2_s2 = float(np.dot(velocity, velocity))
    earth_mu_km3_s2 = GM_EARTH_M3_S2 / 1.0e9
    specific_energy = 0.5 * speed2_km2_s2 - earth_mu_km3_s2 / radius_km
    angular_momentum = np.cross(position, velocity)
    h_norm = max(float(np.linalg.norm(angular_momentum)), 1.0e-300)
    eccentricity_vector = (
        np.cross(velocity, angular_momentum) / earth_mu_km3_s2
        - position / radius_km
    )
    eccentricity = float(np.linalg.norm(eccentricity_vector))
    if specific_energy <= 0.0 or eccentricity <= 1.0 + 1.0e-8:
        raise SourceError(
            "state is not on a resolved incoming Earth-centered hyperbola"
        )
    p_axis = eccentricity_vector / eccentricity
    h_axis = angular_momentum / h_norm
    q_axis = np.cross(h_axis, p_axis)
    q_axis = q_axis / max(float(np.linalg.norm(q_axis)), 1.0e-300)
    incoming_true_anomaly = -math.acos(
        max(-1.0, min(1.0, -1.0 / eccentricity))
    )
    incoming_velocity_direction = (
        -math.sin(incoming_true_anomaly) * p_axis
        + (eccentricity + math.cos(incoming_true_anomaly)) * q_axis
    )
    incoming_velocity_direction = incoming_velocity_direction / max(
        float(np.linalg.norm(incoming_velocity_direction)),
        1.0e-300,
    )
    v_infinity_km_s = math.sqrt(2.0 * specific_energy)
    b_vector_km = (
        np.cross(incoming_velocity_direction, angular_momentum)
        / v_infinity_km_s
    )
    return (
        incoming_velocity_direction,
        b_vector_km,
        float(v_infinity_km_s),
        eccentricity,
    )


def _solar_relativistic_jacobian_au_d2(r_rel_au: Any, v_rel_au_d: Any, mu_au3_d2: float) -> tuple[Any, Any]:
    """Analytic position and velocity partials of the solar 1PN correction."""
    import numpy as np

    r = np.asarray(r_rel_au, dtype=float)
    v = np.asarray(v_rel_au_d, dtype=float)
    radius = max(float(np.linalg.norm(r)), 1.0e-300)
    identity = np.eye(3, dtype=float)
    mu = float(mu_au3_d2)
    c_au_d = C_M_S * SECONDS_PER_DAY / AU_M
    scale = mu / (c_au_d * c_au_d)
    inv_r3 = radius**-3
    v2 = float(np.dot(v, v))
    rv = float(np.dot(r, v))
    scalar = 4.0 * mu / radius - v2
    vector = scalar * r + 4.0 * rv * v
    grad_inv_r3 = -3.0 * r / radius**5
    grad_scalar_r = -4.0 * mu * r / radius**3
    dvector_dr = scalar * identity + np.outer(r, grad_scalar_r) + 4.0 * np.outer(v, v)
    dvector_dv = -2.0 * np.outer(r, v) + 4.0 * np.outer(v, r) + 4.0 * rv * identity
    jac_r = scale * (np.outer(vector, grad_inv_r3) + inv_r3 * dvector_dr)
    jac_v = scale * inv_r3 * dvector_dv
    return jac_r, jac_v


def _nongrav_radial_law(radius_au: float, physical: PhysicalParameters) -> tuple[float, float]:
    """Return the SBDB Marsden-style radial law and its radius derivative."""
    radius = max(float(radius_au), 1.0e-12)
    alpha = float(physical.non_grav_alpha if physical.non_grav_alpha is not None else 1.0)
    exponent_k = float(physical.non_grav_k if physical.non_grav_k is not None else 0.0)
    exponent_m = float(physical.non_grav_m if physical.non_grav_m is not None else 2.0)
    exponent_n = float(physical.non_grav_n if physical.non_grav_n is not None else 5.093)
    r0 = max(float(physical.non_grav_r0_au if physical.non_grav_r0_au is not None else 1.0), 1.0e-12)
    x = radius / r0
    bracket = 1.0 + x**exponent_n
    value = alpha * x ** (-exponent_m) * bracket ** (-exponent_k)
    logarithmic_derivative = -exponent_m / radius
    if exponent_k != 0.0 and exponent_n != 0.0:
        logarithmic_derivative -= exponent_k * exponent_n * x**exponent_n / (radius * bracket)
    return float(value), float(value * logarithmic_derivative)


def _standard_nongrav_parameter_partials_au_d2(
    r_rel_au: Any,
    v_rel_au_d: Any,
    neo: NEOObject,
) -> Any:
    """Return d(acceleration)/d(A1,A2,A3) for the active SBDB law."""
    import numpy as np

    r = np.asarray(r_rel_au, dtype=float)
    v = np.asarray(v_rel_au_d, dtype=float)
    radius = max(float(np.linalg.norm(r)), 1.0e-12)
    rhat = r / radius
    transverse = v - float(np.dot(v, rhat)) * rhat
    transverse_norm = max(float(np.linalg.norm(transverse)), 1.0e-12)
    that = transverse / transverse_norm
    normal = np.cross(rhat, that)
    normal = normal / max(float(np.linalg.norm(normal)), 1.0e-12)
    radial_law, _ = _nongrav_radial_law(radius, neo.physical)
    return radial_law * np.column_stack([rhat, that, normal])


def _standard_nongrav_acceleration_au_d2(r_rel_au: Any, v_rel_au_d: Any, neo: NEOObject) -> Any:
    import numpy as np

    a1 = neo.physical.non_grav_a1_au_d2
    a2 = neo.physical.non_grav_a2_au_d2
    a3 = neo.physical.non_grav_a3_au_d2
    if a1 is None and a2 is None and a3 is None:
        return np.zeros(3, dtype=float)
    parameter_partials = _standard_nongrav_parameter_partials_au_d2(r_rel_au, v_rel_au_d, neo)
    parameters = np.asarray([float(a1 or 0.0), float(a2 or 0.0), float(a3 or 0.0)], dtype=float)
    return parameter_partials @ parameters


def _standard_nongrav_jacobian_au_d2(r_rel_au: Any, v_rel_au_d: Any, neo: NEOObject) -> tuple[Any, Any]:
    """Analytic state partials of the SBDB A1/A2/A3 acceleration model."""
    import numpy as np

    a1 = float(neo.physical.non_grav_a1_au_d2 or 0.0)
    a2 = float(neo.physical.non_grav_a2_au_d2 or 0.0)
    a3 = float(neo.physical.non_grav_a3_au_d2 or 0.0)
    if a1 == 0.0 and a2 == 0.0 and a3 == 0.0:
        return np.zeros((3, 3), dtype=float), np.zeros((3, 3), dtype=float)

    r = np.asarray(r_rel_au, dtype=float)
    v = np.asarray(v_rel_au_d, dtype=float)
    radius = max(float(np.linalg.norm(r)), 1.0e-12)
    identity = np.eye(3, dtype=float)
    rhat = r / radius
    drhat_dr = (identity - np.outer(rhat, rhat)) / radius
    radial_speed = float(np.dot(v, rhat))
    transverse = v - radial_speed * rhat
    transverse_norm = max(float(np.linalg.norm(transverse)), 1.0e-12)
    that = transverse / transverse_norm
    dtransverse_dv = identity - np.outer(rhat, rhat)
    dtransverse_dr = -(np.outer(rhat, v) + radial_speed * identity) @ drhat_dr
    dthat_dtransverse = (identity - np.outer(that, that)) / transverse_norm
    dthat_dr = dthat_dtransverse @ dtransverse_dr
    dthat_dv = dthat_dtransverse @ dtransverse_dv

    def skew(vector: Any) -> Any:
        x, y, z = np.asarray(vector, dtype=float)
        return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)

    normal = np.cross(rhat, that)
    normal = normal / max(float(np.linalg.norm(normal)), 1.0e-12)
    dnormal_dr = -skew(that) @ drhat_dr + skew(rhat) @ dthat_dr
    dnormal_dv = skew(rhat) @ dthat_dv
    radial_law, radial_law_derivative = _nongrav_radial_law(radius, neo.physical)
    direction = a1 * rhat + a2 * that + a3 * normal
    grad_radial_law = radial_law_derivative * rhat
    jac_r = np.outer(direction, grad_radial_law) + radial_law * (
        a1 * drhat_dr + a2 * dthat_dr + a3 * dnormal_dr
    )
    jac_v = radial_law * (a2 * dthat_dv + a3 * dnormal_dv)
    return jac_r, jac_v


def _parse_nbody_bodies(text: str) -> list[str]:
    if str(text).strip().lower() in {"none", "off", "0"}:
        return []
    bodies = [part.strip().lower() for part in str(text).replace(";", ",").split(",") if part.strip()]
    unknown = [body for body in bodies if body not in PLANETARY_PERTURBERS]
    if unknown:
        allowed = ", ".join(sorted(PLANETARY_PERTURBERS))
        raise SourceError(f"unknown N-body perturber(s): {', '.join(unknown)}; allowed: {allowed}")
    deduped: list[str] = []
    for body in bodies:
        if body not in deduped:
            deduped.append(body)
    return deduped


def _parse_dynamics_frame(text: str) -> str:
    frame = str(text).strip().lower()
    if frame not in {"barycentric", "heliocentric"}:
        raise SourceError("dynamics frame must be 'barycentric' or 'heliocentric'")
    return frame


def _audit_state_conventions(
    frame: str,
    jd_tdb: Any,
    state_au_d: Any,
    *,
    observer_au: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail fast on incompatible state origins, frames, epochs, or units."""
    import numpy as np

    parsed_frame = _parse_dynamics_frame(frame)
    jd = np.asarray(jd_tdb, dtype=float)
    state = np.asarray(state_au_d, dtype=float)
    failures: list[str] = []
    if jd.ndim != 1 or len(jd) == 0 or not np.all(np.isfinite(jd)):
        failures.append("jd_tdb must be a finite non-empty vector")
    elif len(jd) >= 2 and not np.all(np.diff(jd) > 0.0):
        failures.append("jd_tdb must be strictly increasing")
    if state.shape != (len(jd), 6) or not np.all(np.isfinite(state)):
        failures.append("state must be finite Nx6")
    else:
        position_norm = np.linalg.norm(state[:, :3], axis=1)
        velocity_norm = np.linalg.norm(state[:, 3:], axis=1)
        if float(np.max(position_norm)) > 100.0:
            failures.append("position norm exceeds 100 au; possible unit/origin error")
        if float(np.max(velocity_norm)) > 1.0:
            failures.append("velocity norm exceeds 1 au/day; possible day/second error")
    if observer_au is not None:
        observer = np.asarray(observer_au, dtype=float)
        if observer.shape != (len(jd), 3) or not np.all(np.isfinite(observer)):
            failures.append("observer state must be finite Nx3 on the state epoch grid")
        elif float(np.max(np.linalg.norm(observer, axis=1))) > 100.0:
            failures.append("observer norm exceeds 100 au; possible origin/unit error")

    meta = metadata or {}

    def normalized_values(key: str, fallback: str) -> set[str]:
        raw = meta.get(key, fallback)
        if isinstance(raw, np.ndarray):
            values = raw.tolist()
        elif isinstance(raw, (list, tuple, set)):
            values = list(raw)
        else:
            values = [raw]
        return {str(value).strip().lower() for value in values if str(value).strip()}

    expected_origin = {"ssb", "solar_system_barycenter", "inferred_from_dynamics_frame"} if parsed_frame == "barycentric" else {
        "sun",
        "heliocentric",
        "inferred_from_dynamics_frame",
    }
    origins = normalized_values("state_origin", "inferred_from_dynamics_frame")
    state_frames = normalized_values("state_frame", "j2000_ecliptic")
    time_scales = normalized_values("time_scale", "tdb")
    position_units = normalized_values("position_unit", "au")
    velocity_units = normalized_values("velocity_unit", "au/day")
    ra_dec_frames = normalized_values("ra_dec_frame", "icrf")
    if not origins.issubset(expected_origin):
        failures.append(f"state origin {sorted(origins)} is incompatible with {parsed_frame}")
    if not state_frames.issubset({"j2000_ecliptic", "ecliptic_j2000", "icrf_ecliptic"}):
        failures.append(f"unsupported state frame: {sorted(state_frames)}")
    if time_scales != {"tdb"}:
        failures.append(f"state epochs must be TDB, got {sorted(time_scales)}")
    if position_units != {"au"}:
        failures.append(f"state positions must be au, got {sorted(position_units)}")
    if velocity_units not in ({"au/day"}, {"au_d"}, {"au_per_day"}):
        failures.append(f"state velocities must be au/day, got {sorted(velocity_units)}")
    if not ra_dec_frames.issubset({"icrf", "j2000", "icrs"}):
        failures.append(f"RA/Dec frame must be ICRF/J2000, got {sorted(ra_dec_frames)}")
    if failures:
        raise SourceError("state convention audit failed: " + "; ".join(failures))
    return {
        "state_convention_status": "accepted",
        "state_origin": "SSB" if parsed_frame == "barycentric" else "SUN",
        "state_frame": "J2000_ecliptic",
        "state_time_scale": "TDB",
        "state_position_unit": "au",
        "state_velocity_unit": "au/day",
        "state_ra_dec_frame": "ICRF",
        "state_retarded_epoch_contract": "observation_receive_TDB_object_emit_TDB_iterated_light_time",
    }


def _parse_integrator_method(text: str) -> str:
    method = str(text).strip().upper()
    if method in {"RK4", "DOP853"}:
        return method
    raise SourceError("integrator method must be 'DOP853' or 'RK4'")


def _parse_forecast_tier(text: str) -> str:
    tier = str(text or "auto").strip().upper()
    aliases = {
        "AUTO": "AUTO",
        "A": "A",
        "TIER_A": "A",
        "RECONSTRUCTION": "A",
        "B": "B",
        "TIER_B": "B",
        "HORIZONS": "B",
        "HORIZONS_PRE_CUTOFF": "B",
        "C": "C",
        "TIER_C": "C",
        "ASTROMETRY": "C",
        "ASTROMETRY_PRE_CUTOFF": "C",
    }
    if tier not in aliases:
        raise SourceError("forecast tier must be one of auto, A, B, or C")
    return aliases[tier]


def _slice_time_meta(meta: dict[str, Any], start_idx: int) -> dict[str, Any]:
    import numpy as np

    n = len(meta["jd"])
    out: dict[str, Any] = {}
    for key, value in meta.items():
        if key == "pdf_arrays" and isinstance(value, dict):
            nested: dict[str, Any] = {}
            for subkey, subvalue in value.items():
                arr = np.asarray(subvalue)
                nested[subkey] = arr[start_idx:] if arr.ndim > 0 and arr.shape[0] == n else subvalue
            out[key] = nested
            continue
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == n:
            out[key] = value[start_idx:]
        elif isinstance(value, list) and len(value) == n:
            out[key] = value[start_idx:]
        else:
            out[key] = value
    return out


def _forecast_origin_index(jd_grid: Any, cutoff_jd: float) -> int:
    import numpy as np

    jd = np.asarray(jd_grid, dtype=float)
    candidates = np.flatnonzero(jd <= float(cutoff_jd) + 1.0e-9)
    if len(candidates) == 0:
        raise SourceError("forecast cutoff must have at least one object-state sample at or before it")
    return int(candidates[-1])


def _los_unit_from_ra_dec(ra_deg: float, dec_deg: float) -> list[float]:
    ra = math.radians(float(ra_deg))
    dec = math.radians(float(dec_deg))
    cdec = math.cos(dec)
    equatorial = [cdec * math.cos(ra), cdec * math.sin(ra), math.sin(dec)]
    return _equatorial_to_ecliptic(equatorial)


def _equatorial_to_ecliptic(vector: Iterable[float]) -> list[float]:
    x, y, z = [float(value) for value in vector]
    ce = math.cos(J2000_OBLIQUITY_RAD)
    se = math.sin(J2000_OBLIQUITY_RAD)
    return [x, ce * y + se * z, -se * y + ce * z]


def _ecliptic_to_equatorial(vector: Iterable[float]) -> list[float]:
    x, y, z = [float(value) for value in vector]
    ce = math.cos(J2000_OBLIQUITY_RAD)
    se = math.sin(J2000_OBLIQUITY_RAD)
    return [x, ce * y - se * z, se * y + ce * z]


def _ra_dec_from_ecliptic_unit(vector: Iterable[float]) -> tuple[float, float]:
    x, y, z = _ecliptic_to_equatorial(vector)
    norm = max(math.sqrt(x * x + y * y + z * z), 1.0e-300)
    x /= norm
    y /= norm
    z = max(-1.0, min(1.0, z / norm))
    return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.asin(z))


def _safe_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _astrometric_catalog_floor_arcsec(astcat: str, obs_jd: float) -> float:
    catalog = str(astcat or "").strip().lower()
    if "gaia" in catalog or catalog.startswith(("gdr", "dr2", "dr3")):
        floor = 0.10
    elif any(token in catalog for token in ("ps1", "panstarrs", "pan-starrs", "atlas")):
        floor = 0.20
    elif any(token in catalog for token in ("ucac", "2mass", "sdss")):
        floor = 0.35
    elif any(token in catalog for token in ("usno", "gsc", "nomad")):
        floor = 0.80
    else:
        floor = 0.50
    if obs_jd < 2451545.0:
        floor = max(floor, 1.0)
    if obs_jd < 2440000.5:
        floor = max(floor, 2.0)
    return floor


def _astrometric_quality_floor_arcsec(row: dict[str, Any], obs_jd: float) -> tuple[float, list[str]]:
    floor = _astrometric_catalog_floor_arcsec(str(row.get("astcat") or row.get("catalog") or ""), obs_jd)
    reasons = ["catalog_date"]
    station = str(row.get("stn") or row.get("station") or "").strip()
    if not station:
        floor = max(floor, 1.0)
        reasons.append("missing_station")
    obs_type = str(row.get("mode") or row.get("obs_type") or row.get("type") or "").strip().lower()
    if obs_type and not any(token in obs_type for token in ("ccd", "c", "gaia", "space", "t")):
        floor = max(floor, 0.8)
        reasons.append("non_ccd_or_unknown_type")
    magnitude = _safe_optional_float(
        row.get("mag")
        or row.get("magnitude")
        or row.get("magpsf")
        or row.get("mag_ap")
    )
    if magnitude is not None and magnitude > 21.0:
        floor = max(floor, 0.6 + 0.15 * min(magnitude - 21.0, 4.0))
        reasons.append("faint_source")
    seeing = _safe_optional_float(row.get("seeing") or row.get("fwhm") or row.get("fwhm_arcsec"))
    if seeing is not None and seeing > 0.0:
        floor = max(floor, min(max(0.15 * seeing, 0.15), 1.5))
        reasons.append("seeing")
    return floor, reasons


def _mpc_style_sigma_arcsec(row: dict[str, Any], obs_jd: float) -> tuple[float, str]:
    """Return a conservative ADES/MPC-style scalar angular sigma.

    The preferred inputs are per-observation ADES RMS fields. When only archival
    precision or a legacy scalar sigma is available, catalog/date floors prevent
    unrealistically tiny weights from dominating the fit.
    """
    candidates: list[tuple[str, float]] = []
    for key in ("rms_ra_arcsec", "rms_dec_arcsec", "rmsra", "rmsdec", "sigma_arcsec"):
        value = _safe_optional_float(row.get(key))
        if value is not None and value > 0.0:
            candidates.append((key, value))
    for key in ("precision_ra_arcsec", "precision_dec_arcsec", "precra", "precdec"):
        value = _safe_optional_float(row.get(key))
        if value is not None and value > 0.0:
            candidates.append((key, value))
    reported = max((value for _, value in candidates), default=1.0)
    floor, floor_reasons = _astrometric_quality_floor_arcsec(row, obs_jd)
    sigma = max(float(reported), floor, 0.05)
    source = "reported:" + ",".join(name for name, _ in candidates) if candidates else "fallback:catalog_date_floor"
    if sigma == floor and candidates:
        source += "+" + "+".join(floor_reasons)
    elif not candidates:
        source += "+" + "+".join(floor_reasons)
    return sigma, source


def _mpc_axis_sigmas_arcsec(row: dict[str, Any], obs_jd: float) -> tuple[float, float, float, str]:
    """Return ADES-aware east/north sigmas and their correlation.

    ADES reports RA and Dec uncertainties separately. The scalar fallback remains
    available for legacy bundles, but new fits whiten the two tangent-plane
    residual components independently and preserve the reported correlation.
    """

    scalar, scalar_source = _mpc_style_sigma_arcsec(row, obs_jd)
    floor, _ = _astrometric_quality_floor_arcsec(row, obs_jd)

    def first_positive(keys: tuple[str, ...]) -> float | None:
        for key in keys:
            value = _safe_optional_float(row.get(key))
            if value is not None and value > 0.0:
                return float(value)
        return None

    sigma_ra = first_positive(("rms_ra_arcsec", "rmsra", "rmsRA", "precision_ra_arcsec", "precra", "precRA"))
    sigma_dec = first_positive(("rms_dec_arcsec", "rmsdec", "rmsDec", "precision_dec_arcsec", "precdec", "precDec"))
    sigma_ra = max(float(sigma_ra if sigma_ra is not None else scalar), floor, 0.05)
    sigma_dec = max(float(sigma_dec if sigma_dec is not None else scalar), floor, 0.05)
    correlation = first_positive(("rms_corr", "rmscorr", "rmsCorr"))
    if correlation is None:
        raw_corr = _safe_optional_float(row.get("rms_corr") or row.get("rmscorr") or row.get("rmsCorr"))
        correlation = 0.0 if raw_corr is None else raw_corr
    correlation = max(-0.95, min(0.95, float(correlation)))
    return sigma_ra, sigma_dec, correlation, scalar_source


def _read_pre_cutoff_astrometry(
    path: Path,
    cutoff_jd: float,
    min_observations: int,
    start_jd: float | None = None,
) -> dict[str, Any]:
    import numpy as np

    path = Path(path).expanduser()
    if not path.exists():
        raise SourceError(f"Tier C requires an astrometry CSV; not found: {path}")
    jd: list[float] = []
    ra_deg: list[float] = []
    dec_deg: list[float] = []
    los: list[list[float]] = []
    observer: list[list[float]] = []
    observer_velocity: list[list[float]] = []
    observer_velocity_complete = True
    sigma_arcsec: list[float] = []
    sigma_ra_arcsec: list[float] = []
    sigma_dec_arcsec: list[float] = []
    sigma_correlation: list[float] = []
    sigma_source: list[str] = []
    station: list[str] = []
    obsid: list[str] = []
    astcat: list[str] = []
    observation_mode: list[str] = []
    magnitude: list[float] = []
    seeing_arcsec: list[float] = []
    observer_geometry: list[str] = []
    observer_kernel_set_sha256: list[str] = []
    state_origin: list[str] = []
    state_frame: list[str] = []
    time_scale: list[str] = []
    position_unit: list[str] = []
    velocity_unit: list[str] = []
    ra_dec_frame: list[str] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        required = {"ra_deg", "dec_deg", "observer_x_au", "observer_y_au", "observer_z_au"}
        convention_columns = {
            "state_origin",
            "state_frame",
            "time_scale",
            "position_unit",
            "velocity_unit",
            "ra_dec_frame",
        }
        state_metadata_explicit = convention_columns.issubset(fieldnames)
        missing = sorted(required.difference(fieldnames))
        if "jd_tdb" not in fieldnames and "date_tdb" not in fieldnames:
            missing.append("jd_tdb or date_tdb")
        if missing:
            raise SourceError(f"astrometry CSV is missing required column(s): {', '.join(missing)}")
        for row in reader:
            try:
                obs_jd = float(row["jd_tdb"]) if row.get("jd_tdb") else _iso_date_to_jd(str(row["date_tdb"]))
                if obs_jd > cutoff_jd:
                    continue
                if start_jd is not None and obs_jd < float(start_jd):
                    continue
                ra = float(row["ra_deg"])
                dec = float(row["dec_deg"])
                sigma, weight_source = _mpc_style_sigma_arcsec(row, obs_jd)
                sigma_ra, sigma_dec, sigma_corr, _ = _mpc_axis_sigmas_arcsec(row, obs_jd)
                jd.append(obs_jd)
                ra_deg.append(ra)
                dec_deg.append(dec)
                los.append(_los_unit_from_ra_dec(ra, dec))
                observer.append(
                    [
                        float(row["observer_x_au"]),
                        float(row["observer_y_au"]),
                        float(row["observer_z_au"]),
                    ]
                )
                if {"observer_vx_au_d", "observer_vy_au_d", "observer_vz_au_d"}.issubset(fieldnames):
                    try:
                        observer_velocity.append(
                            [
                                float(row["observer_vx_au_d"]),
                                float(row["observer_vy_au_d"]),
                                float(row["observer_vz_au_d"]),
                            ]
                        )
                    except (TypeError, ValueError):
                        observer_velocity_complete = False
                else:
                    observer_velocity_complete = False
                sigma_arcsec.append(sigma)
                sigma_ra_arcsec.append(sigma_ra)
                sigma_dec_arcsec.append(sigma_dec)
                sigma_correlation.append(sigma_corr)
                sigma_source.append(weight_source)
                station.append(str(row.get("stn") or row.get("station") or ""))
                obsid.append(str(row.get("obsid") or row.get("obs_id") or ""))
                astcat.append(str(row.get("astcat") or row.get("catalog") or ""))
                observation_mode.append(str(row.get("mode") or row.get("obs_type") or row.get("type") or ""))
                magnitude.append(
                    float(
                        _safe_optional_float(
                            row.get("mag") or row.get("magnitude") or row.get("magpsf") or row.get("mag_ap")
                        )
                        or float("nan")
                    )
                )
                seeing_arcsec.append(
                    float(_safe_optional_float(row.get("seeing") or row.get("fwhm") or row.get("fwhm_arcsec")) or float("nan"))
                )
                observer_geometry.append(str(row.get("observer_geometry") or "precomputed"))
                observer_kernel_set_sha256.append(
                    str(row.get("observer_kernel_set_sha256") or "")
                )
                state_origin.append(str(row.get("state_origin") or "inferred_from_dynamics_frame"))
                state_frame.append(str(row.get("state_frame") or "J2000_ecliptic"))
                time_scale.append(str(row.get("time_scale") or "TDB"))
                position_unit.append(str(row.get("position_unit") or "au"))
                velocity_unit.append(str(row.get("velocity_unit") or "au/day"))
                ra_dec_frame.append(str(row.get("ra_dec_frame") or "ICRF"))
            except (TypeError, ValueError) as exc:
                raise SourceError(f"bad astrometry row in {path}: {row}") from exc
    if len(jd) < int(min_observations):
        raise SourceError(
            f"Tier C needs at least {int(min_observations)} pre-cutoff astrometry rows; got {len(jd)}"
        )
    order = np.argsort(np.asarray(jd, dtype=float))
    jd_arr = np.asarray(jd, dtype=float)[order]
    observer_arr = np.asarray(observer, dtype=float)[order]
    if observer_velocity_complete and len(observer_velocity) == len(jd):
        observer_velocity_arr = np.asarray(observer_velocity, dtype=float)[order]
        observer_velocity_source = "csv_observer_velocity"
    elif len(jd_arr) >= 2:
        observer_velocity_arr = np.gradient(observer_arr, jd_arr, axis=0, edge_order=1)
        observer_velocity_source = "finite_difference_observer_positions"
    else:
        observer_velocity_arr = np.zeros_like(observer_arr)
        observer_velocity_source = "zero_single_observation_fallback"
    return {
        "path": str(path),
        "jd": jd_arr,
        "ra_deg": np.asarray(ra_deg, dtype=float)[order],
        "dec_deg": np.asarray(dec_deg, dtype=float)[order],
        "los": np.asarray(los, dtype=float)[order],
        "observer": observer_arr,
        "observer_velocity": observer_velocity_arr,
        "observer_velocity_source": observer_velocity_source,
        "state_metadata_explicit": bool(state_metadata_explicit),
        "sigma_arcsec": np.asarray(sigma_arcsec, dtype=float)[order],
        "sigma_ra_arcsec": np.asarray(sigma_ra_arcsec, dtype=float)[order],
        "sigma_dec_arcsec": np.asarray(sigma_dec_arcsec, dtype=float)[order],
        "sigma_correlation": np.asarray(sigma_correlation, dtype=float)[order],
        "sigma_source": np.asarray(sigma_source, dtype=object)[order],
        "station": np.asarray(station, dtype=object)[order],
        "obsid": np.asarray(obsid, dtype=object)[order],
        "astcat": np.asarray(astcat, dtype=object)[order],
        "observation_mode": np.asarray(observation_mode, dtype=object)[order],
        "magnitude": np.asarray(magnitude, dtype=float)[order],
        "seeing_arcsec": np.asarray(seeing_arcsec, dtype=float)[order],
        "observer_geometry": np.asarray(observer_geometry, dtype=object)[order],
        "observer_kernel_set_sha256": np.asarray(
            observer_kernel_set_sha256,
            dtype=object,
        )[order],
        "state_origin": np.asarray(state_origin, dtype=object)[order],
        "state_frame": np.asarray(state_frame, dtype=object)[order],
        "time_scale": np.asarray(time_scale, dtype=object)[order],
        "position_unit": np.asarray(position_unit, dtype=object)[order],
        "velocity_unit": np.asarray(velocity_unit, dtype=object)[order],
        "ra_dec_frame": np.asarray(ra_dec_frame, dtype=object)[order],
    }


def _read_pre_cutoff_radar(path: Path, cutoff_jd: float) -> list[dict[str, Any]]:
    """Read optional pre-cutoff radar range/range-rate observations for Tier C+."""
    rows: list[dict[str, Any]] = []
    radar_path = Path(path).expanduser()
    if not radar_path.exists():
        raise SourceError(f"Tier C+ radar CSV not found: {radar_path}")
    with radar_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for source_row in reader:
            try:
                jd_value = (
                    float(source_row["jd_tdb"])
                    if source_row.get("jd_tdb")
                    else _iso_date_to_jd(str(source_row["date_tdb"]))
                )
                if jd_value > float(cutoff_jd):
                    continue
                measurement_type = str(
                    source_row.get("measurement_type") or source_row.get("type") or ""
                ).strip().lower()
                if measurement_type in {"range", "range_km", "delay"}:
                    measurement_type = "range_km"
                    observed = _safe_optional_float(
                        source_row.get("value") or source_row.get("range_km")
                    )
                    sigma = _safe_optional_float(
                        source_row.get("sigma") or source_row.get("sigma_km")
                    )
                elif measurement_type in {
                    "doppler",
                    "range_rate",
                    "range_rate_km_s",
                    "doppler_km_s",
                }:
                    measurement_type = "range_rate_km_s"
                    observed = _safe_optional_float(
                        source_row.get("value") or source_row.get("range_rate_km_s")
                    )
                    sigma = _safe_optional_float(
                        source_row.get("sigma") or source_row.get("sigma_km_s")
                    )
                else:
                    continue
                if observed is None or sigma is None or sigma <= 0.0:
                    continue
                observer = [
                    float(source_row[f"observer_{axis}_au"])
                    for axis in ("x", "y", "z")
                ]
                observer_velocity = [
                    float(source_row.get(f"observer_v{axis}_au_d") or 0.0)
                    for axis in ("x", "y", "z")
                ]
            except (KeyError, TypeError, ValueError) as exc:
                raise SourceError(f"bad Tier C+ radar row in {radar_path}: {source_row}") from exc
            rows.append(
                {
                    "jd_tdb": float(jd_value),
                    "measurement_type": measurement_type,
                    "observed_value": float(observed),
                    "sigma": float(sigma),
                    "station": str(source_row.get("stn") or source_row.get("station") or ""),
                    "observer": observer,
                    "observer_velocity": observer_velocity,
                }
            )
    rows.sort(key=lambda row: float(row["jd_tdb"]))
    if not rows:
        raise SourceError(f"Tier C+ radar CSV has no usable pre-cutoff rows: {radar_path}")
    return rows


def _topocentric_unit_vectors(positions_au: Any, observers_au: Any) -> Any:
    import numpy as np

    rel = np.asarray(positions_au, dtype=float) - np.asarray(observers_au, dtype=float)
    norms = np.linalg.norm(rel, axis=1)
    return rel / np.maximum(norms[:, None], 1.0e-300)


def _apply_first_order_aberration(unit_vectors: Any, observer_velocity_au_d: Any) -> Any:
    import numpy as np

    unit = np.asarray(unit_vectors, dtype=float)
    beta = np.asarray(observer_velocity_au_d, dtype=float) / (C_M_S * SECONDS_PER_DAY / AU_M)
    transverse_beta = beta - unit * np.sum(unit * beta, axis=1)[:, None]
    apparent = unit + transverse_beta
    norms = np.linalg.norm(apparent, axis=1)
    return apparent / np.maximum(norms[:, None], 1.0e-300)


def _angular_residuals_arcsec_from_units(predicted: Any, observed: Any) -> Any:
    import numpy as np

    pred = np.asarray(predicted, dtype=float)
    obs = np.asarray(observed, dtype=float)
    dots = np.clip(np.einsum("ij,ij->i", pred, obs), -1.0, 1.0)
    return np.degrees(np.arccos(dots)) * 3600.0


def _sun_state_at(perturbers: dict[str, dict[str, Any]], jd_value: float) -> tuple[Any, Any]:
    import numpy as np

    sun = perturbers.get("sun")
    if sun is None:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float)
    sun_jd = np.asarray(sun.get("jd_tdb", []), dtype=float)
    if len(sun_jd) == 0:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float)
    return (
        _interp_vector(sun_jd, sun["positions_au"], float(jd_value)),
        _interp_vector(sun_jd, sun["velocities_au_d"], float(jd_value)),
    )


def _astrometry_only_state_candidates(
    obs: dict[str, Any],
    state_epoch_jd: float,
    perturbers: dict[str, dict[str, Any]],
    frame: str,
    max_candidates: int = 8,
) -> tuple[list[Any], dict[str, Any]]:
    import numpy as np

    jd = np.asarray(obs["jd"], dtype=float)
    los = np.asarray(obs["los"], dtype=float)
    observer = np.asarray(obs["observer"], dtype=float)
    observer_velocity = np.asarray(obs["observer_velocity"], dtype=float)
    if len(jd) < 2:
        raise SourceError("Tier C observation-only OD seed needs at least two observations")

    apparition_ids = _astrometry_apparition_ids(jd)
    latest_apparition = int(np.max(apparition_ids))
    seed_indices = np.flatnonzero(apparition_ids == latest_apparition)
    if len(seed_indices) < 2:
        seed_indices = np.arange(max(0, len(jd) - min(len(jd), 8)), len(jd))
    span = max(
        float(jd[seed_indices[-1]] - jd[seed_indices[0]]),
        1.0e-9,
    )
    seed_pair = (int(seed_indices[0]), int(seed_indices[-1]))
    pair_set: set[tuple[int, int]] = {seed_pair}
    if len(seed_indices) >= 4:
        pair_set.add(
            (
                int(seed_indices[0]),
                int(seed_indices[int(round((len(seed_indices) - 1) * 0.67))]),
            )
        )
        pair_set.add(
            (
                int(seed_indices[int(round((len(seed_indices) - 1) * 0.33))]),
                int(seed_indices[-1]),
            )
        )
    if len(seed_indices) >= 6:
        pair_set.add(
            (
                int(seed_indices[int(round((len(seed_indices) - 1) * 0.20))]),
                int(seed_indices[int(round((len(seed_indices) - 1) * 0.80))]),
            )
        )
    pairs = sorted((i, j) for i, j in pair_set if 0 <= i < j < len(jd) and abs(float(jd[j] - jd[i])) > 1.0e-7)
    if not pairs:
        raise SourceError("Tier C observation-only OD seed could not form a usable observation pair")

    # Broad topocentric range grid for NEOs. This is intentionally only a seed
    # search; the final state comes from the weighted N-body angular OD solve.
    range_grid = np.asarray(
        [0.01, 0.02, 0.04, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32, 0.40, 0.50, 0.65, 0.80, 1.0, 1.6, 2.5, 4.0, 6.5],
        dtype=float,
    )
    scored: list[tuple[float, Any, tuple[int, int], float, float]] = []
    epoch_sun_pos, epoch_sun_vel = _sun_state_at(perturbers, float(state_epoch_jd))

    for i, j in pairs:
        dt_obs = float(jd[j] - jd[i])
        for rho_i in range_grid:
            pos_i = observer[i] + float(rho_i) * los[i]
            for rho_j in range_grid:
                pos_j = observer[j] + float(rho_j) * los[j]
                velocity = (pos_j - pos_i) / dt_obs
                epoch_position = pos_j + velocity * float(state_epoch_jd - jd[j])
                state = np.concatenate([epoch_position, velocity])

                linear_positions = epoch_position[None, :] + (jd - float(state_epoch_jd))[:, None] * velocity[None, :]
                pred = _topocentric_unit_vectors(linear_positions, observer)
                pred = _apply_first_order_aberration(pred, observer_velocity)
                angular = _angular_residuals_arcsec_from_units(pred, los)
                rms = float(np.sqrt(np.mean(angular * angular)))

                if frame == "barycentric":
                    rel_pos = epoch_position - epoch_sun_pos
                    rel_vel = velocity - epoch_sun_vel
                else:
                    rel_pos = epoch_position
                    rel_vel = velocity
                r_norm = max(float(np.linalg.norm(rel_pos)), 1.0e-300)
                speed = float(np.linalg.norm(rel_vel))
                mu_sun = GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3)
                v_circ = math.sqrt(mu_sun / r_norm)
                energy = 0.5 * speed * speed - mu_sun / r_norm
                speed_penalty = max(0.0, speed / max(3.0 * v_circ, 1.0e-12) - 1.0) * 2.0e5
                distance_penalty = 0.0
                if not (0.03 <= r_norm <= 12.0):
                    distance_penalty += 2.0e5
                if energy > 0.0:
                    distance_penalty += min(2.0e5, energy / max(mu_sun, 1.0e-12) * 2.0e5)
                score = rms + speed_penalty + distance_penalty + 1.0e-3 * span
                if np.all(np.isfinite(state)) and math.isfinite(score):
                    scored.append((float(score), state, (i, j), float(rho_i), float(rho_j)))

    if not scored:
        raise SourceError("Tier C observation-only OD seed search produced no finite candidates")
    scored.sort(key=lambda item: item[0])
    candidates: list[Any] = []

    def add_candidate(state: Any) -> bool:
        if not any(float(np.linalg.norm(state - existing)) < 1.0e-8 for existing in candidates):
            candidates.append(state)
            return True
        return False

    primary_count = max(1, int(max_candidates) // 4)
    for _, state, _, _, _ in scored:
        add_candidate(state)
        if len(candidates) >= primary_count:
            break
    # Angles-only arcs often have a range ambiguity: a straight-line seed can
    # favor a distant, nearly linear track even when the true NEO range is much
    # smaller. Preserve range-diverse starts so the N-body differential
    # correction has a fair chance to find the close solution.
    full_pair = seed_pair
    full_pair_scored = [item for item in scored if item[2] == full_pair]
    full_pair_limit = max(primary_count + 1, int(max_candidates) // 2)
    full_pair_targets = [0.10, 0.16, 0.25, 0.40, 0.65, 1.0, 1.6, 2.5, 4.0]
    for target_range in full_pair_targets:
        if len(candidates) >= full_pair_limit:
            break
        if not full_pair_scored:
            break
        best_full_arc = min(
            full_pair_scored,
            key=lambda item: max(
                abs(math.log(max(item[3], 1.0e-12) / float(target_range))),
                abs(math.log(max(item[4], 1.0e-12) / float(target_range))),
            )
            + 0.01 * math.log1p(max(item[0], 0.0)),
        )
        add_candidate(best_full_arc[1])
    range_targets = [0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32, 0.40, 0.65, 1.0, 1.6, 2.5, 4.0, 6.5]
    for target_range in range_targets:
        if len(candidates) >= int(max_candidates):
            break
        best_for_range = min(
            scored,
            key=lambda item: max(
                abs(math.log(max(item[3], 1.0e-12) / float(target_range))),
                abs(math.log(max(item[4], 1.0e-12) / float(target_range))),
            )
            + 0.015 * math.log1p(max(item[0], 0.0)),
        )
        add_candidate(best_for_range[1])
    for _, state, _, _, _ in scored:
        if len(candidates) >= int(max_candidates):
            break
        add_candidate(state)
    while len(candidates) > int(max_candidates):
        candidates.pop()
    best_score, best_state, best_pair, best_rho_i, best_rho_j = scored[0]
    diagnostics = {
        "astrometry_seed_method": "observation_only_topocentric_range_grid_multistart",
        "astrometry_seed_candidate_count": int(len(scored)),
        "astrometry_seed_used_multistart_count": int(len(candidates)),
        "astrometry_seed_best_linear_rms_arcsec": float(best_score),
        "astrometry_seed_best_pair_indices": [int(best_pair[0]), int(best_pair[1])],
        "astrometry_seed_best_pair_jd_tdb": [float(jd[best_pair[0]]), float(jd[best_pair[1]])],
        "astrometry_seed_apparition_id": int(latest_apparition),
        "astrometry_seed_apparition_observation_count": int(len(seed_indices)),
        "astrometry_seed_apparition_span_days": float(span),
        "astrometry_seed_best_ranges_au": [float(best_rho_i), float(best_rho_j)],
        "astrometry_seed_state_epoch_jd_tdb": float(state_epoch_jd),
        "astrometry_seed_state_norm_au": float(np.linalg.norm(best_state[:3])),
        "astrometry_seed_velocity_norm_au_d": float(np.linalg.norm(best_state[3:])),
    }
    return candidates, diagnostics


def _catalog_quality_rank(astcat: str) -> int:
    catalog = str(astcat or "").strip().lower()
    if "gaia" in catalog or catalog.startswith(("gdr", "dr2", "dr3")):
        return 0
    if any(token in catalog for token in ("ps1", "panstarrs", "pan-starrs", "atlas")):
        return 1
    if any(token in catalog for token in ("ucac", "2mass", "sdss")):
        return 2
    if any(token in catalog for token in ("usno", "gsc", "nomad")):
        return 4
    return 3


def _astrometry_apparition_ids(jd_values: Any, gap_days: float = 120.0) -> Any:
    """Assign monotonically increasing apparition IDs using long temporal gaps."""
    import numpy as np

    jd = np.asarray(jd_values, dtype=float)
    if len(jd) == 0:
        return np.asarray([], dtype=int)
    ids = np.zeros(len(jd), dtype=int)
    next_id = 0
    for index in range(1, len(jd)):
        if float(jd[index] - jd[index - 1]) > float(gap_days):
            next_id += 1
        ids[index] = next_id
    return ids


def _thin_pre_cutoff_astrometry(obs: dict[str, Any], max_observations: int) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
    import numpy as np

    jd = np.asarray(obs["jd"], dtype=float)
    sigma = np.asarray(obs.get("sigma_arcsec", np.ones(len(jd), dtype=float)), dtype=float)
    station = np.asarray(obs.get("station", np.asarray([""] * len(jd), dtype=object)), dtype=object)
    astcat = np.asarray(obs.get("astcat", np.asarray([""] * len(jd), dtype=object)), dtype=object)
    obsid = np.asarray(obs.get("obsid", np.asarray([""] * len(jd), dtype=object)), dtype=object)
    apparition = _astrometry_apparition_ids(jd)
    source_apparitions = sorted({int(value) for value in apparition})

    def row_score(index: int) -> tuple[float, int, float, int]:
        catalog_rank = _catalog_quality_rank(str(astcat[index]))
        station_penalty = 0.025 * sum(1 for value in station if str(value) == str(station[index]))
        duplicate_penalty = 0.0
        if str(obsid[index]):
            duplicate_penalty = 0.002 * sum(1 for value in obsid if str(value) == str(obsid[index]))
        return (
            float(max(sigma[index], 0.05)) + 0.12 * catalog_rank + station_penalty + duplicate_penalty,
            catalog_rank,
            float(jd[index]),
            int(index),
        )

    def diagnostics(indices: list[int], method: str, requested: int) -> dict[str, Any]:
        index_arr = np.asarray(indices, dtype=int)
        selected_station = station[index_arr]
        selected_astcat = astcat[index_arr]
        selected_apparition = apparition[index_arr]
        selected_apparitions = sorted({int(value) for value in selected_apparition})
        source_span = float(jd[-1] - jd[0]) if len(jd) >= 2 else 0.0
        selected_span = float(jd[index_arr[-1]] - jd[index_arr[0]]) if len(index_arr) >= 2 else 0.0
        return {
            "astrometry_selection_method": method,
            "astrometry_selection_source_count": int(len(jd)),
            "astrometry_selection_selected_count": int(len(indices)),
            "astrometry_selection_requested_count": int(requested),
            "astrometry_selection_source_station_count": int(len({str(value) for value in station if str(value)})),
            "astrometry_selection_selected_station_count": int(
                len({str(value) for value in selected_station if str(value)})
            ),
            "astrometry_selection_source_catalog_count": int(len({str(value) for value in astcat if str(value)})),
            "astrometry_selection_selected_catalog_count": int(
                len({str(value) for value in selected_astcat if str(value)})
            ),
            "astrometry_selection_source_apparition_count": int(len(source_apparitions)),
            "astrometry_selection_selected_apparition_count": int(len(selected_apparitions)),
            "astrometry_selection_selected_apparition_ids": selected_apparitions,
            "astrometry_selection_apparition_gap_days": 120.0,
            "astrometry_selection_apparition_coverage_fraction": float(
                len(selected_apparitions) / max(len(source_apparitions), 1)
            ),
            "astrometry_selection_source_span_days": source_span,
            "astrometry_selection_selected_span_days": selected_span,
            "astrometry_selection_span_coverage_fraction": float(
                selected_span / source_span if source_span > 0.0 else 1.0
            ),
            "astrometry_selection_first_jd_tdb": float(jd[index_arr[0]]),
            "astrometry_selection_last_jd_tdb": float(jd[index_arr[-1]]),
        }

    if int(max_observations) <= 0 or len(jd) <= int(max_observations):
        indices = list(range(len(jd)))
        return obs, indices, diagnostics(indices, "all_rows_multi_apparition", int(max_observations))

    count = int(max_observations)
    selected: set[int] = {0, len(jd) - 1}

    apparition_indices = {
        app_id: np.flatnonzero(apparition == app_id)
        for app_id in source_apparitions
    }
    if count >= len(source_apparitions):
        for app_id in source_apparitions:
            if len(selected) >= count:
                break
            indices_for_app = apparition_indices[app_id]
            selected.add(min((int(idx) for idx in indices_for_app), key=row_score))
    else:
        apparition_slots = sorted(
            {
                min(
                    len(source_apparitions) - 1,
                    int(round(slot * (len(source_apparitions) - 1) / max(count - 1, 1))),
                )
                for slot in range(count)
            }
        )
        for slot in apparition_slots:
            app_id = source_apparitions[slot]
            selected.add(min((int(idx) for idx in apparition_indices[app_id]), key=row_score))

    quantiles = [0.0, 1.0, 0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875]
    quantiles.extend(float(value) for value in np.linspace(0.0, 1.0, max(count, 16)))
    for quantile in quantiles:
        for app_id in source_apparitions:
            if len(selected) >= count:
                break
            indices_for_app = apparition_indices[app_id]
            target_offset = int(round(float(quantile) * max(len(indices_for_app) - 1, 0)))
            target_jd = float(jd[int(indices_for_app[target_offset])])
            candidates = [int(idx) for idx in indices_for_app if int(idx) not in selected]
            if not candidates:
                continue
            best = min(candidates, key=lambda idx: (abs(float(jd[idx]) - target_jd), row_score(idx)))
            selected.add(best)
        if len(selected) >= count:
            break

    for values in (station, astcat):
        for value in sorted({str(item) for item in values if str(item)}):
            if len(selected) >= count:
                break
            candidates = [idx for idx in range(len(jd)) if idx not in selected and str(values[idx]) == value]
            if candidates:
                selected.add(min(candidates, key=row_score))

    if len(selected) < count:
        remaining = [idx for idx in range(len(jd)) if idx not in selected]
        remaining.sort(key=row_score)
        selected.update(remaining[: count - len(selected)])

    if len(selected) > count:
        fixed = {0, len(jd) - 1}
        removable = [idx for idx in selected if idx not in fixed]
        removable.sort(key=row_score)
        selected = set(list(fixed) + removable[: max(0, count - len(fixed))])

    indices = sorted(selected)
    index_arr = np.asarray(indices, dtype=int)
    thinned = dict(obs)
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and len(value) == len(jd):
            thinned[key] = value[index_arr]
    selection_diag = diagnostics(
        indices,
        "quality_balanced_multi_apparition_temporal_station_catalog_cap",
        count,
    )
    return thinned, indices, selection_diag


def _filter_astrometry_rows(obs: dict[str, Any], mask: Any) -> dict[str, Any]:
    import numpy as np

    jd = np.asarray(obs["jd"], dtype=float)
    mask_arr = np.asarray(mask, dtype=bool)
    filtered = dict(obs)
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and len(value) == len(jd):
            filtered[key] = value[mask_arr]
    return filtered


def _grouped_astrometry_holdout_mask(
    obs_jd: Any,
    stations: Any,
    requested_observations: int,
    min_training_observations: int,
) -> tuple[Any, dict[str, Any]]:
    """Hold out complete observing nights, preserving the latest night for fitting."""
    import numpy as np

    jd = np.asarray(obs_jd, dtype=float)
    station = np.asarray(stations, dtype=object)
    mask = np.zeros(len(jd), dtype=bool)
    if len(jd) == 0 or int(requested_observations) <= 0:
        return mask, {
            "astrometry_holdout_strategy": "grouped_night_station_block",
            "astrometry_holdout_night_count": 0,
            "astrometry_holdout_station_count": 0,
        }

    nights = np.floor(jd - 0.5).astype(int)
    ordered_nights = sorted({int(value) for value in nights})
    eligible_nights = ordered_nights[:-1]
    if len(eligible_nights) < 2:
        return mask, {
            "astrometry_holdout_strategy": "grouped_night_station_block",
            "astrometry_holdout_night_count": 0,
            "astrometry_holdout_station_count": 0,
            "astrometry_holdout_grouping_status": "rejected-fewer-than-three-observing-nights",
        }

    target_rows = max(2, int(requested_observations))
    rows_per_night = {night: int(np.count_nonzero(nights == night)) for night in eligible_nights}
    median_rows = max(1, int(round(float(np.median(list(rows_per_night.values()))))))
    target_nights = min(len(eligible_nights), max(2, int(math.ceil(target_rows / median_rows))))
    slot_indices = sorted(
        {
            min(len(eligible_nights) - 1, max(0, int(round((slot + 1) * len(eligible_nights) / (target_nights + 1))) - 1))
            for slot in range(target_nights)
        }
    )
    selected_nights = [eligible_nights[index] for index in slot_indices]
    for night in selected_nights:
        mask |= nights == night

    remaining = [night for night in eligible_nights if night not in selected_nights]
    while int(np.count_nonzero(mask)) < target_rows and remaining:
        selected_jd = np.asarray(selected_nights, dtype=float)
        next_night = max(
            remaining,
            key=lambda value: float(np.min(np.abs(selected_jd - float(value)))) if len(selected_jd) else float("inf"),
        )
        selected_nights.append(next_night)
        remaining.remove(next_night)
        mask |= nights == next_night

    while int(np.count_nonzero(~mask)) < int(min_training_observations) and selected_nights:
        removed = selected_nights.pop()
        mask[nights == removed] = False
    if len(selected_nights) < 2 or int(np.count_nonzero(mask)) < 2:
        mask[:] = False
        selected_nights = []

    heldout_stations = {str(value) for value in station[mask] if str(value)}
    return mask, {
        "astrometry_holdout_strategy": "grouped_night_station_block",
        "astrometry_holdout_night_count": int(len(selected_nights)),
        "astrometry_holdout_nights": [int(value) for value in sorted(selected_nights)],
        "astrometry_holdout_station_count": int(len(heldout_stations)),
        "astrometry_holdout_stations_grouped": sorted(heldout_stations),
        "astrometry_holdout_grouping_status": "accepted" if selected_nights else "rejected-insufficient-independent-groups",
    }


def _apparition_astrometry_holdout_mask(
    obs_jd: Any,
    stations: Any,
    requested_observations: int,
    min_training_observations: int,
) -> tuple[Any, dict[str, Any]]:
    """Hold out one complete internal apparition for independent arc validation."""
    import numpy as np

    jd = np.asarray(obs_jd, dtype=float)
    station = np.asarray(stations, dtype=object)
    apparition = _astrometry_apparition_ids(jd)
    apparition_ids = sorted({int(value) for value in apparition})
    if len(apparition_ids) < 3:
        mask, diagnostics = _grouped_astrometry_holdout_mask(
            jd,
            station,
            requested_observations,
            min_training_observations,
        )
        diagnostics["astrometry_holdout_apparition_count"] = int(len(apparition_ids))
        diagnostics["astrometry_holdout_apparition_fallback"] = "fewer_than_three_apparitions"
        return mask, diagnostics

    target_rows = max(2, int(requested_observations))
    internal = apparition_ids[1:-1]
    midpoint = 0.5 * (apparition_ids[0] + apparition_ids[-1])
    candidates: list[tuple[float, int, Any]] = []
    for app_id in internal:
        mask = apparition == app_id
        training_count = int(np.count_nonzero(~mask))
        if training_count < int(min_training_observations):
            continue
        row_count = int(np.count_nonzero(mask))
        score = abs(row_count - target_rows) + 0.05 * abs(float(app_id) - midpoint)
        candidates.append((float(score), int(app_id), mask))
    if not candidates:
        mask, diagnostics = _grouped_astrometry_holdout_mask(
            jd,
            station,
            requested_observations,
            min_training_observations,
        )
        diagnostics["astrometry_holdout_apparition_count"] = int(len(apparition_ids))
        diagnostics["astrometry_holdout_apparition_fallback"] = "no_admissible_internal_apparition"
        return mask, diagnostics

    _, heldout_id, holdout = min(candidates, key=lambda row: row[0])
    heldout_stations = sorted({str(value) for value in station[holdout] if str(value)})
    heldout_jd = jd[holdout]
    return np.asarray(holdout, dtype=bool), {
        "astrometry_holdout_strategy": "leave_one_apparition_out",
        "astrometry_holdout_grouping_status": "accepted",
        "astrometry_holdout_apparition_count": int(len(apparition_ids)),
        "astrometry_holdout_apparition_id": int(heldout_id),
        "astrometry_holdout_night_count": int(len(set(np.floor(heldout_jd - 0.5).astype(int)))),
        "astrometry_holdout_station_count": int(len(heldout_stations)),
        "astrometry_holdout_stations_grouped": heldout_stations,
        "astrometry_holdout_first_jd_tdb": float(np.min(heldout_jd)),
        "astrometry_holdout_last_jd_tdb": float(np.max(heldout_jd)),
    }


def _fit_pre_cutoff_astrometric_state(
    astrometry_csv: Path,
    cutoff_jd: float,
    min_observations: int,
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    perturbers: dict[str, dict[str, Any]],
    frame: str,
    weights: tuple[float, float, float],
    max_step_days: float,
    phase_warp_gain: float,
    cascade_accel_au_d2: float | None,
    integrator_method: str,
    integrator_rtol: float,
    integrator_atol: float,
    include_relativity: bool,
    include_standard_nongrav: bool,
    max_fit_observations: int = 0,
    max_seed_candidates: int = 16,
    fit_max_nfev: int = 300,
    holdout_observations: int = 0,
    astrometry_start_jd: float | None = None,
    max_arc_days: float = 0.0,
    radar_csv: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    obs = _read_pre_cutoff_astrometry(astrometry_csv, cutoff_jd, min_observations, astrometry_start_jd)
    source_observation_count = int(len(obs["jd"]))
    max_arc_days = float(max_arc_days or 0.0)
    if max_arc_days > 0.0:
        source_jd = np.asarray(obs["jd"], dtype=float)
        latest_jd = float(source_jd[-1])
        recent_mask = source_jd >= latest_jd - max_arc_days
        recent_count = int(np.count_nonzero(recent_mask))
        if recent_count < int(min_observations):
            raise SourceError(
                "Tier C astrometry arc rejected before OD: "
                f"{recent_count} rows are available within the configured {max_arc_days:g} d recent-arc guard, "
                f"but {int(min_observations)} are required. Use a denser pre-cutoff astrometry bundle "
                "or relax --astrometry-max-arc-days for a slower long-arc diagnostic run."
            )
        obs = _filter_astrometry_rows(obs, recent_mask)
    obs, selected_indices, selection_diagnostics = _thin_pre_cutoff_astrometry(obs, int(max_fit_observations))
    if len(obs["jd"]) < int(min_observations):
        raise SourceError(
            f"Tier C astrometry thinning left fewer than {int(min_observations)} rows; "
            f"got {len(obs['jd'])}"
        )
    obs_jd = np.asarray(obs["jd"], dtype=float)
    los = np.asarray(obs["los"], dtype=float)
    observer = np.asarray(obs["observer"], dtype=float)
    observer_velocity = np.asarray(obs["observer_velocity"], dtype=float)
    sigma_arcsec = np.maximum(np.asarray(obs["sigma_arcsec"], dtype=float), 0.05)
    sigma_ra_arcsec = np.maximum(np.asarray(obs["sigma_ra_arcsec"], dtype=float), 0.05)
    sigma_dec_arcsec = np.maximum(np.asarray(obs["sigma_dec_arcsec"], dtype=float), 0.05)
    sigma_correlation = np.clip(np.asarray(obs["sigma_correlation"], dtype=float), -0.95, 0.95)
    astrometry_convention_diagnostics = _audit_state_conventions(
        frame,
        obs_jd,
        np.column_stack([observer, observer_velocity]),
        metadata={
            "state_origin": obs["state_origin"],
            "state_frame": obs["state_frame"],
            "time_scale": obs["time_scale"],
            "position_unit": obs["position_unit"],
            "velocity_unit": obs["velocity_unit"],
            "ra_dec_frame": obs["ra_dec_frame"],
        },
    )
    c_au_d = C_M_S * SECONDS_PER_DAY / AU_M
    fit_epoch_jd = float(obs_jd[-1])
    full_prop_jd_asc = np.unique(np.concatenate([obs_jd, np.asarray([fit_epoch_jd], dtype=float)]))
    required_min_jd = min(float(full_prop_jd_asc[0]), float(cutoff_jd), fit_epoch_jd)
    required_max_jd = max(float(full_prop_jd_asc[-1]), float(cutoff_jd), fit_epoch_jd)
    for name, body in perturbers.items():
        if "jd_tdb" not in body:
            continue
        body_jd = np.asarray(body["jd_tdb"], dtype=float)
        if len(body_jd) and (required_min_jd < float(np.min(body_jd)) - 1.0e-9 or required_max_jd > float(np.max(body_jd)) + 1.0e-9):
            raise SourceError(
                "Tier C astrometry arc is outside the fetched perturber vector span "
                f"for {name}; extend --date-min/--date-max or reduce the astrometry arc"
            )
    coarse_fit_step_days = max(
        float(max_step_days),
        min(32.0, max(1.0, float(obs_jd[-1] - obs_jd[0]) / 16.0)),
    )
    coarse_fit_rtol = max(float(integrator_rtol), 1.0e-7)
    coarse_fit_atol = max(float(integrator_atol), 1.0e-9)
    polish_fit_step_days = max(float(max_step_days), min(16.0, max(2.0, coarse_fit_step_days * 0.5)))
    polish_fit_rtol = max(float(integrator_rtol), 1.0e-9)
    polish_fit_atol = max(float(integrator_atol), 1.0e-11)
    fit_integrator_method = _parse_integrator_method(integrator_method)
    variational_jacobian_status = "not-run"
    variational_jacobian_eval_count = 0
    variational_jacobian_failure = ""
    variational_failed_trial_state_count = 0

    mu_sun_fit = GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3)
    perturber_runtime_variational: dict[str, dict[str, Any]] = {}
    for name, body in perturbers.items():
        body_jd = body.get("jd_tdb", full_prop_jd_asc)
        perturber_runtime_variational[str(name)] = {
            "mu": float(body["mu_au3_d2"]),
            "position": _make_vector_interpolator(body_jd, body["positions_au"]),
            "velocity": _make_vector_interpolator(body_jd, body["velocities_au_d"]),
        }
    sun_runtime_variational = perturber_runtime_variational.get("sun")
    variational_neo = neo

    def variational_rhs_state(t_jd: float, state_arr: Any) -> Any:
        r = np.asarray(state_arr[:3], dtype=float)
        v = np.asarray(state_arr[3:6], dtype=float)
        if frame == "barycentric":
            acc = np.zeros(3, dtype=float)
            if sun_runtime_variational is not None:
                r_sun = sun_runtime_variational["position"](t_jd)
                v_sun = sun_runtime_variational["velocity"](t_jd)
            else:
                r_sun = np.zeros(3, dtype=float)
                v_sun = np.zeros(3, dtype=float)
            cascade_r = r - r_sun
            cascade_v = v - v_sun
        else:
            r_norm = max(float(np.linalg.norm(r)), 1.0e-300)
            acc = -mu_sun_fit * r / (r_norm**3)
            cascade_r = r
            cascade_v = v

        for body_name, body_runtime in perturber_runtime_variational.items():
            if frame == "heliocentric" and body_name == "sun":
                continue
            r_body = body_runtime["position"](t_jd)
            rel = r_body - r
            rel_norm = max(float(np.linalg.norm(rel)), 1.0e-300)
            if frame == "barycentric":
                acc += body_runtime["mu"] * rel / (rel_norm**3)
            else:
                body_norm = max(float(np.linalg.norm(r_body)), 1.0e-300)
                acc += body_runtime["mu"] * (rel / (rel_norm**3) - r_body / (body_norm**3))
            if body_name == "earth":
                earth_j2, _ = _earth_j2_acceleration_and_jacobian_au_d2(r - r_body)
                acc += earth_j2
        if include_relativity:
            acc += _solar_relativistic_correction_au_d2(cascade_r, cascade_v, mu_sun_fit)
        if include_standard_nongrav:
            acc += _standard_nongrav_acceleration_au_d2(cascade_r, cascade_v, variational_neo)
        if hypothesis is not None:
            cascade_acc = _cascade_acceleration_au_d2(cascade_r, cascade_v, variational_neo, hypothesis, weights, cascade_accel_au_d2)
            acc += cascade_acc + _phase_modulated_acceleration_au_d2(cascade_acc, hypothesis, phase_warp_gain)
        return np.concatenate([v, acc])

    def variational_force_jacobian(t_jd: float, state_arr: Any) -> Any:
        state_vec = np.asarray(state_arr, dtype=float)
        jac = np.zeros((6, 6), dtype=float)
        jac[:3, 3:] = np.eye(3)
        r = state_vec[:3]
        v = state_vec[3:6]
        if frame == "barycentric":
            if sun_runtime_variational is not None:
                r_sun = sun_runtime_variational["position"](t_jd)
                v_sun = sun_runtime_variational["velocity"](t_jd)
            else:
                r_sun = np.zeros(3, dtype=float)
                v_sun = np.zeros(3, dtype=float)
            cascade_r = r - r_sun
            cascade_v = v - v_sun
        else:
            cascade_r = r
            cascade_v = v
            jac[3:6, :3] += _point_mass_object_position_jacobian_au_d2(-r, mu_sun_fit)

        for body_name, body_runtime in perturber_runtime_variational.items():
            if frame == "heliocentric" and body_name == "sun":
                continue
            rel = body_runtime["position"](t_jd) - r
            jac[3:6, :3] += _point_mass_object_position_jacobian_au_d2(rel, body_runtime["mu"])
            if body_name == "earth":
                _, earth_j2_jacobian = _earth_j2_acceleration_and_jacobian_au_d2(-rel)
                jac[3:6, :3] += earth_j2_jacobian
        if include_relativity:
            gr_r, gr_v = _solar_relativistic_jacobian_au_d2(cascade_r, cascade_v, mu_sun_fit)
            jac[3:6, :3] += gr_r
            jac[3:6, 3:6] += gr_v
        if include_standard_nongrav:
            ng_r, ng_v = _standard_nongrav_jacobian_au_d2(cascade_r, cascade_v, variational_neo)
            jac[3:6, :3] += ng_r
            jac[3:6, 3:6] += ng_v
        if hypothesis is not None and any(abs(value) > 0.0 for value in weights):
            raise SourceError(
                "analytic Tier C variational equations require zero hypothesis-cascade vector weights"
            )
        return jac

    def propagate_state_between_with_stm(
        state: Any,
        start_jd: float,
        target_jd: float,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> tuple[Any, Any]:
        state_arr = np.asarray(state, dtype=float)
        start = float(start_jd)
        target = float(target_jd)
        if abs(target - start) <= 1.0e-12:
            return state_arr.copy(), np.eye(6, dtype=float)
        try:
            from scipy.integrate import solve_ivp  # type: ignore
        except Exception as exc:
            raise SourceError("STM propagation requires scipy.integrate.solve_ivp") from exc

        def aug_rhs(t_value: float, aug_state: Any) -> Any:
            if (
                deadline_monotonic is not None
                and time.monotonic() > float(deadline_monotonic)
            ):
                raise TimeoutError("STM trial propagation exceeded its runtime guard")
            y = np.asarray(aug_state[:6], dtype=float)
            phi = np.asarray(aug_state[6:], dtype=float).reshape(6, 6)
            ydot = variational_rhs_state(t_value, y)
            phidot = variational_force_jacobian(t_value, y) @ phi
            return np.concatenate([ydot, phidot.reshape(-1)])

        y0 = np.concatenate([state_arr, np.eye(6, dtype=float).reshape(-1)])
        t_eval = np.asarray([start, target], dtype=float)
        sol = solve_ivp(
            aug_rhs,
            (start, target),
            y0,
            method="DOP853",
            t_eval=t_eval,
            rtol=float(integrator_rtol if rtol_override is None else rtol_override),
            atol=float(integrator_atol if atol_override is None else atol_override),
            max_step=max(float(max_step_days if max_step_override is None else max_step_override), 1.0e-4),
        )
        if not sol.success:
            raise SourceError(f"STM propagation failed: {sol.message}")
        final = np.asarray(sol.y[:, -1], dtype=float)
        return final[:6], final[6:].reshape(6, 6)

    def propagate_to_observations_with_stm(
        state: Any,
        mask: Any,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> tuple[Any, Any]:
        state_arr = np.asarray(state, dtype=float)
        mask_arr = np.asarray(mask, dtype=bool)
        target_jd = obs_jd[mask_arr]
        if len(target_jd) == 0:
            return np.empty((0, 6), dtype=float), np.empty((0, 6, 6), dtype=float)
        prop_jd_desc = np.unique(np.concatenate([target_jd, np.asarray([fit_epoch_jd], dtype=float)]))[::-1]
        if len(prop_jd_desc) == 1:
            return (
                np.repeat(state_arr.reshape(1, 6), len(target_jd), axis=0),
                np.repeat(np.eye(6, dtype=float).reshape(1, 6, 6), len(target_jd), axis=0),
            )
        try:
            from scipy.integrate import solve_ivp  # type: ignore
        except Exception as exc:
            raise SourceError("STM observation propagation requires scipy.integrate.solve_ivp") from exc

        def aug_rhs(t_value: float, aug_state: Any) -> Any:
            if (
                deadline_monotonic is not None
                and time.monotonic() > float(deadline_monotonic)
            ):
                raise TimeoutError(
                    "STM observation propagation exceeded its runtime guard"
                )
            y = np.asarray(aug_state[:6], dtype=float)
            phi = np.asarray(aug_state[6:], dtype=float).reshape(6, 6)
            ydot = variational_rhs_state(t_value, y)
            phidot = variational_force_jacobian(t_value, y) @ phi
            return np.concatenate([ydot, phidot.reshape(-1)])

        y0 = np.concatenate([state_arr, np.eye(6, dtype=float).reshape(-1)])
        sol = solve_ivp(
            aug_rhs,
            (float(prop_jd_desc[0]), float(prop_jd_desc[-1])),
            y0,
            method="DOP853",
            t_eval=prop_jd_desc,
            rtol=float(integrator_rtol if rtol_override is None else rtol_override),
            atol=float(integrator_atol if atol_override is None else atol_override),
            max_step=max(float(max_step_days if max_step_override is None else max_step_override), 1.0e-4),
        )
        if not sol.success:
            raise SourceError(f"STM observation propagation failed: {sol.message}")
        states_path = np.asarray(sol.y[:6, :].T, dtype=float)
        stms_path = np.asarray(sol.y[6:, :].T, dtype=float).reshape(len(prop_jd_desc), 6, 6)
        states_out = np.zeros((len(target_jd), 6), dtype=float)
        stms_out = np.zeros((len(target_jd), 6, 6), dtype=float)
        for out_idx, jd_value in enumerate(target_jd):
            path_idx = int(np.argmin(np.abs(prop_jd_desc - float(jd_value))))
            states_out[out_idx] = states_path[path_idx]
            stms_out[out_idx] = stms_path[path_idx]
        return states_out, stms_out

    def propagate_to_observations_with_force_sensitivities(
        state: Any,
        mask: Any,
        force_scale: Any,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> tuple[Any, Any]:
        """Propagate state and analytic sensitivities to state+A1/A2/A3."""
        state_arr = np.asarray(state, dtype=float)
        mask_arr = np.asarray(mask, dtype=bool)
        force_scale_arr = np.asarray(force_scale, dtype=float)
        target_jd = obs_jd[mask_arr]
        if force_scale_arr.shape != (3,):
            raise SourceError("force sensitivity scale must contain A1, A2, and A3")
        if len(target_jd) == 0:
            return np.empty((0, 6), dtype=float), np.empty((0, 6, 9), dtype=float)
        prop_jd_desc = np.unique(np.concatenate([target_jd, np.asarray([fit_epoch_jd], dtype=float)]))[::-1]
        initial_sensitivity = np.zeros((6, 9), dtype=float)
        initial_sensitivity[:, :6] = np.eye(6, dtype=float)
        if len(prop_jd_desc) == 1:
            return (
                np.repeat(state_arr.reshape(1, 6), len(target_jd), axis=0),
                np.repeat(initial_sensitivity.reshape(1, 6, 9), len(target_jd), axis=0),
            )
        try:
            from scipy.integrate import solve_ivp  # type: ignore
        except Exception as exc:
            raise SourceError("force-sensitivity propagation requires scipy.integrate.solve_ivp") from exc

        def aug_rhs(t_value: float, aug_state: Any) -> Any:
            if (
                deadline_monotonic is not None
                and time.monotonic() > float(deadline_monotonic)
            ):
                raise TimeoutError(
                    "force-sensitivity propagation exceeded its runtime guard"
                )
            y = np.asarray(aug_state[:6], dtype=float)
            sensitivity = np.asarray(aug_state[6:], dtype=float).reshape(6, 9)
            ydot = variational_rhs_state(t_value, y)
            sensitivity_dot = variational_force_jacobian(t_value, y) @ sensitivity
            if frame == "barycentric" and sun_runtime_variational is not None:
                relative_position = y[:3] - sun_runtime_variational["position"](t_value)
                relative_velocity = y[3:6] - sun_runtime_variational["velocity"](t_value)
            else:
                relative_position = y[:3]
                relative_velocity = y[3:6]
            force_partials = _standard_nongrav_parameter_partials_au_d2(
                relative_position,
                relative_velocity,
                variational_neo,
            )
            sensitivity_dot[3:6, 6:9] += force_partials * force_scale_arr[None, :]
            return np.concatenate([ydot, sensitivity_dot.reshape(-1)])

        y0 = np.concatenate([state_arr, initial_sensitivity.reshape(-1)])
        sol = solve_ivp(
            aug_rhs,
            (float(prop_jd_desc[0]), float(prop_jd_desc[-1])),
            y0,
            method="DOP853",
            t_eval=prop_jd_desc,
            rtol=float(integrator_rtol if rtol_override is None else rtol_override),
            atol=float(integrator_atol if atol_override is None else atol_override),
            max_step=max(float(max_step_days if max_step_override is None else max_step_override), 1.0e-4),
        )
        if not sol.success:
            raise SourceError(f"force-sensitivity observation propagation failed: {sol.message}")
        states_path = np.asarray(sol.y[:6, :].T, dtype=float)
        sensitivities_path = np.asarray(sol.y[6:, :].T, dtype=float).reshape(len(prop_jd_desc), 6, 9)
        states_out = np.zeros((len(target_jd), 6), dtype=float)
        sensitivities_out = np.zeros((len(target_jd), 6, 9), dtype=float)
        for out_idx, jd_value in enumerate(target_jd):
            path_idx = int(np.argmin(np.abs(prop_jd_desc - float(jd_value))))
            states_out[out_idx] = states_path[path_idx]
            sensitivities_out[out_idx] = sensitivities_path[path_idx]
        return states_out, sensitivities_out

    def propagate_to_observations(
        state: Any,
        mask: Any | None = None,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        neo_override: Any | None = None,
        trial_timeout_seconds: float | None = None,
    ) -> Any:
        state_arr = np.asarray(state, dtype=float)
        if mask is None:
            target_jd = obs_jd
        else:
            target_jd = obs_jd[np.asarray(mask, dtype=bool)]
        if len(target_jd) == 0:
            return np.empty((0, 6), dtype=float)
        prop_jd_asc = np.unique(np.concatenate([np.asarray(target_jd, dtype=float), np.asarray([fit_epoch_jd], dtype=float)]))
        prop_jd_desc = prop_jd_asc[::-1]
        reference = np.repeat(state_arr.reshape(1, 6), len(prop_jd_desc), axis=0)
        propagated_desc, _ = _integrate_cascade_dynamics(
            neo if neo_override is None else neo_override,
            hypothesis,
            prop_jd_desc,
            state_arr,
            reference,
            perturbers,
            frame,
            weights,
            max_step_days if max_step_override is None else float(max_step_override),
            phase_warp_gain,
            cascade_accel_au_d2,
            fit_integrator_method,
            integrator_rtol if rtol_override is None else float(rtol_override),
            integrator_atol if atol_override is None else float(atol_override),
            0.0,
            [],
            include_relativity,
            include_standard_nongrav,
            (
                time.monotonic() + float(trial_timeout_seconds)
                if trial_timeout_seconds is not None
                else None
            ),
        )
        propagated_asc = np.asarray(propagated_desc, dtype=float)[::-1]
        return np.column_stack(
            [np.interp(target_jd, prop_jd_asc, propagated_asc[:, dim]) for dim in range(6)]
        )

    def propagate_state_between(
        state: Any,
        start_jd: float,
        target_jd: float,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        neo_override: Any | None = None,
    ) -> Any:
        state_arr = np.asarray(state, dtype=float)
        start = float(start_jd)
        target = float(target_jd)
        if abs(target - start) <= 1.0e-10:
            return state_arr.copy()
        jd_path = np.asarray([start, target], dtype=float)
        reference = np.repeat(state_arr.reshape(1, 6), len(jd_path), axis=0)
        propagated, _ = _integrate_cascade_dynamics(
            neo if neo_override is None else neo_override,
            hypothesis,
            jd_path,
            state_arr,
            reference,
            perturbers,
            frame,
            weights,
            max_step_days if max_step_override is None else float(max_step_override),
            phase_warp_gain,
            cascade_accel_au_d2,
            fit_integrator_method,
            integrator_rtol if rtol_override is None else float(rtol_override),
            integrator_atol if atol_override is None else float(atol_override),
            0.0,
            [],
            include_relativity,
            include_standard_nongrav,
        )
        return np.asarray(propagated[-1], dtype=float)

    def propagate_from_fit_epoch(state: Any, target_jd: float, neo_override: Any | None = None) -> Any:
        return propagate_state_between(state, fit_epoch_jd, target_jd, neo_override=neo_override)

    seed_candidates, seed_diagnostics = _astrometry_only_state_candidates(
        obs,
        fit_epoch_jd,
        perturbers,
        frame,
        max_candidates=max(1, int(max_seed_candidates)),
    )

    try:
        from scipy.optimize import least_squares  # type: ignore
    except Exception as exc:
        raise SourceError("Tier C astrometric initial-state fitting requires scipy.optimize.least_squares") from exc

    def shooting_seed_candidates() -> tuple[list[Any], dict[str, Any]]:
        if len(obs_jd) < 2:
            return [], {"astrometry_shooting_seed_count": 0}
        shooting_apparition = _astrometry_apparition_ids(obs_jd)
        latest_shooting_apparition = int(np.max(shooting_apparition))
        shooting_indices = np.flatnonzero(
            shooting_apparition == latest_shooting_apparition
        )
        if len(shooting_indices) < 2:
            shooting_indices = np.arange(
                max(0, len(obs_jd) - min(len(obs_jd), 8)),
                len(obs_jd),
            )
        first_index = int(shooting_indices[0])
        last_index = int(shooting_indices[-1])
        dt_pair = float(obs_jd[last_index] - obs_jd[first_index])
        if abs(dt_pair) <= 1.0e-9:
            return [], {"astrometry_shooting_seed_count": 0}
        range_grid = [0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32, 0.40, 0.50, 0.65, 0.80, 1.0, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5]
        all_range_pairs: list[tuple[float, float]] = []
        for i in range(len(range_grid) - 1):
            all_range_pairs.append((range_grid[i], range_grid[i + 1]))
            all_range_pairs.append((range_grid[i + 1], range_grid[i]))
        for rho in range_grid:
            all_range_pairs.append((rho, rho))

        linear_rows: list[tuple[float, float, float]] = []
        for rho_i, rho_j in all_range_pairs:
            pos_i = observer[first_index] + float(rho_i) * los[first_index]
            pos_j = observer[last_index] + float(rho_j) * los[last_index]
            velocity = (pos_j - pos_i) / dt_pair
            epoch_position = pos_j + velocity * float(fit_epoch_jd - obs_jd[last_index])
            linear_positions = epoch_position[None, :] + (obs_jd - fit_epoch_jd)[:, None] * velocity[None, :]
            pred = _topocentric_unit_vectors(linear_positions, observer)
            pred = _apply_first_order_aberration(pred, observer_velocity)
            angular = _angular_residuals_arcsec_from_units(pred, los)
            speed = float(np.linalg.norm(velocity))
            speed_penalty = max(0.0, speed / 0.10 - 1.0) * 2.0e4
            score = float(np.sqrt(np.mean(angular * angular))) + speed_penalty
            if math.isfinite(score):
                linear_rows.append((score, float(rho_i), float(rho_j)))
        linear_rows.sort(key=lambda row: row[0])

        shortlist: list[tuple[float, float]] = []

        def add_pair(rho_i: float, rho_j: float) -> None:
            pair = (float(rho_i), float(rho_j))
            if pair not in shortlist:
                shortlist.append(pair)

        anchor_pairs = [
            (0.10, 0.16),
            (0.16, 0.20),
            (0.25, 0.32),
            (0.40, 0.50),
            (0.65, 0.80),
            (0.80, 1.0),
            (1.3, 1.6),
            (2.0, 2.5),
            (2.5, 3.2),
            (3.2, 4.0),
            (5.0, 6.5),
        ]
        for rho_i, rho_j in anchor_pairs:
            add_pair(rho_i, rho_j)
        for _, rho_i, rho_j in linear_rows[: max(3, min(8, int(max_seed_candidates)))]:
            add_pair(rho_i, rho_j)
        for target_range in [0.10, 0.16, 0.25, 0.40, 0.65, 1.0, 1.6, 2.5, 4.0, 6.5]:
            if not linear_rows:
                break
            _, rho_i, rho_j = min(
                linear_rows,
                key=lambda row: max(
                    abs(math.log(max(row[1], 1.0e-12) / target_range)),
                    abs(math.log(max(row[2], 1.0e-12) / target_range)),
                )
                + 0.02 * math.log1p(max(row[0], 0.0)),
            )
            add_pair(rho_i, rho_j)
            if len(shortlist) >= max(10, min(20, int(max_seed_candidates) + 8)):
                break

        trial_rows: list[tuple[float, float, Any, float, float]] = []
        residuals: list[float] = []
        shooting_timeout_count = 0
        trial_budget = min(len(shortlist), max(2, min(int(max_seed_candidates), 4)))
        trial_pairs: list[tuple[float, float]] = []

        def add_trial_pair(rho_i: float, rho_j: float) -> None:
            pair = (float(rho_i), float(rho_j))
            if pair not in trial_pairs and len(trial_pairs) < trial_budget:
                trial_pairs.append(pair)

        if linear_rows:
            add_trial_pair(linear_rows[0][1], linear_rows[0][2])
        for target_range in [0.16, 0.65, 2.5, 5.0]:
            if len(trial_pairs) >= trial_budget or not linear_rows:
                break
            _, rho_i, rho_j = min(
                linear_rows,
                key=lambda row: max(
                    abs(math.log(max(row[1], 1.0e-12) / target_range)),
                    abs(math.log(max(row[2], 1.0e-12) / target_range)),
                )
                + 0.01 * math.log1p(max(row[0], 0.0)),
            )
            add_trial_pair(rho_i, rho_j)
        for rho_i, rho_j in shortlist:
            if len(trial_pairs) >= trial_budget:
                break
            add_trial_pair(rho_i, rho_j)

        for rho_i, rho_j in trial_pairs:
            pos_i = observer[first_index] + float(rho_i) * los[first_index]
            pos_j = observer[last_index] + float(rho_j) * los[last_index]
            velocity_guess = (pos_j - pos_i) / dt_pair
            scale = max(float(np.linalg.norm(pos_j - pos_i)), 0.05)
            shot_cache: dict[str, Any] = {}

            def endpoint_model(velocity: Any) -> tuple[Any, Any]:
                nonlocal shooting_timeout_count
                velocity_arr = np.asarray(velocity, dtype=float)
                cached_velocity = shot_cache.get("velocity")
                if (
                    cached_velocity is not None
                    and np.array_equal(velocity_arr, cached_velocity)
                ):
                    return shot_cache["residual"], shot_cache["jacobian"]
                start_state = np.concatenate([pos_i, velocity_arr])
                try:
                    end_state, endpoint_stm = propagate_state_between_with_stm(
                        start_state,
                        float(obs_jd[first_index]),
                        float(obs_jd[last_index]),
                        max_step_override=coarse_fit_step_days,
                        rtol_override=coarse_fit_rtol,
                        atol_override=coarse_fit_atol,
                        deadline_monotonic=time.monotonic() + 3.0,
                    )
                    residual = (np.asarray(end_state[:3], dtype=float) - pos_j) / scale
                    jacobian = np.asarray(endpoint_stm[:3, 3:6], dtype=float) / scale
                except TimeoutError:
                    shooting_timeout_count += 1
                    residual = np.full(3, 1.0e6, dtype=float)
                    jacobian = np.zeros((3, 3), dtype=float)
                except Exception:
                    residual = np.full(3, 1.0e6, dtype=float)
                    jacobian = np.zeros((3, 3), dtype=float)
                shot_cache.update(
                    {
                        "velocity": velocity_arr.copy(),
                        "residual": residual,
                        "jacobian": jacobian,
                    }
                )
                return residual, jacobian

            def endpoint_residual(velocity: Any) -> Any:
                return endpoint_model(velocity)[0]

            def endpoint_jacobian(velocity: Any) -> Any:
                return endpoint_model(velocity)[1]

            try:
                shot = least_squares(
                    endpoint_residual,
                    np.clip(velocity_guess, -0.25 + 1.0e-12, 0.25 - 1.0e-12),
                    jac=endpoint_jacobian,
                    x_scale=np.maximum(np.abs(velocity_guess), 1.0e-4),
                    bounds=(-0.25, 0.25),
                    loss="linear",
                    max_nfev=4,
                )
                start_state = np.concatenate([pos_i, np.asarray(shot.x, dtype=float)])
                epoch_state = propagate_state_between(
                    start_state,
                    float(obs_jd[first_index]),
                    fit_epoch_jd,
                    max_step_override=coarse_fit_step_days,
                    rtol_override=coarse_fit_rtol,
                    atol_override=coarse_fit_atol,
                )
                if np.all(np.isfinite(epoch_state)):
                    linear_positions = np.asarray(epoch_state[:3], dtype=float)[None, :] + (obs_jd - fit_epoch_jd)[:, None] * np.asarray(epoch_state[3:6], dtype=float)[None, :]
                    pred = _topocentric_unit_vectors(linear_positions, observer)
                    pred = _apply_first_order_aberration(pred, observer_velocity)
                    angular = _angular_residuals_arcsec_from_units(pred, los)
                    linear_rms = float(np.sqrt(np.mean(angular * angular)))
                    endpoint_au = float(np.linalg.norm(endpoint_residual(shot.x)) * scale)
                    trial_rows.append((linear_rms, endpoint_au, epoch_state, float(rho_i), float(rho_j)))
                    residuals.append(endpoint_au)
            except Exception:
                continue
        trial_rows.sort(key=lambda row: row[0])
        out: list[Any] = []
        selected_ranges: list[list[float]] = []
        max_out = max(1, int(max_seed_candidates))

        def add_trial(row: tuple[float, float, Any, float, float]) -> None:
            _, _, state, rho_i, rho_j = row
            if len(out) >= max_out:
                return
            if not any(float(np.linalg.norm(state - existing)) < 1.0e-8 for existing in out):
                out.append(state)
                selected_ranges.append([rho_i, rho_j])

        for row in trial_rows[: max(1, max_out // 3)]:
            add_trial(row)
        for target_range in [0.12, 0.20, 0.32, 0.50, 0.80, 1.3, 2.0, 3.2, 5.0]:
            if len(out) >= max_out or not trial_rows:
                break
            best_for_range = min(
                trial_rows,
                key=lambda row: max(
                    abs(math.log(max(row[3], 1.0e-12) / target_range)),
                    abs(math.log(max(row[4], 1.0e-12) / target_range)),
                )
                + 0.015 * math.log1p(max(row[0], 0.0)),
            )
            add_trial(best_for_range)
        for row in trial_rows:
            if len(out) >= max_out:
                break
            add_trial(row)
        return out, {
            "astrometry_shooting_seed_count": int(len(out)),
            "astrometry_shooting_seed_trial_count": int(len(trial_rows)),
            "astrometry_shooting_seed_trial_budget": int(trial_budget),
            "astrometry_shooting_seed_timeout_count": int(shooting_timeout_count),
            "astrometry_shooting_seed_trial_timeout_seconds": 3.0,
            "astrometry_shooting_seed_shortlist_count": int(len(shortlist)),
            "astrometry_shooting_seed_selected_ranges_au": selected_ranges,
            "astrometry_shooting_seed_best_linear_rms_arcsec": float(trial_rows[0][0]) if trial_rows else float("nan"),
            "astrometry_shooting_seed_best_endpoint_residual_au": float(min(residuals)) if residuals else float("nan"),
            "astrometry_shooting_seed_apparition_id": int(
                latest_shooting_apparition
            ),
            "astrometry_shooting_seed_arc_days": float(dt_pair),
            "astrometry_shooting_seed_method": "staged_range_diverse_latest_apparition_nbody_endpoint_shooting",
        }

    shooting_started_monotonic = time.monotonic()
    shooting_candidates, shooting_diagnostics = shooting_seed_candidates()
    shooting_elapsed_seconds = time.monotonic() - shooting_started_monotonic
    combined_candidates: list[Any] = []
    shooting_limit = max(1, min(len(shooting_candidates), int(max_seed_candidates)))
    ordered_seed_pool = [*shooting_candidates[:shooting_limit], *seed_candidates, *shooting_candidates[shooting_limit:]]
    for state in ordered_seed_pool:
        state_arr = np.asarray(state, dtype=float)
        if not any(float(np.linalg.norm(state_arr - existing)) < 1.0e-8 for existing in combined_candidates):
            combined_candidates.append(state_arr)
        if len(combined_candidates) >= max(1, int(max_seed_candidates)):
            break
    seed_candidates = combined_candidates
    seed_diagnostics.update(shooting_diagnostics)

    def predict_unit_with_metadata(
        state: Any,
        mask: Any | None = None,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        neo_override: Any | None = None,
        trial_timeout_seconds: float | None = None,
    ) -> tuple[Any, Any, Any]:
        mask_arr = None if mask is None else np.asarray(mask, dtype=bool)
        obs_state = propagate_to_observations(
            state,
            mask=mask_arr,
            max_step_override=max_step_override,
            rtol_override=rtol_override,
            atol_override=atol_override,
            neo_override=neo_override,
            trial_timeout_seconds=trial_timeout_seconds,
        )
        pos = np.asarray(obs_state[:, :3], dtype=float)
        vel = np.asarray(obs_state[:, 3:6], dtype=float)
        use_observer = observer if mask_arr is None else observer[mask_arr]
        # Iterative first-order light-time correction: observations are received
        # at obs_jd, while the topocentric direction points to the retarded
        # object position.
        emit_pos = pos.copy()
        light_time_days = np.zeros(len(pos), dtype=float)
        for _ in range(3):
            rel_iter = emit_pos - use_observer
            light_time_days = np.linalg.norm(rel_iter, axis=1) / max(c_au_d, 1.0e-300)
            emit_pos = pos - vel * light_time_days[:, None]
        rel = emit_pos - use_observer
        use_velocity = observer_velocity if mask_arr is None else observer_velocity[mask_arr]
        norms = np.linalg.norm(rel, axis=1)
        unit = rel / np.maximum(norms[:, None], 1.0e-300)
        return _apply_first_order_aberration(unit, use_velocity), light_time_days, norms

    def predict_unit(
        state: Any,
        mask: Any | None = None,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        neo_override: Any | None = None,
        trial_timeout_seconds: float | None = None,
    ) -> Any:
        unit, _, _ = predict_unit_with_metadata(
            state,
            mask=mask,
            max_step_override=max_step_override,
            rtol_override=rtol_override,
            atol_override=atol_override,
            neo_override=neo_override,
            trial_timeout_seconds=trial_timeout_seconds,
        )
        return unit

    def angular_residual_arcsec(state: Any) -> Any:
        pred = predict_unit(state)
        return _angular_residuals_arcsec_from_units(pred, los)

    def tangent_basis(observed: Any) -> tuple[Any, Any]:
        ref = np.asarray([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(ref, observed))) > 0.92:
            ref = np.asarray([0.0, 1.0, 0.0], dtype=float)
        east = np.cross(ref, observed)
        east = east / max(float(np.linalg.norm(east)), 1.0e-300)
        north = np.cross(observed, east)
        north = north / max(float(np.linalg.norm(north)), 1.0e-300)
        return east, north

    debias_model: dict[str, Any] = {
        "catalog": {},
        "station": {},
        "station_catalog": {},
        "method": "training_only_catalog_station_pair_shrunken_median_tangent_bias",
        "status": "not-estimated",
        "max_abs_bias_arcsec": 2.5,
    }

    def residual_components_arcsec(state: Any, neo_override: Any | None = None) -> tuple[Any, Any]:
        pred = predict_unit(state, neo_override=neo_override)
        east_values: list[float] = []
        north_values: list[float] = []
        for idx, observed_unit in enumerate(los):
            east, north = tangent_basis(observed_unit)
            delta = pred[idx] - observed_unit
            east_values.append(float(np.dot(delta, east) * ARCSEC_PER_RAD))
            north_values.append(float(np.dot(delta, north) * ARCSEC_PER_RAD))
        return np.asarray(east_values, dtype=float), np.asarray(north_values, dtype=float)

    def debias_for_index(index: int) -> tuple[float, float]:
        station_key = str(obs["station"][index])
        catalog_key = str(obs["astcat"][index])
        pair_key = f"{station_key}|{catalog_key}"
        east_bias = 0.0
        north_bias = 0.0
        for scope, key in (
            ("catalog", catalog_key),
            ("station", station_key),
            ("station_catalog", pair_key),
        ):
            record = debias_model.get(scope, {}).get(key)
            if isinstance(record, dict):
                east_bias += float(record.get("east_arcsec", 0.0))
                north_bias += float(record.get("north_arcsec", 0.0))
        limit = float(debias_model.get("max_abs_bias_arcsec", 2.5))
        return (
            float(np.clip(east_bias, -limit, limit)),
            float(np.clip(north_bias, -limit, limit)),
        )

    def debias_arrays() -> tuple[Any, Any]:
        if debias_model.get("status") != "accepted":
            return np.zeros(len(obs_jd), dtype=float), np.zeros(len(obs_jd), dtype=float)
        east_bias: list[float] = []
        north_bias: list[float] = []
        for idx in range(len(obs_jd)):
            east_value, north_value = debias_for_index(idx)
            east_bias.append(east_value)
            north_bias.append(north_value)
        return np.asarray(east_bias, dtype=float), np.asarray(north_bias, dtype=float)

    def corrected_residual_norm_arcsec(state: Any) -> Any:
        east_values, north_values = residual_components_arcsec(state)
        bias_east, bias_north = debias_arrays()
        return np.sqrt((east_values - bias_east) ** 2 + (north_values - bias_north) ** 2)

    def estimate_debias_model(state: Any, training_mask: Any) -> None:
        raw_east, raw_north = residual_components_arcsec(state)
        train = np.asarray(training_mask, dtype=bool)
        if int(np.count_nonzero(train)) < max(8, int(min_observations)):
            debias_model["status"] = "rejected-too-few-training-observations"
            return

        limit = float(debias_model.get("max_abs_bias_arcsec", 2.5))

        def median_bias(indices: Any, east_base: Any, north_base: Any, shrink_den: float) -> tuple[float, float, float]:
            idx = np.asarray(indices, dtype=int)
            count = len(idx)
            if count == 0:
                return 0.0, 0.0, 0.0
            shrink = float(count / (count + shrink_den))
            east_value = float(np.median(east_base[idx]) * shrink)
            north_value = float(np.median(north_base[idx]) * shrink)
            return float(np.clip(east_value, -limit, limit)), float(np.clip(north_value, -limit, limit)), shrink

        train_indices = np.flatnonzero(train)
        catalog_bias: dict[str, dict[str, float]] = {}
        for catalog_name in sorted({str(value) for value in obs["astcat"][train] if str(value)}):
            idx = np.asarray([i for i in train_indices if str(obs["astcat"][i]) == catalog_name], dtype=int)
            if len(idx) < 4:
                continue
            east_value, north_value, shrink = median_bias(idx, raw_east, raw_north, 10.0)
            catalog_bias[catalog_name] = {
                "east_arcsec": east_value,
                "north_arcsec": north_value,
                "count": int(len(idx)),
                "shrinkage": shrink,
            }

        cat_east = np.zeros(len(obs_jd), dtype=float)
        cat_north = np.zeros(len(obs_jd), dtype=float)
        for idx in range(len(obs_jd)):
            record = catalog_bias.get(str(obs["astcat"][idx]))
            if record:
                cat_east[idx] = float(record["east_arcsec"])
                cat_north[idx] = float(record["north_arcsec"])
        station_base_east = raw_east - cat_east
        station_base_north = raw_north - cat_north

        station_bias: dict[str, dict[str, float]] = {}
        for station_name in sorted({str(value) for value in obs["station"][train] if str(value)}):
            idx = np.asarray([i for i in train_indices if str(obs["station"][i]) == station_name], dtype=int)
            if len(idx) < 4:
                continue
            east_value, north_value, shrink = median_bias(idx, station_base_east, station_base_north, 12.0)
            station_bias[station_name] = {
                "east_arcsec": east_value,
                "north_arcsec": north_value,
                "count": int(len(idx)),
                "shrinkage": shrink,
            }

        st_east = np.zeros(len(obs_jd), dtype=float)
        st_north = np.zeros(len(obs_jd), dtype=float)
        for idx in range(len(obs_jd)):
            record = station_bias.get(str(obs["station"][idx]))
            if record:
                st_east[idx] = float(record["east_arcsec"])
                st_north[idx] = float(record["north_arcsec"])
        pair_base_east = raw_east - cat_east - st_east
        pair_base_north = raw_north - cat_north - st_north

        pair_bias: dict[str, dict[str, float]] = {}
        for station_name in sorted({str(value) for value in obs["station"][train] if str(value)}):
            for catalog_name in sorted({str(value) for value in obs["astcat"][train] if str(value)}):
                key = f"{station_name}|{catalog_name}"
                idx = np.asarray(
                    [
                        i
                        for i in train_indices
                        if str(obs["station"][i]) == station_name and str(obs["astcat"][i]) == catalog_name
                    ],
                    dtype=int,
                )
                if len(idx) < 3:
                    continue
                east_value, north_value, shrink = median_bias(idx, pair_base_east, pair_base_north, 16.0)
                pair_bias[key] = {
                    "east_arcsec": east_value,
                    "north_arcsec": north_value,
                    "count": int(len(idx)),
                    "shrinkage": shrink,
                }

        debias_model["catalog"] = catalog_bias
        debias_model["station"] = station_bias
        debias_model["station_catalog"] = pair_bias
        debias_model["status"] = "accepted" if (catalog_bias or station_bias or pair_bias) else "not-needed-no-supported-groups"

    def residuals_for(
        mask: Any,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        trial_timeout_seconds: float | None = None,
    ) -> Any:
        use_los = los[mask]
        use_sigma_ra = sigma_ra_arcsec[mask]
        use_sigma_dec = sigma_dec_arcsec[mask]
        use_sigma_corr = sigma_correlation[mask]
        bases = [tangent_basis(row) for row in use_los]

        def residuals(state: Any) -> Any:
            state_arr = np.asarray(state, dtype=float)
            penalty = np.full(2 * len(use_los), 1.0e6, dtype=float)
            if (
                state_arr.shape != (6,)
                or not np.all(np.isfinite(state_arr))
                or float(np.linalg.norm(state_arr[:3])) > 12.0
                or float(np.linalg.norm(state_arr[:3])) < 0.02
                or float(np.linalg.norm(state_arr[3:])) > 0.25
            ):
                return penalty
            pred = predict_unit(
                state_arr,
                mask,
                max_step_override=max_step_override,
                rtol_override=rtol_override,
                atol_override=atol_override,
                trial_timeout_seconds=trial_timeout_seconds,
            )
            bias_east, bias_north = debias_arrays()
            use_bias_east = bias_east[mask]
            use_bias_north = bias_north[mask]
            delta = pred - use_los
            out: list[float] = []
            for idx, (east, north) in enumerate(bases):
                east_residual = float(np.dot(delta[idx], east) * ARCSEC_PER_RAD) - float(use_bias_east[idx])
                north_residual = float(np.dot(delta[idx], north) * ARCSEC_PER_RAD) - float(use_bias_north[idx])
                east_normalized = east_residual / float(use_sigma_ra[idx])
                north_normalized = (
                    north_residual / float(use_sigma_dec[idx])
                    - float(use_sigma_corr[idx]) * east_normalized
                ) / math.sqrt(max(1.0 - float(use_sigma_corr[idx]) ** 2, 1.0e-6))
                out.append(east_normalized)
                out.append(north_normalized)
            return np.asarray(out, dtype=float)

        return residuals

    def apparent_residual_jacobian(states: Any, sensitivities: Any, mask_arr: Any) -> Any:
        mask_arr = np.asarray(mask_arr, dtype=bool)
        use_los = los[mask_arr]
        use_observer = observer[mask_arr]
        use_observer_velocity = observer_velocity[mask_arr]
        use_sigma_ra = sigma_ra_arcsec[mask_arr]
        use_sigma_dec = sigma_dec_arcsec[mask_arr]
        use_sigma_corr = sigma_correlation[mask_arr]
        bases = [tangent_basis(row) for row in use_los]
        rows: list[Any] = []
        pos = np.asarray(states[:, :3], dtype=float)
        vel = np.asarray(states[:, 3:6], dtype=float)
        emit_pos = pos.copy()
        emit_partial = np.asarray(sensitivities[:, :3, :], dtype=float).copy()
        position_partial = np.asarray(sensitivities[:, :3, :], dtype=float)
        velocity_partial = np.asarray(sensitivities[:, 3:6, :], dtype=float)
        light_time_days = np.zeros(len(pos), dtype=float)
        for _ in range(3):
            rel_iter = emit_pos - use_observer
            rel_iter_norm = np.maximum(np.linalg.norm(rel_iter, axis=1), 1.0e-300)
            rel_iter_unit = rel_iter / rel_iter_norm[:, None]
            light_time_days = rel_iter_norm / max(c_au_d, 1.0e-300)
            light_time_partial = np.einsum("ij,ijk->ik", rel_iter_unit, emit_partial) / max(c_au_d, 1.0e-300)
            emit_pos = pos - vel * light_time_days[:, None]
            emit_partial = (
                position_partial
                - light_time_days[:, None, None] * velocity_partial
                - np.einsum("ij,ik->ijk", vel, light_time_partial)
            )
        rel = emit_pos - use_observer
        ranges = np.maximum(np.linalg.norm(rel, axis=1), 1.0e-300)
        unit = rel / ranges[:, None]
        identity = np.eye(3, dtype=float)
        for idx, (east, north) in enumerate(bases):
            unit_partial = (identity - np.outer(unit[idx], unit[idx])) @ emit_partial[idx] / float(ranges[idx])
            beta = use_observer_velocity[idx] / max(c_au_d, 1.0e-300)
            projection = float(np.dot(unit[idx], beta))
            apparent_raw = (1.0 - projection) * unit[idx] + beta
            apparent_norm = max(float(np.linalg.norm(apparent_raw)), 1.0e-300)
            apparent = apparent_raw / apparent_norm
            raw_partial_by_unit = (1.0 - projection) * identity - np.outer(unit[idx], beta)
            aberration_partial = (
                (identity - np.outer(apparent, apparent))
                @ raw_partial_by_unit
                @ unit_partial
                / apparent_norm
            )
            east_row = (
                np.asarray(east, dtype=float)
                @ aberration_partial
                * ARCSEC_PER_RAD
                / max(float(use_sigma_ra[idx]), 1.0e-300)
            )
            north_row_raw = (
                np.asarray(north, dtype=float)
                @ aberration_partial
                * ARCSEC_PER_RAD
                / max(float(use_sigma_dec[idx]), 1.0e-300)
            )
            north_row = (
                north_row_raw - float(use_sigma_corr[idx]) * east_row
            ) / math.sqrt(max(1.0 - float(use_sigma_corr[idx]) ** 2, 1.0e-6))
            rows.append(east_row)
            rows.append(north_row)
        return np.asarray(rows, dtype=float)

    def cached_variational_residual_problem(
        mask: Any,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
        trial_timeout_seconds: float | None = None,
    ) -> tuple[Any, Any]:
        """Build residual/Jacobian callables sharing one STM propagation per state."""
        mask_arr = np.asarray(mask, dtype=bool)
        use_los = los[mask_arr]
        use_observer = observer[mask_arr]
        use_observer_velocity = observer_velocity[mask_arr]
        use_sigma_ra = sigma_ra_arcsec[mask_arr]
        use_sigma_dec = sigma_dec_arcsec[mask_arr]
        use_sigma_corr = sigma_correlation[mask_arr]
        bases = [tangent_basis(row) for row in use_los]
        cache: dict[str, Any] = {}

        def evaluate(state: Any) -> tuple[Any, Any]:
            nonlocal variational_jacobian_status, variational_jacobian_eval_count, variational_jacobian_failure, variational_failed_trial_state_count
            state_arr = np.asarray(state, dtype=float)
            cached_state = cache.get("state")
            if cached_state is not None and np.array_equal(state_arr, cached_state):
                return cache["residual"], cache["jacobian"]
            if (
                state_arr.shape != (6,)
                or not np.all(np.isfinite(state_arr))
                or float(np.linalg.norm(state_arr[:3])) > 12.0
                or float(np.linalg.norm(state_arr[:3])) < 0.02
                or float(np.linalg.norm(state_arr[3:])) > 0.25
            ):
                residual = np.full(2 * len(use_los), 1.0e6, dtype=float)
                jacobian = np.zeros((2 * len(use_los), 6), dtype=float)
            else:
                try:
                    states, stms = propagate_to_observations_with_stm(
                        state_arr,
                        mask_arr,
                        max_step_override=max_step_override,
                        rtol_override=rtol_override,
                        atol_override=atol_override,
                        deadline_monotonic=(
                            time.monotonic() + float(trial_timeout_seconds)
                            if trial_timeout_seconds is not None
                            else None
                        ),
                    )
                    pos = np.asarray(states[:, :3], dtype=float)
                    vel = np.asarray(states[:, 3:6], dtype=float)
                    emit_pos = pos.copy()
                    for _ in range(3):
                        rel_iter = emit_pos - use_observer
                        light_time_days = (
                            np.linalg.norm(rel_iter, axis=1)
                            / max(c_au_d, 1.0e-300)
                        )
                        emit_pos = pos - vel * light_time_days[:, None]
                    rel = emit_pos - use_observer
                    unit = rel / np.maximum(
                        np.linalg.norm(rel, axis=1)[:, None],
                        1.0e-300,
                    )
                    pred = _apply_first_order_aberration(
                        unit,
                        use_observer_velocity,
                    )
                    bias_east, bias_north = debias_arrays()
                    use_bias_east = bias_east[mask_arr]
                    use_bias_north = bias_north[mask_arr]
                    delta = pred - use_los
                    values: list[float] = []
                    for idx, (east, north) in enumerate(bases):
                        east_residual = (
                            float(np.dot(delta[idx], east) * ARCSEC_PER_RAD)
                            - float(use_bias_east[idx])
                        )
                        north_residual = (
                            float(np.dot(delta[idx], north) * ARCSEC_PER_RAD)
                            - float(use_bias_north[idx])
                        )
                        east_normalized = east_residual / float(use_sigma_ra[idx])
                        north_normalized = (
                            north_residual / float(use_sigma_dec[idx])
                            - float(use_sigma_corr[idx]) * east_normalized
                        ) / math.sqrt(
                            max(
                                1.0 - float(use_sigma_corr[idx]) ** 2,
                                1.0e-6,
                            )
                        )
                        values.extend([east_normalized, north_normalized])
                    residual = np.asarray(values, dtype=float)
                    jacobian = apparent_residual_jacobian(
                        states,
                        stms,
                        mask_arr,
                    )
                    variational_jacobian_eval_count += 1
                    variational_jacobian_status = (
                        "accepted_analytic_cached_force_light_time_aberration"
                    )
                    variational_jacobian_failure = ""
                except Exception as exc:
                    variational_jacobian_failure = str(exc)
                    variational_failed_trial_state_count += 1
                    residual = np.full(2 * len(use_los), 1.0e6, dtype=float)
                    jacobian = np.zeros((2 * len(use_los), 6), dtype=float)
            cache.update(
                {
                    "state": state_arr.copy(),
                    "residual": residual,
                    "jacobian": jacobian,
                }
            )
            return residual, jacobian

        return (
            lambda state: evaluate(state)[0],
            lambda state: evaluate(state)[1],
        )

    def residual_jacobian_for(
        mask: Any,
        max_step_override: float | None = None,
        rtol_override: float | None = None,
        atol_override: float | None = None,
    ) -> Any:
        mask_arr = np.asarray(mask, dtype=bool)

        def jacobian(state: Any) -> Any:
            nonlocal variational_jacobian_status, variational_jacobian_eval_count, variational_jacobian_failure
            states, stms = propagate_to_observations_with_stm(
                state,
                mask_arr,
                max_step_override=max_step_override,
                rtol_override=rtol_override,
                atol_override=atol_override,
            )
            variational_jacobian_eval_count += 1
            variational_jacobian_status = "accepted_analytic_force_light_time_aberration"
            variational_jacobian_failure = ""
            return apparent_residual_jacobian(states, stms, mask_arr)

        return jacobian

    requested_holdout = int(holdout_observations)
    if requested_holdout <= 0 and len(obs_jd) >= max(12, int(min_observations) + 3):
        requested_holdout = max(2, len(obs_jd) // 8)
    holdout_mask, holdout_group_diagnostics = _apparition_astrometry_holdout_mask(
        obs_jd,
        obs["station"],
        requested_holdout,
        int(min_observations),
    )
    train_mask = ~holdout_mask

    def x_scale_for(seed: Any) -> Any:
        seed_arr = np.asarray(seed, dtype=float)
        return np.array(
            [
                max(abs(float(seed_arr[0])), 0.1),
                max(abs(float(seed_arr[1])), 0.1),
                max(abs(float(seed_arr[2])), 0.1),
                max(abs(float(seed_arr[3])), 1.0e-4),
                max(abs(float(seed_arr[4])), 1.0e-4),
                max(abs(float(seed_arr[5])), 1.0e-4),
            ],
            dtype=float,
        )

    state_lower = np.asarray([-12.0, -12.0, -12.0, -0.25, -0.25, -0.25], dtype=float)
    state_upper = np.asarray([12.0, 12.0, 12.0, 0.25, 0.25, 0.25], dtype=float)

    def bounded_seed(seed: Any) -> Any:
        seed_arr = np.asarray(seed, dtype=float)
        return np.clip(seed_arr, state_lower + 1.0e-12, state_upper - 1.0e-12)

    fit_mask = train_mask.copy()

    def sparse_tail_mask(base_mask: Any, min_count: int, max_count: int, max_span_days: float) -> Any:
        base = np.asarray(base_mask, dtype=bool)
        idx = np.flatnonzero(base)
        if len(idx) == 0:
            return base.copy()
        span_start = float(obs_jd[idx[-1]]) - float(max_span_days)
        selected = idx[obs_jd[idx] >= span_start]
        if len(selected) < int(min_count):
            selected = idx[-min(len(idx), int(min_count)) :]
        if int(max_count) > 0 and len(selected) > int(max_count):
            keep = sorted({int(round(i * (len(selected) - 1) / max(int(max_count) - 1, 1))) for i in range(int(max_count))})
            selected = selected[np.asarray(keep, dtype=int)]
        out = np.zeros(len(obs_jd), dtype=bool)
        out[np.asarray(selected, dtype=int)] = True
        return out

    train_count = int(np.count_nonzero(train_mask))
    short_mask = sparse_tail_mask(train_mask, min_count=min(train_count, 6), max_count=min(train_count, 10), max_span_days=10.0)
    multi_mask = np.zeros(len(obs_jd), dtype=bool)
    train_apparition = _astrometry_apparition_ids(obs_jd)
    train_apparition_ids = sorted({int(value) for value in train_apparition[train_mask]})
    for app_id in train_apparition_ids:
        app_indices = np.flatnonzero(train_mask & (train_apparition == app_id))
        if len(app_indices) == 0:
            continue
        per_app_count = min(6, len(app_indices))
        keep = sorted(
            {
                int(round(slot * (len(app_indices) - 1) / max(per_app_count - 1, 1)))
                for slot in range(per_app_count)
            }
        )
        multi_mask[app_indices[np.asarray(keep, dtype=int)]] = True
    if int(np.count_nonzero(multi_mask)) < min(train_count, 12):
        multi_mask = sparse_tail_mask(
            train_mask,
            min_count=min(train_count, 12),
            max_count=min(train_count, 24),
            max_span_days=60.0,
        )
    discovery_results: list[dict[str, Any]] = []
    coarse_results: list[tuple[float, Any, Any, int]] = []
    final_candidate_records: list[dict[str, Any]] = []
    best_result = None
    best_scale = None
    best_score = float("inf")
    if fit_integrator_method == "RK4":
        short_pass_nfev = max(8, min(int(fit_max_nfev), 18))
        multi_pass_nfev = max(10, min(int(fit_max_nfev), 30))
        coarse_pass_nfev = max(12, min(int(fit_max_nfev), 50))
        final_pass_nfev = max(20, int(fit_max_nfev))
        second_pass_nfev = max(12, int(round(final_pass_nfev * 0.5)))
        exact_pass_nfev = max(16, min(int(fit_max_nfev), 24))
    else:
        long_arc_runtime_profile = float(obs_jd[-1] - obs_jd[0]) > 365.0
        if long_arc_runtime_profile:
            short_pass_nfev = min(int(fit_max_nfev), 8)
            multi_pass_nfev = 1
            coarse_pass_nfev = min(int(fit_max_nfev), 8)
            final_pass_nfev = min(int(fit_max_nfev), 10)
            second_pass_nfev = min(int(fit_max_nfev), 8)
            exact_pass_nfev = min(int(fit_max_nfev), 12)
        else:
            short_pass_nfev = max(10, min(int(fit_max_nfev), 24))
            multi_pass_nfev = max(16, min(int(fit_max_nfev), 40))
            coarse_pass_nfev = max(24, min(int(fit_max_nfev), 72))
            final_pass_nfev = max(36, min(int(fit_max_nfev), 120))
            second_pass_nfev = max(18, int(round(final_pass_nfev * 0.5)))
            exact_pass_nfev = max(24, min(int(fit_max_nfev), 48))
    discovery_stage_specs = [
        ("short_arc", short_mask, coarse_fit_step_days, coarse_fit_rtol, coarse_fit_atol, short_pass_nfev),
    ]
    if fit_integrator_method == "RK4":
        discovery_stage_specs.append(
            ("multi_apparition", multi_mask, coarse_fit_step_days, coarse_fit_rtol, coarse_fit_atol, multi_pass_nfev)
        )
    multi_screen_stage_spec = (
        "multi_apparition_forward_screen",
        multi_mask,
        coarse_fit_step_days,
        coarse_fit_rtol,
        coarse_fit_atol,
        1 if fit_integrator_method == "DOP853" else multi_pass_nfev,
    )
    full_arc_stage_spec = (
        "full_pre_cutoff",
        fit_mask,
        polish_fit_step_days,
        polish_fit_rtol,
        polish_fit_atol,
        coarse_pass_nfev,
    )
    seed_stage_specs = [
        ("short_arc", short_mask, coarse_fit_step_days, coarse_fit_rtol, coarse_fit_atol, short_pass_nfev),
        multi_screen_stage_spec,
        ("full_pre_cutoff", fit_mask, polish_fit_step_days, polish_fit_rtol, polish_fit_atol, coarse_pass_nfev),
    ]
    stage_specs = [
        *seed_stage_specs,
        (
            "exact_forecast_model_variational_polish",
            fit_mask,
            float(max_step_days),
            float(integrator_rtol),
            float(integrator_atol),
            exact_pass_nfev,
        ),
    ]
    stage_plan = [
        {
            "stage": name,
            "observation_count": int(np.count_nonzero(mask)),
            "arc_days": float(obs_jd[np.flatnonzero(mask)[-1]] - obs_jd[np.flatnonzero(mask)[0]]) if int(np.count_nonzero(mask)) >= 2 else 0.0,
            "max_nfev": int(max_nfev),
            "max_step_days": float(step_days),
            "rtol": float(rtol_value),
            "atol": float(atol_value),
        }
        for name, mask, step_days, rtol_value, atol_value, max_nfev in stage_specs
    ]

    def state_fit_problem(
        mask: Any,
        step_days: float,
        rtol_value: float,
        atol_value: float,
        trial_timeout_seconds: float | None = None,
    ) -> tuple[Any, Any]:
        if fit_integrator_method == "DOP853":
            return cached_variational_residual_problem(
                mask,
                max_step_override=step_days,
                rtol_override=rtol_value,
                atol_override=atol_value,
                trial_timeout_seconds=trial_timeout_seconds,
            )
        return (
            residuals_for(
                mask,
                max_step_override=step_days,
                rtol_override=rtol_value,
                atol_override=atol_value,
            ),
            "2-point",
        )

    branch_discovery_started_monotonic = time.monotonic()
    for seed_rank, seed in enumerate(seed_candidates, start=1):
        seed = bounded_seed(seed)
        seed_scale = x_scale_for(seed)
        candidate = None
        current = seed
        total_nfev = 0
        for _, stage_mask, step_days, rtol_value, atol_value, stage_nfev in discovery_stage_specs:
            if int(np.count_nonzero(stage_mask)) < 3:
                continue
            stage_residual, stage_jacobian = state_fit_problem(
                stage_mask,
                step_days,
                rtol_value,
                atol_value,
                trial_timeout_seconds=2.0 if fit_integrator_method == "DOP853" else None,
            )
            try:
                candidate = least_squares(
                    stage_residual,
                    bounded_seed(current),
                    jac=stage_jacobian,
                    x_scale=seed_scale,
                    bounds=(state_lower, state_upper),
                    loss="soft_l1",
                    f_scale=1.0,
                    max_nfev=stage_nfev,
                )
            except Exception:
                candidate = None
                break
            total_nfev += int(candidate.nfev)
            current = bounded_seed(candidate.x)
        if candidate is None:
            continue
        if fit_integrator_method == "DOP853":
            try:
                candidate_residual = np.asarray(
                    residuals_for(
                        multi_mask,
                        max_step_override=coarse_fit_step_days,
                        rtol_override=coarse_fit_rtol,
                        atol_override=coarse_fit_atol,
                        trial_timeout_seconds=8.0,
                    )(current),
                    dtype=float,
                )
            except Exception:
                continue
        else:
            candidate_residual = np.asarray(candidate.fun, dtype=float)
        candidate_cost = float(np.mean(candidate_residual * candidate_residual)) if len(candidate_residual) else float("inf")
        candidate.x = current
        latest_topocentric_range_au = float(
            np.linalg.norm(np.asarray(current[:3], dtype=float) - observer[-1])
        )
        discovery_results.append(
            {
                "seed_rank": int(seed_rank),
                "score": float(candidate_cost),
                "candidate": candidate,
                "scale": seed_scale,
                "nfev": int(total_nfev),
                "latest_topocentric_range_au": latest_topocentric_range_au,
                "promoted": False,
                "promotion_reason": "not_selected",
            }
        )
    if not discovery_results:
        raise SourceError("Tier C observation-only OD branch discovery produced no candidate result")
    branch_discovery_elapsed_seconds = (
        time.monotonic() - branch_discovery_started_monotonic
    )

    full_arc_candidate_limit = 4 if fit_integrator_method == "RK4" else 2
    full_arc_candidate_count = min(full_arc_candidate_limit, len(discovery_results))
    range_bin_factor = 1.5
    best_by_range_bin: dict[int, dict[str, Any]] = {}
    for record in discovery_results:
        range_au = max(float(record["latest_topocentric_range_au"]), 1.0e-12)
        range_bin = int(round(math.log(range_au) / math.log(range_bin_factor)))
        record["range_bin"] = int(range_bin)
        incumbent = best_by_range_bin.get(range_bin)
        if incumbent is None or float(record["score"]) < float(incumbent["score"]):
            best_by_range_bin[range_bin] = record
    promoted_records = sorted(
        best_by_range_bin.values(),
        key=lambda row: float(row["score"]),
    )[:full_arc_candidate_count]
    if len(promoted_records) < full_arc_candidate_count:
        promoted_record_ids = {id(record) for record in promoted_records}
        for record in sorted(discovery_results, key=lambda row: float(row["score"])):
            if id(record) not in promoted_record_ids:
                promoted_records.append(record)
                promoted_record_ids.add(id(record))
            if len(promoted_records) >= full_arc_candidate_count:
                break
    promoted_ids = {id(record) for record in promoted_records}
    for record in discovery_results:
        if id(record) in promoted_ids:
            record["promoted"] = True
            record["promotion_reason"] = "best_multi_apparition_candidate_in_range_bin"
        else:
            record["promotion_reason"] = "rejected_after_multi_apparition_screening"

    (
        _,
        full_arc_mask,
        full_arc_step_days,
        full_arc_rtol,
        full_arc_atol,
        full_arc_nfev,
    ) = full_arc_stage_spec
    full_arc_started_monotonic = time.monotonic()
    for record in promoted_records:
        candidate = record["candidate"]
        seed_scale = record["scale"]
        full_residual, full_jacobian = state_fit_problem(
            full_arc_mask,
            full_arc_step_days,
            full_arc_rtol,
            full_arc_atol,
            trial_timeout_seconds=12.0 if fit_integrator_method == "DOP853" else None,
        )
        try:
            candidate = least_squares(
                full_residual,
                bounded_seed(candidate.x),
                jac=full_jacobian,
                x_scale=seed_scale,
                bounds=(state_lower, state_upper),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=full_arc_nfev,
            )
        except Exception:
            record["promotion_reason"] = "full_pre_cutoff_fit_failed"
            continue
        candidate_residual = np.asarray(candidate.fun, dtype=float)
        candidate_cost = float(np.mean(candidate_residual * candidate_residual)) if len(candidate_residual) else float("inf")
        coarse_results.append(
            (
                candidate_cost,
                candidate,
                seed_scale,
                int(record["nfev"]) + int(candidate.nfev),
            )
        )
    full_arc_elapsed_seconds = time.monotonic() - full_arc_started_monotonic
    def angular_quality_from_values(values: Any, mask: Any) -> float:
        mask_arr = np.asarray(mask, dtype=bool)
        if int(np.count_nonzero(mask_arr)) == 0:
            return float("nan")
        selected = np.asarray(values, dtype=float)[mask_arr]
        return float(np.sqrt(np.mean(selected * selected)))

    def preforecast_candidate_score(state: Any, fit_quality_mask: Any) -> tuple[float, float, float, float]:
        angular_values = angular_residual_arcsec(state)
        fit_rms = angular_quality_from_values(angular_values, fit_quality_mask)
        holdout_rms = angular_quality_from_values(angular_values, holdout_mask)
        if math.isfinite(holdout_rms):
            score = max(fit_rms, 0.0) + 1.5 * max(holdout_rms, 0.0)
        else:
            score = max(fit_rms, 0.0)
        all_rms = float(np.sqrt(np.mean(angular_values * angular_values)))
        return float(score), float(fit_rms), float(holdout_rms), float(all_rms)

    final_refined_seed_limit = 4 if fit_integrator_method == "RK4" else 2
    final_refined_seed_count = min(final_refined_seed_limit, len(coarse_results))
    final_refinement_started_monotonic = time.monotonic()
    for candidate_rank, (_, candidate, seed_scale, _) in enumerate(
        sorted(coarse_results, key=lambda row: row[0])[:final_refined_seed_count],
        start=1,
    ):
        final_residual, final_jacobian = state_fit_problem(
            fit_mask,
            polish_fit_step_days,
            polish_fit_rtol,
            polish_fit_atol,
            trial_timeout_seconds=15.0 if fit_integrator_method == "DOP853" else None,
        )
        try:
            candidate = least_squares(
                final_residual,
                bounded_seed(candidate.x),
                jac=final_jacobian,
                x_scale=seed_scale,
                bounds=(state_lower, state_upper),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=final_pass_nfev,
            )
        except Exception:
            continue
        candidate_residual = residuals_for(
            fit_mask,
            max_step_override=polish_fit_step_days,
            rtol_override=polish_fit_rtol,
            atol_override=polish_fit_atol,
        )(candidate.x)
        candidate_cost = float(np.mean(candidate_residual * candidate_residual)) if len(candidate_residual) else float("inf")
        try:
            candidate_score, candidate_fit_rms, candidate_holdout_rms, candidate_all_rms = preforecast_candidate_score(
                candidate.x,
                fit_mask,
            )
        except Exception:
            continue
        final_candidate_records.append(
            {
                "rank": int(candidate_rank),
                "score": float(candidate_score),
                "fit_rms_arcsec": float(candidate_fit_rms),
                "holdout_rms_arcsec": float(candidate_holdout_rms),
                "all_obs_rms_arcsec": float(candidate_all_rms),
                "least_squares_cost": float(candidate_cost),
                "success": bool(candidate.success),
                "status": int(candidate.status),
                "nfev": int(candidate.nfev),
                "state": np.asarray(candidate.x, dtype=float),
                "scale": seed_scale,
            }
        )
        if candidate_score < best_score:
            best_result = candidate
            best_scale = seed_scale
            best_score = candidate_score
    final_refinement_elapsed_seconds = (
        time.monotonic() - final_refinement_started_monotonic
    )
    if best_result is None or best_scale is None:
        raise SourceError("Tier C observation-only OD multistart fit produced no candidate result")
    result = best_result
    x_scale = best_scale
    estimate_debias_model(result.x, fit_mask)
    rejection_history: list[dict[str, Any]] = []
    rejection_limit = float("nan")
    for rejection_pass in range(3):
        pass_angular_arcsec = corrected_residual_norm_arcsec(result.x)
        train_arcsec = pass_angular_arcsec[train_mask]
        median_abs = float(np.median(np.abs(train_arcsec)))
        mad = float(np.median(np.abs(np.abs(train_arcsec) - median_abs)))
        robust_scale = max(1.4826 * mad, float(np.median(sigma_arcsec)), 0.2)
        rejection_limit = max(4.5 * robust_scale, 2.0)
        candidate_mask = train_mask & (np.abs(pass_angular_arcsec) <= rejection_limit)
        rejected_count = int(np.count_nonzero(train_mask & ~candidate_mask))
        rejection_history.append(
            {
                "pass": int(rejection_pass + 1),
                "robust_scale_arcsec": float(robust_scale),
                "rejection_limit_arcsec": float(rejection_limit),
                "retained_count": int(np.count_nonzero(candidate_mask)),
                "rejected_count": rejected_count,
            }
        )
        if int(np.count_nonzero(candidate_mask)) < int(min_observations):
            break
        if np.array_equal(candidate_mask, fit_mask):
            break
        fit_mask = candidate_mask
        rejection_residual, rejection_jacobian = state_fit_problem(
            fit_mask,
            polish_fit_step_days,
            polish_fit_rtol,
            polish_fit_atol,
            trial_timeout_seconds=15.0 if fit_integrator_method == "DOP853" else None,
        )
        result = least_squares(
            rejection_residual,
            bounded_seed(result.x),
            jac=rejection_jacobian,
            x_scale=x_scale,
            bounds=(state_lower, state_upper),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=second_pass_nfev,
        )
    exact_polish_status = "not-run"
    exact_polish_nfev = 0
    exact_polish_source = "state_only_variational_batch"
    radar_fit_status = "not_configured_no_radar_range_doppler_input"
    radar_fit_rows: list[dict[str, Any]] = []
    radar_fit_rms_normalized = float("nan")
    baseline_exact_objective = float("nan")
    candidate_exact_objective = float("nan")
    baseline_exact_rms_objective = float("nan")
    candidate_exact_rms_objective = float("nan")
    try:
        exact_residual, exact_jacobian = state_fit_problem(
            fit_mask,
            float(max_step_days),
            float(integrator_rtol),
            float(integrator_atol),
            trial_timeout_seconds=20.0 if fit_integrator_method == "DOP853" else None,
        )
        if fit_integrator_method == "DOP853":
            variational_jacobian_status = "enabled"
        else:
            variational_jacobian_status = f"skipped-{fit_integrator_method.lower()}-polish"
        exact_result = least_squares(
            exact_residual,
            bounded_seed(result.x),
            jac=exact_jacobian,
            x_scale=x_scale,
            bounds=(state_lower, state_upper),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=exact_pass_nfev,
        )
        exact_polish_nfev = int(exact_result.nfev)
        baseline_exact_residual = np.asarray(exact_residual(result.x), dtype=float)
        candidate_exact_residual = np.asarray(exact_residual(exact_result.x), dtype=float)
        baseline_exact_rms_objective = float(np.mean(baseline_exact_residual * baseline_exact_residual))
        candidate_exact_rms_objective = float(np.mean(candidate_exact_residual * candidate_exact_residual))
        baseline_exact_objective = float(np.sum(np.sqrt(1.0 + baseline_exact_residual**2) - 1.0))
        candidate_exact_objective = float(np.sum(np.sqrt(1.0 + candidate_exact_residual**2) - 1.0))
        if (
            bool(exact_result.success)
            and np.all(np.isfinite(exact_result.x))
            and math.isfinite(candidate_exact_objective)
            and candidate_exact_objective <= baseline_exact_objective * (1.0 + 1.0e-8) + 1.0e-12
        ):
            result = exact_result
            exact_polish_status = "accepted"
        elif not bool(exact_result.success):
            exact_polish_status = f"rejected-optimizer-status-{int(exact_result.status)}"
        elif not np.all(np.isfinite(exact_result.x)):
            exact_polish_status = "rejected-non-finite-state"
        else:
            exact_polish_status = "rejected-objective-degradation"
    except Exception as exc:
        exact_polish_status = f"failed: {exc}"
        variational_jacobian_failure = str(exc)
    if radar_csv is not None:
        try:
            radar_observations = _read_pre_cutoff_radar(Path(radar_csv), float(cutoff_jd))
            c_au_d = C_M_S * SECONDS_PER_DAY / AU_M

            def radar_predictions(state_value: Any) -> list[float]:
                predictions: list[float] = []
                for radar_row in radar_observations:
                    receive_jd = float(radar_row["jd_tdb"])
                    observer_receive = np.asarray(radar_row["observer"], dtype=float)
                    observer_velocity_row = np.asarray(
                        radar_row["observer_velocity"],
                        dtype=float,
                    )
                    bounce_jd = receive_jd
                    bounce_state = None
                    observer_bounce = observer_receive
                    for _ in range(4):
                        bounce_state, _ = propagate_state_between_with_stm(
                            state_value,
                            fit_epoch_jd,
                            bounce_jd,
                            max_step_override=float(max_step_days),
                            rtol_override=float(integrator_rtol),
                            atol_override=float(integrator_atol),
                        )
                        observer_bounce = observer_receive + observer_velocity_row * (
                            bounce_jd - receive_jd
                        )
                        relative = bounce_state[:3] - observer_bounce
                        one_way_light_time = float(np.linalg.norm(relative)) / max(
                            c_au_d,
                            1.0e-300,
                        )
                        bounce_jd = receive_jd - one_way_light_time
                    assert bounce_state is not None
                    relative = bounce_state[:3] - observer_bounce
                    range_au = max(float(np.linalg.norm(relative)), 1.0e-300)
                    if radar_row["measurement_type"] == "range_km":
                        predictions.append(range_au * AU_KM)
                    else:
                        relative_velocity = bounce_state[3:] - observer_velocity_row
                        predictions.append(
                            float(np.dot(relative, relative_velocity) / range_au)
                            * AU_KM
                            / SECONDS_PER_DAY
                        )
                return predictions

            optical_exact = residuals_for(
                fit_mask,
                max_step_override=float(max_step_days),
                rtol_override=float(integrator_rtol),
                atol_override=float(integrator_atol),
            )

            def radar_joint_residual(state_value: Any) -> Any:
                optical = np.asarray(optical_exact(state_value), dtype=float)
                radar_prediction = radar_predictions(state_value)
                radar_normalized = np.asarray(
                    [
                        (float(predicted) - float(row["observed_value"]))
                        / max(float(row["sigma"]), 1.0e-300)
                        for predicted, row in zip(radar_prediction, radar_observations)
                    ],
                    dtype=float,
                )
                return np.concatenate([optical, radar_normalized])

            baseline_optical = np.asarray(optical_exact(result.x), dtype=float)
            baseline_predictions = radar_predictions(result.x)
            baseline_radar = np.asarray(
                [
                    (float(predicted) - float(row["observed_value"]))
                    / max(float(row["sigma"]), 1.0e-300)
                    for predicted, row in zip(baseline_predictions, radar_observations)
                ],
                dtype=float,
            )
            radar_result = least_squares(
                radar_joint_residual,
                bounded_seed(result.x),
                x_scale=x_scale,
                bounds=(state_lower, state_upper),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=max(24, min(int(fit_max_nfev), 80)),
            )
            candidate_optical = np.asarray(optical_exact(radar_result.x), dtype=float)
            candidate_predictions = radar_predictions(radar_result.x)
            candidate_radar = np.asarray(
                [
                    (float(predicted) - float(row["observed_value"]))
                    / max(float(row["sigma"]), 1.0e-300)
                    for predicted, row in zip(candidate_predictions, radar_observations)
                ],
                dtype=float,
            )
            baseline_optical_rms = float(np.sqrt(np.mean(baseline_optical**2)))
            candidate_optical_rms = float(np.sqrt(np.mean(candidate_optical**2)))
            baseline_radar_rms = float(np.sqrt(np.mean(baseline_radar**2)))
            candidate_radar_rms = float(np.sqrt(np.mean(candidate_radar**2)))
            radar_accepted = bool(
                radar_result.success
                and candidate_radar_rms <= min(3.0, baseline_radar_rms)
                and candidate_optical_rms
                <= max(baseline_optical_rms * 1.10, baseline_optical_rms + 0.05)
            )
            if radar_accepted:
                result = radar_result
                radar_fit_status = "accepted_radar_assisted_tier_c_plus"
                radar_fit_rms_normalized = candidate_radar_rms
                selected_predictions = candidate_predictions
            else:
                radar_fit_status = "rejected_radar_refinement_gate"
                radar_fit_rms_normalized = baseline_radar_rms
                selected_predictions = baseline_predictions
            radar_fit_rows = [
                {
                    "jd_tdb": float(row["jd_tdb"]),
                    "measurement_type": str(row["measurement_type"]),
                    "observed_value": float(row["observed_value"]),
                    "predicted_value": float(predicted),
                    "sigma": float(row["sigma"]),
                    "normalized_residual": float(
                        (float(predicted) - float(row["observed_value"]))
                        / max(float(row["sigma"]), 1.0e-300)
                    ),
                    "station": str(row["station"]),
                }
                for predicted, row in zip(selected_predictions, radar_observations)
            ]
        except Exception as exc:
            radar_fit_status = f"failed_radar_refinement: {exc}"
    fit_state = np.asarray(result.x, dtype=float)
    raw_east_arcsec, raw_north_arcsec = residual_components_arcsec(fit_state)
    bias_east_arcsec, bias_north_arcsec = debias_arrays()
    debiased_east_arcsec = raw_east_arcsec - bias_east_arcsec
    debiased_north_arcsec = raw_north_arcsec - bias_north_arcsec
    raw_angular_arcsec = np.sqrt(raw_east_arcsec * raw_east_arcsec + raw_north_arcsec * raw_north_arcsec)
    debiased_angular_arcsec = np.sqrt(
        debiased_east_arcsec * debiased_east_arcsec + debiased_north_arcsec * debiased_north_arcsec
    )
    angular_arcsec = debiased_angular_arcsec
    retained_arcsec = angular_arcsec[fit_mask]
    holdout_arcsec = angular_arcsec[holdout_mask]
    holdout_sigma_arcsec = sigma_arcsec[holdout_mask]
    retained_rms_arcsec = float(np.sqrt(np.mean(retained_arcsec * retained_arcsec)))
    all_obs_rms_arcsec = float(np.sqrt(np.mean(angular_arcsec * angular_arcsec)))
    raw_retained_rms_arcsec = float(np.sqrt(np.mean(raw_angular_arcsec[fit_mask] * raw_angular_arcsec[fit_mask])))
    raw_holdout_rms_arcsec = (
        float(np.sqrt(np.mean(raw_angular_arcsec[holdout_mask] * raw_angular_arcsec[holdout_mask])))
        if int(np.count_nonzero(holdout_mask)) >= 1
        else float("nan")
    )
    debiased_retained_rms_arcsec = retained_rms_arcsec
    debiased_holdout_rms_arcsec = (
        float(np.sqrt(np.mean(debiased_angular_arcsec[holdout_mask] * debiased_angular_arcsec[holdout_mask])))
        if int(np.count_nonzero(holdout_mask)) >= 1
        else float("nan")
    )
    all_raw_rms_arcsec = float(np.sqrt(np.mean(raw_angular_arcsec * raw_angular_arcsec)))
    all_debiased_rms_arcsec = float(np.sqrt(np.mean(debiased_angular_arcsec * debiased_angular_arcsec)))
    bias_norm_arcsec = np.sqrt(bias_east_arcsec * bias_east_arcsec + bias_north_arcsec * bias_north_arcsec)
    debias_parameter_count = int(
        len(debias_model.get("catalog", {}))
        + len(debias_model.get("station", {}))
        + len(debias_model.get("station_catalog", {}))
    )
    if int(np.count_nonzero(holdout_mask)) >= 2:
        normalized_holdout = holdout_arcsec / np.maximum(holdout_sigma_arcsec, 1.0e-300)
        holdout_rms_arcsec = float(np.sqrt(np.mean(holdout_arcsec * holdout_arcsec)))
        holdout_normalized_rms = float(np.sqrt(np.mean(normalized_holdout * normalized_holdout)))
        covariance_inflation = max(1.0, holdout_normalized_rms * holdout_normalized_rms)
        covariance_calibration_status = "heldout_residual_inflated"
    else:
        holdout_rms_arcsec = float("nan")
        holdout_normalized_rms = float("nan")
        covariance_inflation = 1.0
        covariance_calibration_status = "skipped-too-few-heldout-observations"
    od_gate_rms_limit_arcsec = 2.0
    od_holdout_gate_passed = (
        int(np.count_nonzero(holdout_mask)) >= 2
        and math.isfinite(holdout_rms_arcsec)
        and holdout_rms_arcsec <= od_gate_rms_limit_arcsec
    )
    od_fit_gate_passed = math.isfinite(retained_rms_arcsec) and retained_rms_arcsec <= od_gate_rms_limit_arcsec
    branch_position_spread_limit_km = 250_000.0
    branch_velocity_spread_limit_m_s = 2.0
    branch_candidate_rows: list[dict[str, Any]] = []
    branch_cutoff_states: list[Any] = []
    branch_fit_states: list[Any] = []

    def add_branch_candidate(
        *,
        rank: int,
        state: Any,
        score: float,
        fit_rms: float,
        holdout_rms: float,
        all_rms: float,
        source: str,
        neo_override: Any | None = None,
    ) -> None:
        state_arr = np.asarray(state, dtype=float)
        if state_arr.shape != (6,) or not np.all(np.isfinite(state_arr)):
            return
        if any(float(np.linalg.norm(state_arr - existing)) < 1.0e-10 for existing in branch_fit_states):
            return
        branch_fit_states.append(state_arr)
        fit_ok = math.isfinite(float(fit_rms)) and float(fit_rms) <= od_gate_rms_limit_arcsec
        holdout_ok = (not math.isfinite(float(holdout_rms))) or float(holdout_rms) <= od_gate_rms_limit_arcsec
        cutoff_status = "not-run"
        cutoff_state = np.full(6, float("nan"), dtype=float)
        if fit_ok and holdout_ok:
            try:
                cutoff_state = np.asarray(
                    propagate_from_fit_epoch(state_arr, float(cutoff_jd), neo_override=neo_override),
                    dtype=float,
                )
                cutoff_status = "ok" if cutoff_state.shape == (6,) and np.all(np.isfinite(cutoff_state)) else "non-finite"
            except Exception as exc:
                cutoff_status = f"failed: {exc}"
        accepted_for_spread = bool(fit_ok and holdout_ok and cutoff_status == "ok")
        if accepted_for_spread:
            branch_cutoff_states.append(cutoff_state)
        branch_candidate_rows.append(
            {
                "rank": int(rank),
                "source": source,
                "score": float(score),
                "fit_rms_arcsec": float(fit_rms),
                "holdout_rms_arcsec": float(holdout_rms),
                "all_obs_rms_arcsec": float(all_rms),
                "fit_gate_accepted": bool(fit_ok),
                "holdout_gate_accepted": bool(holdout_ok),
                "cutoff_propagation_status": cutoff_status,
                "accepted_for_branch_spread": accepted_for_spread,
                "fit_epoch_state_norm_au": float(np.linalg.norm(state_arr[:3])),
                "fit_epoch_velocity_norm_au_d": float(np.linalg.norm(state_arr[3:])),
                "cutoff_state_norm_au": float(np.linalg.norm(cutoff_state[:3])) if cutoff_status == "ok" else float("nan"),
                "cutoff_velocity_norm_au_d": float(np.linalg.norm(cutoff_state[3:])) if cutoff_status == "ok" else float("nan"),
                "cutoff_state_au_d": [float(value) for value in cutoff_state]
                if cutoff_status == "ok"
                else [],
            }
        )

    add_branch_candidate(
        rank=0,
        state=fit_state,
        score=best_score,
        fit_rms=retained_rms_arcsec,
        holdout_rms=holdout_rms_arcsec,
        all_rms=all_obs_rms_arcsec,
        source="selected_after_outlier_rejection",
    )
    for record in sorted(final_candidate_records, key=lambda row: float(row.get("score", float("inf")))):
        add_branch_candidate(
            rank=int(record.get("rank", len(branch_candidate_rows) + 1)),
            state=record.get("state"),
            score=float(record.get("score", float("nan"))),
            fit_rms=float(record.get("fit_rms_arcsec", float("nan"))),
            holdout_rms=float(record.get("holdout_rms_arcsec", float("nan"))),
            all_rms=float(record.get("all_obs_rms_arcsec", float("nan"))),
            source="pre_outlier_refined_candidate",
        )
    if len(branch_cutoff_states) >= 2:
        branch_arr = np.asarray(branch_cutoff_states, dtype=float)
        pos_diff = branch_arr[:, None, :3] - branch_arr[None, :, :3]
        vel_diff = branch_arr[:, None, 3:] - branch_arr[None, :, 3:]
        branch_position_spread_km = float(np.max(np.linalg.norm(pos_diff, axis=2)) * AU_KM)
        branch_velocity_spread_m_s = float(np.max(np.linalg.norm(vel_diff, axis=2)) * AU_M / SECONDS_PER_DAY)
        branch_reason = "multiple_pre_cutoff_branches_agree_at_cutoff"
    elif len(branch_cutoff_states) == 1:
        branch_position_spread_km = 0.0
        branch_velocity_spread_m_s = 0.0
        branch_reason = "single_accepted_branch_after_preforecast_gates"
    else:
        branch_position_spread_km = float("nan")
        branch_velocity_spread_m_s = float("nan")
        branch_reason = "no_admissible_branch_after_preforecast_gates"
    branch_ambiguity_passed = bool(
        len(branch_cutoff_states) == 1
        or (
            len(branch_cutoff_states) >= 2
            and
            math.isfinite(branch_position_spread_km)
            and branch_position_spread_km <= branch_position_spread_limit_km
            and math.isfinite(branch_velocity_spread_m_s)
            and branch_velocity_spread_m_s <= branch_velocity_spread_limit_m_s
        )
    )
    branch_ambiguity_status = "accepted" if branch_ambiguity_passed else "rejected"
    preforecast_gate_failures: list[str] = []
    selection_station_count = int(selection_diagnostics.get("astrometry_selection_selected_station_count", 0))
    selection_catalog_count = int(selection_diagnostics.get("astrometry_selection_selected_catalog_count", 0))
    selection_source_apparitions = int(
        selection_diagnostics.get("astrometry_selection_source_apparition_count", 0)
    )
    selection_selected_apparitions = int(
        selection_diagnostics.get("astrometry_selection_selected_apparition_count", 0)
    )
    selection_apparition_coverage = float(
        selection_diagnostics.get("astrometry_selection_apparition_coverage_fraction", 0.0)
    )
    selection_diversity_failures: list[str] = []
    if selection_station_count < 2:
        selection_diversity_failures.append("fewer than two selected stations")
    if selection_catalog_count < 1:
        selection_diversity_failures.append("no selected astrometric catalog metadata")
    if selection_source_apparitions >= 2 and selection_selected_apparitions < 2:
        selection_diversity_failures.append("fewer than two selected apparitions")
    if selection_source_apparitions >= 3 and selection_apparition_coverage < 0.80:
        selection_diversity_failures.append("selected apparition coverage below 80 percent")
    if (
        int(max_fit_observations) > 0
        and source_observation_count >= int(max_fit_observations) * 2
        and selection_station_count < min(8, int(len({str(value) for value in obs["station"] if str(value)})))
    ):
        selection_diversity_failures.append("selected station diversity too low for dense source bundle")
    selection_gate_passed = not selection_diversity_failures
    if not selection_gate_passed:
        preforecast_gate_failures.append("astrometry selection diversity")
    if not od_fit_gate_passed:
        preforecast_gate_failures.append("fit RMS")
    if not od_holdout_gate_passed:
        preforecast_gate_failures.append("holdout RMS")
    if not branch_ambiguity_passed:
        preforecast_gate_failures.append("range-branch ambiguity")
        branch_reason = "competing_pre_cutoff_branches_diverge_at_forecast_cutoff"
    od_preforecast_gate_passed = bool(not preforecast_gate_failures)
    od_preforecast_gate_status = "accepted" if od_preforecast_gate_passed else "rejected"
    force_parameter_fit_status = (
        "fixed_sbdb_a1_a2_no_astrometry_supported_force_parameter_fit"
        if include_standard_nongrav
        else "disabled_standard_nongrav_force_model"
    )
    force_parameter_gate_status = "not_applicable-fixed_model"
    force_parameter_gate_failures: list[str] = []
    estimated_force_parameters: dict[str, float] = {}
    force_parameter_uncertainties: dict[str, float] = {}
    force_parameter_trial_metrics: dict[str, Any] = {}
    forecast_force_neo_override: Any | None = None
    joint_state_covariance: Any | None = None
    joint_force_fit_success = False
    if (
        include_standard_nongrav
        and od_preforecast_gate_passed
        and int(np.count_nonzero(fit_mask)) >= 18
        and float(obs_jd[-1] - obs_jd[0]) >= 30.0
    ):
        nominal_force = np.asarray(
            [
                float(neo.physical.non_grav_a1_au_d2 or 0.0),
                float(neo.physical.non_grav_a2_au_d2 or 0.0),
                float(neo.physical.non_grav_a3_au_d2 or 0.0),
            ],
            dtype=float,
        )
        force_scale = np.maximum(np.abs(nominal_force), np.asarray([1.0e-13, 1.0e-13, 1.0e-13], dtype=float))
        force_limit = np.asarray([1.0e-10, 1.0e-10, 1.0e-10], dtype=float)
        fit_bias_east, fit_bias_north = debias_arrays()
        force_fit_mask = fit_mask.copy()
        force_bases = [tangent_basis(row) for row in los[force_fit_mask]]

        def force_trial_neo(params_scaled: Any) -> Any:
            trial = nominal_force + np.asarray(params_scaled, dtype=float) * force_scale
            return _neo_with_non_grav_parameters(neo, float(trial[0]), float(trial[1]), float(trial[2]))

        force_trial_cache: dict[str, Any] = {}

        def evaluate_force_trial(joint_parameters: Any) -> tuple[Any, Any]:
            nonlocal variational_neo, variational_jacobian_status, variational_jacobian_eval_count, variational_jacobian_failure
            joint = np.asarray(joint_parameters, dtype=float)
            cached_joint = force_trial_cache.get("joint")
            if cached_joint is not None and np.array_equal(joint, cached_joint):
                return force_trial_cache["residual"], force_trial_cache["jacobian"]
            row_count = 2 * int(np.count_nonzero(force_fit_mask))
            if joint.shape != (9,) or not np.all(np.isfinite(joint)):
                residual = np.full(row_count, 1.0e6, dtype=float)
                jacobian = np.zeros((row_count, 9), dtype=float)
                force_trial_cache.update(
                    {
                        "joint": joint.copy(),
                        "residual": residual,
                        "jacobian": jacobian,
                    }
                )
                return residual, jacobian
            trial = nominal_force + joint[6:9] * force_scale
            if np.any(np.abs(trial) > force_limit):
                residual = np.full(row_count, 1.0e6, dtype=float)
                jacobian = np.zeros((row_count, 9), dtype=float)
                force_trial_cache.update(
                    {
                        "joint": joint.copy(),
                        "residual": residual,
                        "jacobian": jacobian,
                    }
                )
                return residual, jacobian
            trial_neo = _neo_with_non_grav_parameters(neo, float(trial[0]), float(trial[1]), float(trial[2]))
            variational_neo = trial_neo
            try:
                states, sensitivities = propagate_to_observations_with_force_sensitivities(
                    joint[:6],
                    force_fit_mask,
                    force_scale,
                    max_step_override=float(max_step_days),
                    rtol_override=float(integrator_rtol),
                    atol_override=float(integrator_atol),
                    deadline_monotonic=time.monotonic() + 20.0,
                )
                use_observer = observer[force_fit_mask]
                use_observer_velocity = observer_velocity[force_fit_mask]
                pos = np.asarray(states[:, :3], dtype=float)
                vel = np.asarray(states[:, 3:6], dtype=float)
                emit_pos = pos.copy()
                for _ in range(3):
                    rel_iter = emit_pos - use_observer
                    light_time_days = (
                        np.linalg.norm(rel_iter, axis=1)
                        / max(c_au_d, 1.0e-300)
                    )
                    emit_pos = pos - vel * light_time_days[:, None]
                rel = emit_pos - use_observer
                unit = rel / np.maximum(
                    np.linalg.norm(rel, axis=1)[:, None],
                    1.0e-300,
                )
                pred = _apply_first_order_aberration(
                    unit,
                    use_observer_velocity,
                )
                delta = pred - los[force_fit_mask]
                use_sigma_ra = sigma_ra_arcsec[force_fit_mask]
                use_sigma_dec = sigma_dec_arcsec[force_fit_mask]
                use_sigma_corr = sigma_correlation[force_fit_mask]
                use_bias_east = fit_bias_east[force_fit_mask]
                use_bias_north = fit_bias_north[force_fit_mask]
                out: list[float] = []
                for idx, (east, north) in enumerate(force_bases):
                    east_residual = (
                        float(np.dot(delta[idx], east) * ARCSEC_PER_RAD)
                        - float(use_bias_east[idx])
                    )
                    north_residual = (
                        float(np.dot(delta[idx], north) * ARCSEC_PER_RAD)
                        - float(use_bias_north[idx])
                    )
                    east_normalized = east_residual / max(
                        float(use_sigma_ra[idx]),
                        1.0e-300,
                    )
                    north_normalized = (
                        north_residual / max(float(use_sigma_dec[idx]), 1.0e-300)
                        - float(use_sigma_corr[idx]) * east_normalized
                    ) / math.sqrt(
                        max(1.0 - float(use_sigma_corr[idx]) ** 2, 1.0e-6)
                    )
                    out.append(east_normalized)
                    out.append(north_normalized)
                residual = np.asarray(out, dtype=float)
                jacobian = apparent_residual_jacobian(
                    states,
                    sensitivities,
                    force_fit_mask,
                )
                variational_jacobian_eval_count += 1
                variational_jacobian_status = (
                    "accepted_analytic_state_a1_a2_a3_cached_light_time_aberration"
                )
                variational_jacobian_failure = ""
            except Exception as exc:
                variational_jacobian_failure = str(exc)
                residual = np.full(row_count, 1.0e6, dtype=float)
                jacobian = np.zeros((row_count, 9), dtype=float)
            force_trial_cache.update(
                {
                    "joint": joint.copy(),
                    "residual": residual,
                    "jacobian": jacobian,
                }
            )
            return residual, jacobian

        def force_trial_residuals(joint_parameters: Any) -> Any:
            return evaluate_force_trial(joint_parameters)[0]

        def force_trial_jacobian(joint_parameters: Any) -> Any:
            return evaluate_force_trial(joint_parameters)[1]

        def force_trial_rms(trial_state: Any, trial_neo: Any, mask: Any) -> float:
            east_values, north_values = residual_components_arcsec(trial_state, neo_override=trial_neo)
            bias_east_values, bias_north_values = debias_arrays()
            corrected = np.sqrt((east_values - bias_east_values) ** 2 + (north_values - bias_north_values) ** 2)
            mask_arr = np.asarray(mask, dtype=bool)
            if int(np.count_nonzero(mask_arr)) == 0:
                return float("nan")
            values = corrected[mask_arr]
            return float(np.sqrt(np.mean(values * values)))

        try:
            force_fit = least_squares(
                force_trial_residuals,
                np.concatenate([fit_state, np.zeros(3, dtype=float)]),
                bounds=(
                    np.concatenate([state_lower, np.full(3, -100.0, dtype=float)]),
                    np.concatenate([state_upper, np.full(3, 100.0, dtype=float)]),
                ),
                x_scale=np.concatenate([x_scale, np.ones(3, dtype=float)]),
                loss="soft_l1",
                f_scale=1.0,
                jac=force_trial_jacobian,
                max_nfev=max(12, min(int(fit_max_nfev), 24)),
            )
            trial_state = np.asarray(force_fit.x[:6], dtype=float)
            force_scaled = np.asarray(force_fit.x[6:9], dtype=float)
            force_trial = nominal_force + force_scaled * force_scale
            trial_neo = force_trial_neo(force_scaled)
            trial_fit_rms = force_trial_rms(trial_state, trial_neo, fit_mask)
            trial_holdout_rms = force_trial_rms(trial_state, trial_neo, holdout_mask)
            fit_improvement_fraction = (
                max(0.0, float(retained_rms_arcsec) - float(trial_fit_rms)) / max(float(retained_rms_arcsec), 1.0e-300)
                if math.isfinite(float(retained_rms_arcsec)) and math.isfinite(float(trial_fit_rms))
                else 0.0
            )
            holdout_degradation_fraction = (
                max(0.0, float(trial_holdout_rms) - float(holdout_rms_arcsec)) / max(float(holdout_rms_arcsec), 1.0e-300)
                if math.isfinite(float(holdout_rms_arcsec)) and math.isfinite(float(trial_holdout_rms))
                else 0.0
            )
            jac_force = np.asarray(force_fit.jac, dtype=float)
            force_jacobian_rank = 0
            force_jacobian_condition = float("inf")
            if jac_force.ndim == 2 and jac_force.shape[1] == 9:
                dof_force = max(int(jac_force.shape[0] - jac_force.shape[1]), 1)
                residual_var_force = float(2.0 * force_fit.cost / dof_force)
                _, force_r_factor = np.linalg.qr(jac_force, mode="reduced")
                force_r_inverse = np.linalg.pinv(force_r_factor, rcond=1.0e-12)
                cov_scaled = (
                    force_r_inverse
                    @ force_r_inverse.T
                    * residual_var_force
                )
                force_unc = np.sqrt(np.maximum(np.diag(cov_scaled)[6:9], 0.0)) * force_scale
                singular_force = np.linalg.svd(jac_force, compute_uv=False)
                force_jacobian_rank = int(np.linalg.matrix_rank(jac_force))
                positive_force = singular_force[np.isfinite(singular_force) & (singular_force > 0.0)]
                if len(positive_force) >= 2:
                    force_jacobian_condition = float(np.max(positive_force) / np.min(positive_force))
            else:
                cov_scaled = np.full((9, 9), float("nan"), dtype=float)
                force_unc = np.full(3, float("nan"), dtype=float)
            plausible = bool(np.all(np.isfinite(force_trial)) and np.all(np.abs(force_trial) <= force_limit))
            identifiable = bool(force_jacobian_rank == 9 and force_jacobian_condition <= 1.0e12)
            uncertainty_ok = bool(identifiable and np.all(np.isfinite(force_unc)) and np.all(force_unc <= force_limit))
            improvement_ok = bool(fit_improvement_fraction >= 0.05)
            holdout_ok = bool(
                not math.isfinite(float(holdout_rms_arcsec))
                or (
                    math.isfinite(float(trial_holdout_rms))
                    and float(trial_holdout_rms) <= max(float(holdout_rms_arcsec) * 1.10, od_gate_rms_limit_arcsec)
                )
            )
            force_parameter_trial_metrics = {
                "baseline_fit_rms_arcsec": float(retained_rms_arcsec),
                "trial_fit_rms_arcsec": float(trial_fit_rms),
                "baseline_holdout_rms_arcsec": float(holdout_rms_arcsec),
                "trial_holdout_rms_arcsec": float(trial_holdout_rms),
                "fit_improvement_fraction": float(fit_improvement_fraction),
                "holdout_degradation_fraction": float(holdout_degradation_fraction),
                "physical_limit_abs_au_d2": [float(value) for value in force_limit],
                "success": bool(force_fit.success),
                "status": int(force_fit.status),
                "nfev": int(force_fit.nfev),
                "njev": int(force_fit.njev or 0),
                "optimality": float(force_fit.optimality),
                "message": str(force_fit.message),
                "jacobian_model": "analytic_6x9_state_a1_a2_a3_sensitivity_with_light_time_aberration",
                "jacobian_rank": int(force_jacobian_rank),
                "jacobian_condition_number": float(force_jacobian_condition),
                "parameters_identifiable": bool(identifiable),
                "joint_state_force_dimension": 9,
                "joint_state_delta_norm": float(np.linalg.norm(trial_state - fit_state)),
            }
            estimated_force_parameters = {
                "A1": float(force_trial[0]),
                "A2": float(force_trial[1]),
                "A3": float(force_trial[2]),
            }
            force_parameter_uncertainties = {
                "A1": float(force_unc[0]),
                "A2": float(force_unc[1]),
                "A3": float(force_unc[2]),
            }
            adjustment_failures: list[str] = []
            if not bool(force_fit.success):
                adjustment_failures.append("force trial optimizer did not converge")
            if not plausible:
                adjustment_failures.append("force parameter outside physical plausibility bound")
            if not identifiable:
                adjustment_failures.append("joint state-force Jacobian is rank-deficient or ill-conditioned")
            if not uncertainty_ok:
                adjustment_failures.append("force parameter uncertainty is unavailable or too broad")
            if not holdout_ok:
                adjustment_failures.append("force parameter worsened held-out astrometry")
            force_parameter_trial_metrics["adjustment_gate_failures"] = adjustment_failures
            if not improvement_ok:
                force_parameter_fit_status = "attempted_no_supported_adjustment_fixed_sbdb_retained"
                force_parameter_gate_status = "not_applicable-fixed_model"
                force_parameter_trial_metrics["adjustment_decision"] = "rejected_below_5_percent_improvement"
            elif adjustment_failures:
                force_parameter_gate_failures.extend(adjustment_failures)
                force_parameter_fit_status = "attempted_rejected"
                force_parameter_gate_status = "rejected"
            else:
                force_parameter_fit_status = "attempted_accepted"
                force_parameter_gate_status = "accepted"
                joint_force_fit_success = True
                forecast_force_neo_override = trial_neo
                variational_neo = trial_neo
                fit_state = trial_state
                exact_polish_status = "accepted"
                exact_polish_source = "joint_state_a1_a2_a3_variational_batch"
                exact_polish_nfev = int(force_fit.nfev)
                joint_state_covariance = np.asarray(cov_scaled[:6, :6], dtype=float)
                raw_east_arcsec, raw_north_arcsec = residual_components_arcsec(
                    fit_state,
                    neo_override=forecast_force_neo_override,
                )
                debiased_east_arcsec = raw_east_arcsec - bias_east_arcsec
                debiased_north_arcsec = raw_north_arcsec - bias_north_arcsec
                raw_angular_arcsec = np.sqrt(raw_east_arcsec * raw_east_arcsec + raw_north_arcsec * raw_north_arcsec)
                debiased_angular_arcsec = np.sqrt(
                    debiased_east_arcsec * debiased_east_arcsec + debiased_north_arcsec * debiased_north_arcsec
                )
                angular_arcsec = debiased_angular_arcsec
                retained_arcsec = angular_arcsec[fit_mask]
                holdout_arcsec = angular_arcsec[holdout_mask]
                retained_rms_arcsec = float(np.sqrt(np.mean(retained_arcsec * retained_arcsec)))
                all_obs_rms_arcsec = float(np.sqrt(np.mean(angular_arcsec * angular_arcsec)))
                raw_retained_rms_arcsec = float(np.sqrt(np.mean(raw_angular_arcsec[fit_mask] ** 2)))
                raw_holdout_rms_arcsec = (
                    float(np.sqrt(np.mean(raw_angular_arcsec[holdout_mask] ** 2)))
                    if int(np.count_nonzero(holdout_mask)) >= 1
                    else float("nan")
                )
                debiased_retained_rms_arcsec = retained_rms_arcsec
                debiased_holdout_rms_arcsec = (
                    float(np.sqrt(np.mean(debiased_angular_arcsec[holdout_mask] ** 2)))
                    if int(np.count_nonzero(holdout_mask)) >= 1
                    else float("nan")
                )
                all_raw_rms_arcsec = float(np.sqrt(np.mean(raw_angular_arcsec * raw_angular_arcsec)))
                all_debiased_rms_arcsec = float(np.sqrt(np.mean(debiased_angular_arcsec * debiased_angular_arcsec)))
                holdout_rms_arcsec = debiased_holdout_rms_arcsec
                if int(np.count_nonzero(holdout_mask)) >= 2:
                    normalized_holdout = holdout_arcsec / np.maximum(holdout_sigma_arcsec, 1.0e-300)
                    holdout_normalized_rms = float(np.sqrt(np.mean(normalized_holdout * normalized_holdout)))
                    covariance_inflation = max(1.0, holdout_normalized_rms * holdout_normalized_rms)
                od_fit_gate_passed = math.isfinite(retained_rms_arcsec) and retained_rms_arcsec <= od_gate_rms_limit_arcsec
                od_holdout_gate_passed = (
                    int(np.count_nonzero(holdout_mask)) >= 2
                    and math.isfinite(holdout_rms_arcsec)
                    and holdout_rms_arcsec <= od_gate_rms_limit_arcsec
                )
                add_branch_candidate(
                    rank=-1,
                    state=fit_state,
                    score=float(retained_rms_arcsec + 1.5 * holdout_rms_arcsec),
                    fit_rms=retained_rms_arcsec,
                    holdout_rms=holdout_rms_arcsec,
                    all_rms=all_obs_rms_arcsec,
                    source="joint_state_a1_a2_a3_fit",
                    neo_override=forecast_force_neo_override,
                )
        except Exception as exc:
            force_parameter_fit_status = f"attempted_failed: {exc}"
            force_parameter_gate_status = "rejected"
            force_parameter_gate_failures.append("force parameter trial failed")
    elif include_standard_nongrav and not od_preforecast_gate_passed:
        force_parameter_fit_status = (
            "skipped-preforecast-optical-od-or-range-branch-gate-rejected"
        )
        force_parameter_gate_status = "not_applicable-preforecast-gate-rejected"
    elif include_standard_nongrav:
        force_parameter_fit_status = "skipped-insufficient-arc-for-force-parameter-fit"

    if len(branch_cutoff_states) >= 2:
        branch_arr = np.asarray(branch_cutoff_states, dtype=float)
        branch_position_spread_km = float(
            np.max(np.linalg.norm(branch_arr[:, None, :3] - branch_arr[None, :, :3], axis=2)) * AU_KM
        )
        branch_velocity_spread_m_s = float(
            np.max(np.linalg.norm(branch_arr[:, None, 3:] - branch_arr[None, :, 3:], axis=2))
            * AU_M
            / SECONDS_PER_DAY
        )
        branch_ambiguity_passed = bool(
            branch_position_spread_km <= branch_position_spread_limit_km
            and branch_velocity_spread_m_s <= branch_velocity_spread_limit_m_s
        )
        branch_reason = (
            "multiple_pre_cutoff_branches_agree_at_cutoff"
            if branch_ambiguity_passed
            else "competing_pre_cutoff_branches_diverge_at_forecast_cutoff"
        )
    elif len(branch_cutoff_states) == 1:
        branch_position_spread_km = 0.0
        branch_velocity_spread_m_s = 0.0
        branch_ambiguity_passed = True
        branch_reason = "single_accepted_branch_after_preforecast_gates"
    else:
        branch_position_spread_km = float("nan")
        branch_velocity_spread_m_s = float("nan")
        branch_ambiguity_passed = False
        branch_reason = "no_admissible_branch_after_preforecast_gates"
    branch_ambiguity_status = "accepted" if branch_ambiguity_passed else "rejected"

    preforecast_gate_failures = []
    if not selection_gate_passed:
        preforecast_gate_failures.append("astrometry selection diversity")
    if not od_fit_gate_passed:
        preforecast_gate_failures.append("fit RMS")
    if not od_holdout_gate_passed:
        preforecast_gate_failures.append("holdout RMS")
    if not branch_ambiguity_passed:
        preforecast_gate_failures.append("range-branch ambiguity")
    od_preforecast_gate_passed = not preforecast_gate_failures
    od_preforecast_gate_status = "accepted" if od_preforecast_gate_passed else "rejected"

    condition = float("nan")
    covariance_diag = [float("nan")] * 6
    covariance_matrix: list[list[float]] = [[float("nan")] * 6 for _ in range(6)]
    fit_covariance_diag = [float("nan")] * 6
    fit_covariance_matrix: list[list[float]] = [[float("nan")] * 6 for _ in range(6)]
    covariance_transition_status = "skipped-no-finite-fit-covariance"
    covariance_transition_condition = float("nan")
    square_root_information_status = "not-run"
    square_root_information_rank = 0
    square_root_information_min_singular = float("nan")
    fit_to_cutoff_status = "not-run"
    try:
        singular = np.linalg.svd(np.asarray(result.jac, dtype=float), compute_uv=False)
        finite = singular[np.isfinite(singular) & (singular > 0.0)]
        if len(finite) >= 2:
            condition = float(np.max(finite) / np.min(finite))
        jac = np.asarray(result.jac, dtype=float)
        dof = max(int(jac.shape[0] - jac.shape[1]), 1)
        residual_var = float(2.0 * result.cost / dof)
        if joint_state_covariance is not None:
            covariance = np.asarray(joint_state_covariance, dtype=float) * float(covariance_inflation)
            square_root_information_status = "accepted_joint_state_force_covariance"
            square_root_information_rank = int(np.linalg.matrix_rank(jac))
        else:
            _, r_factor = np.linalg.qr(jac, mode="reduced")
            r_singular = np.linalg.svd(r_factor, compute_uv=False)
            tolerance = (
                float(np.max(r_singular)) * max(r_factor.shape) * np.finfo(float).eps
                if len(r_singular)
                else float("inf")
            )
            square_root_information_rank = int(np.count_nonzero(r_singular > tolerance))
            square_root_information_min_singular = (
                float(np.min(r_singular[r_singular > tolerance]))
                if square_root_information_rank
                else 0.0
            )
            r_inverse = np.linalg.pinv(r_factor, rcond=max(tolerance, 1.0e-15))
            covariance = (
                r_inverse
                @ r_inverse.T
                * residual_var
                * float(covariance_inflation)
            )
            square_root_information_status = (
                "accepted_qr_square_root_information"
                if square_root_information_rank >= 6
                else "rejected_rank_deficient_qr_information"
            )
        fit_covariance_diag = [float(value) for value in np.diag(covariance)]
        fit_covariance_matrix = [[float(value) for value in row] for row in covariance]
    except Exception:
        condition = float("nan")
        covariance = np.full((6, 6), float("nan"), dtype=float)
    try:
        cutoff_state = propagate_from_fit_epoch(fit_state, float(cutoff_jd), neo_override=forecast_force_neo_override)
        fit_to_cutoff_status = "ok"
    except Exception as exc:
        raise SourceError(f"Tier C failed to propagate fitted astrometric state to forecast cutoff: {exc}") from exc
    cov_fit = np.asarray(covariance, dtype=float)
    if cov_fit.shape == (6, 6) and np.all(np.isfinite(cov_fit)):
        try:
            covariance_step = max(float(max_step_days), 8.0)
            covariance_rtol = max(float(integrator_rtol), 1.0e-8)
            covariance_atol = max(float(integrator_atol), 1.0e-10)
            _, stm = propagate_state_between_with_stm(
                fit_state,
                fit_epoch_jd,
                float(cutoff_jd),
                max_step_override=covariance_step,
                rtol_override=covariance_rtol,
                atol_override=covariance_atol,
            )
            covariance_cutoff = stm @ cov_fit @ stm.T
            covariance_cutoff = 0.5 * (covariance_cutoff + covariance_cutoff.T)
            covariance_diag = [float(value) for value in np.diag(covariance_cutoff)]
            covariance_matrix = [[float(value) for value in row] for row in covariance_cutoff]
            singular_stm = np.linalg.svd(stm, compute_uv=False)
            finite_stm = singular_stm[np.isfinite(singular_stm) & (singular_stm > 0.0)]
            if len(finite_stm) >= 2:
                covariance_transition_condition = float(np.max(finite_stm) / np.min(finite_stm))
            covariance_transition_status = "stm_variational_state_transition_to_cutoff"
        except Exception as exc:
            covariance_transition_status = f"skipped-state-transition-failed: {exc}"
    predicted_unit, light_time_days, topocentric_range_au = predict_unit_with_metadata(fit_state)
    residual_rows: list[dict[str, Any]] = []
    residual_east: list[float] = []
    residual_north: list[float] = []
    for index, observed_unit in enumerate(los):
        east_arcsec = float(raw_east_arcsec[index])
        north_arcsec = float(raw_north_arcsec[index])
        debiased_east = float(debiased_east_arcsec[index])
        debiased_north = float(debiased_north_arcsec[index])
        residual_east.append(debiased_east)
        residual_north.append(debiased_north)
        residual_rows.append(
            {
                "source_index": int(selected_indices[index]) if index < len(selected_indices) else int(index),
                "jd_tdb": float(obs_jd[index]),
                "obsid": str(obs["obsid"][index]),
                "station": str(obs["station"][index]),
                "astcat": str(obs["astcat"][index]),
                "fit_role": (
                    "holdout"
                    if bool(holdout_mask[index])
                    else "retained"
                    if bool(fit_mask[index])
                    else "rejected"
                ),
                "sigma_arcsec": float(sigma_arcsec[index]),
                "residual_arcsec": float(angular_arcsec[index]),
                "residual_raw_arcsec": float(raw_angular_arcsec[index]),
                "residual_debiased_arcsec": float(debiased_angular_arcsec[index]),
                "residual_east_arcsec": east_arcsec,
                "residual_north_arcsec": north_arcsec,
                "residual_debiased_east_arcsec": debiased_east,
                "residual_debiased_north_arcsec": debiased_north,
                "debias_east_arcsec": float(bias_east_arcsec[index]),
                "debias_north_arcsec": float(bias_north_arcsec[index]),
                "light_time_days": float(light_time_days[index]),
                "topocentric_range_au": float(topocentric_range_au[index]),
                "retained_for_fit": bool(fit_mask[index]),
                "held_out": bool(holdout_mask[index]),
                "rejected": bool(train_mask[index] and not fit_mask[index]),
            }
        )
    station_summaries: list[dict[str, Any]] = []
    for station_name in sorted({str(value) for value in obs["station"] if str(value)}):
        station_mask = np.asarray([str(value) == station_name for value in obs["station"]], dtype=bool)
        station_residuals = angular_arcsec[station_mask]
        station_raw_residuals = raw_angular_arcsec[station_mask]
        if len(station_residuals) == 0:
            continue
        station_summaries.append(
            {
                "station": station_name,
                "count": int(len(station_residuals)),
                "retained_count": int(np.count_nonzero(fit_mask & station_mask)),
                "holdout_count": int(np.count_nonzero(holdout_mask & station_mask)),
                "rms_arcsec": float(np.sqrt(np.mean(station_residuals * station_residuals))),
                "raw_rms_arcsec": float(np.sqrt(np.mean(station_raw_residuals * station_raw_residuals))),
                "max_abs_arcsec": float(np.max(np.abs(station_residuals))),
            }
        )
    geometry_models = sorted({str(value) for value in obs["observer_geometry"] if str(value)})
    observer_kernel_fingerprints = [
        str(value).strip()
        for value in obs.get("observer_kernel_set_sha256", [])
    ]
    spice_geometry_used = any(
        "spice" in model.lower() for model in geometry_models
    )
    nonempty_kernel_fingerprints = {
        value for value in observer_kernel_fingerprints if value
    }
    observer_kernel_provenance_status = (
        "accepted"
        if spice_geometry_used
        and observer_kernel_fingerprints
        and all(observer_kernel_fingerprints)
        and len(nonempty_kernel_fingerprints) == 1
        else "rejected-missing-or-mixed-spice-kernel-fingerprint"
        if spice_geometry_used
        else "not_applicable_non_spice_geometry"
    )
    geometry_validation_status = (
        "accepted"
        if geometry_models
        and np.all(np.isfinite(observer))
        and np.all(np.isfinite(observer_velocity))
        and np.all(np.isfinite(light_time_days))
        and float(np.max(light_time_days)) > 0.0
        and (
            not spice_geometry_used
            or observer_kernel_provenance_status == "accepted"
        )
        else "rejected"
    )
    ephemeris_manifest: dict[str, Any] = {}
    ephemeris_consistency_failures: list[str] = []
    for body_name, body in sorted(perturbers.items()):
        body_jd = np.asarray(body.get("jd_tdb", []), dtype=float)
        body_positions = np.asarray(body.get("positions_au", []), dtype=float)
        body_velocities = np.asarray(body.get("velocities_au_d", []), dtype=float)
        source = str(body.get("source", "")).strip()
        valid = bool(
            source
            and len(body_jd) >= 2
            and body_positions.shape == (len(body_jd), 3)
            and body_velocities.shape == (len(body_jd), 3)
            and np.all(np.isfinite(body_jd))
            and np.all(np.isfinite(body_positions))
            and np.all(np.isfinite(body_velocities))
            and np.all(np.diff(body_jd) > 0.0)
        )
        if not valid:
            ephemeris_consistency_failures.append(str(body_name))
        digest = hashlib.sha256()
        if valid:
            digest.update(np.ascontiguousarray(body_jd, dtype=np.float64).tobytes())
            digest.update(np.ascontiguousarray(body_positions, dtype=np.float64).tobytes())
            digest.update(np.ascontiguousarray(body_velocities, dtype=np.float64).tobytes())
        ephemeris_manifest[str(body_name)] = {
            "command": str(body.get("command", "")),
            "source": source,
            "source_version": str(body.get("source_version", "")),
            "sample_count": int(len(body_jd)),
            "jd_min": float(np.min(body_jd)) if len(body_jd) else float("nan"),
            "jd_max": float(np.max(body_jd)) if len(body_jd) else float("nan"),
            "sha256": digest.hexdigest() if valid else "",
            "valid": valid,
        }
    ephemeris_consistency_status = (
        "accepted" if ephemeris_manifest and not ephemeris_consistency_failures else "rejected"
    )
    rejected_indices = [int(index) for index in np.flatnonzero(train_mask & ~fit_mask)]
    heldout_indices = [int(index) for index in np.flatnonzero(holdout_mask)]
    station_count = int(len({str(value) for value in obs["station"] if str(value)}))
    diagnostics = {
        "astrometry_csv": str(obs["path"]),
        "astrometry_source_kind": "external_astrometry_csv",
        "astrometry_source_observation_count": source_observation_count,
        "astrometry_fit_observation_cap": int(max_fit_observations),
        "astrometry_fit_selected_source_indices": selected_indices,
        "astrometry_selection_gate_status": "accepted" if selection_gate_passed else "rejected",
        "astrometry_selection_gate_failures": selection_diversity_failures,
        "astrometry_observation_count": int(len(obs_jd)),
        "astrometry_fit_training_candidate_count": int(np.count_nonzero(train_mask)),
        "astrometry_fit_training_count": int(np.count_nonzero(fit_mask)),
        "astrometry_fit_holdout_count": int(np.count_nonzero(holdout_mask)),
        "astrometry_fit_holdout_indices": heldout_indices,
        "astrometry_fit_holdout_obsids": [str(obs["obsid"][index]) for index in heldout_indices],
        "astrometry_fit_holdout_stations": [str(obs["station"][index]) for index in heldout_indices],
        "astrometry_fit_retained_count": int(np.count_nonzero(fit_mask)),
        "astrometry_fit_rejected_count": int(np.count_nonzero(train_mask & ~fit_mask)),
        "astrometry_fit_rejected_indices": rejected_indices,
        "astrometry_fit_rejected_obsids": [str(obs["obsid"][index]) for index in rejected_indices],
        "astrometry_fit_rejected_stations": [str(obs["station"][index]) for index in rejected_indices],
        "astrometry_arc_days": float(obs_jd[-1] - obs_jd[0]),
        "astrometry_first_jd_tdb": float(obs_jd[0]),
        "astrometry_last_jd_tdb": float(obs_jd[-1]),
        "astrometry_fit_epoch_jd_tdb": float(fit_epoch_jd),
        "astrometry_forecast_cutoff_jd_tdb": float(cutoff_jd),
        "astrometry_fit_epoch_to_cutoff_days": float(cutoff_jd - fit_epoch_jd),
        "astrometry_fit_to_cutoff_propagation_status": fit_to_cutoff_status,
        "astrometry_fit_model": "staged_robust_nbody_topocentric_angular_od_with_light_time_aberration_exact_forecast_polish_and_holdout_covariance_calibration",
        "astrometry_fit_initial_guess_source": "observation_only_range_grid_multistart",
        "astrometry_uses_horizons_seed": False,
        "astrometry_fit_force_model": "same_nbody_force_model_as_forecast",
        "astrometry_force_parameter_fit_status": force_parameter_fit_status,
        "astrometry_force_parameter_gate_status": force_parameter_gate_status,
        "astrometry_force_parameter_gate_failures": force_parameter_gate_failures,
        "astrometry_force_parameters_estimated_au_d2": estimated_force_parameters,
        "astrometry_force_parameters_uncertainty_au_d2": force_parameter_uncertainties,
        "astrometry_force_parameter_trial_metrics": force_parameter_trial_metrics,
        "astrometry_force_parameters_applied_to_forecast": bool(forecast_force_neo_override is not None),
        "astrometry_force_parameters_fixed_au_d2": {
            "A1": float(neo.physical.non_grav_a1_au_d2 or 0.0),
            "A2": float(neo.physical.non_grav_a2_au_d2 or 0.0),
            "A3": float(neo.physical.non_grav_a3_au_d2 or 0.0),
        },
        "tier_c_plus_radar_status": radar_fit_status,
        "tier_c_plus_radar_trust_claim": (
            "radar-assisted Tier C+ evaluated separately from optical-only Tier C"
            if radar_csv is not None
            else "not evaluated; optical-only Tier C remains separate from radar-assisted Tier C+"
        ),
        "tier_c_plus_radar_csv": str(radar_csv) if radar_csv is not None else "",
        "tier_c_plus_radar_observation_count": int(len(radar_fit_rows)),
        "tier_c_plus_radar_normalized_rms": float(radar_fit_rms_normalized),
        "tier_c_plus_radar_residual_rows": radar_fit_rows,
        "tier_c_plus_radar_measurement_model": "iterated_one_way_bounce_epoch_range_and_range_rate",
        "astrometry_fit_solver": (
            "staged_variational_equation_batch_least_squares_with_analytic_force_light_time_aberration_partials"
            if variational_jacobian_status.startswith("accepted_analytic")
            else "staged_scipy_least_squares_differential_correction_with_exact_forecast_model_polish"
        ),
        "astrometry_fit_variational_equations_status": variational_jacobian_status,
        "astrometry_fit_variational_equations_failure": variational_jacobian_failure,
        "astrometry_fit_variational_jacobian_eval_count": int(variational_jacobian_eval_count),
        "astrometry_fit_variational_failed_trial_state_count": int(
            variational_failed_trial_state_count
        ),
        "astrometry_fit_jacobian_model": "analytic_nbody_gr_nongrav_stm_plus_iterated_light_time_and_aberration_partials",
        "astrometry_fit_acceleration_strategy": "coarse_short_arc_to_exact_forecast_model_polish",
        "astrometry_fit_exact_polish_status": exact_polish_status,
        "astrometry_fit_exact_polish_source": exact_polish_source,
        "astrometry_fit_exact_polish_nfev": int(exact_polish_nfev),
        "astrometry_fit_exact_polish_baseline_robust_objective": float(baseline_exact_objective),
        "astrometry_fit_exact_polish_candidate_robust_objective": float(candidate_exact_objective),
        "astrometry_fit_exact_polish_baseline_mean_square": float(baseline_exact_rms_objective),
        "astrometry_fit_exact_polish_candidate_mean_square": float(candidate_exact_rms_objective),
        "astrometry_fit_exact_polish_max_step_days": float(max_step_days),
        "astrometry_fit_exact_polish_rtol": float(integrator_rtol),
        "astrometry_fit_exact_polish_atol": float(integrator_atol),
        "astrometry_fit_integrator_consistency_status": "accepted" if exact_polish_status == "accepted" else "rejected",
        "astrometry_fit_stage_plan": stage_plan,
        "astrometry_fit_stage_count": int(len(stage_plan)),
        "astrometry_fit_rejection_history": rejection_history,
        "astrometry_preforecast_gate_status": od_preforecast_gate_status,
        "astrometry_preforecast_gate_passed": bool(od_preforecast_gate_passed),
        "astrometry_preforecast_gate_failures": preforecast_gate_failures,
        "astrometry_preforecast_gate_fit_rms_limit_arcsec": float(od_gate_rms_limit_arcsec),
        "astrometry_preforecast_gate_holdout_rms_limit_arcsec": float(od_gate_rms_limit_arcsec),
        "astrometry_holdout_validation_status": "accepted" if od_holdout_gate_passed else "rejected",
        "astrometry_branch_ambiguity_status": branch_ambiguity_status,
        "astrometry_branch_ambiguity_reason": branch_reason,
        "astrometry_branch_candidate_count": int(len(branch_candidate_rows)),
        "astrometry_branch_accepted_count": int(len(branch_cutoff_states)),
        "astrometry_branch_cutoff_position_spread_km": float(branch_position_spread_km),
        "astrometry_branch_cutoff_velocity_spread_m_s": float(branch_velocity_spread_m_s),
        "astrometry_branch_cutoff_position_spread_limit_km": float(branch_position_spread_limit_km),
        "astrometry_branch_cutoff_velocity_spread_limit_m_s": float(branch_velocity_spread_limit_m_s),
        "astrometry_branch_candidate_summaries": branch_candidate_rows,
        "tier_c_forecast_trust_status": "accepted" if od_preforecast_gate_passed else "rejected-before-forecast-trust",
        "astrometry_light_time_model": "iterative_first_order_retarded_position",
        "astrometry_aberration_model": "first_order_observer_velocity_transverse_aberration",
        "astrometry_observer_geometry_source": "precomputed_topocentric_observer_vectors_from_astrometry_csv",
        "astrometry_observer_geometry_models": geometry_models,
        "astrometry_observer_kernel_provenance_status": observer_kernel_provenance_status,
        "astrometry_observer_kernel_set_sha256": (
            next(iter(nonempty_kernel_fingerprints))
            if len(nonempty_kernel_fingerprints) == 1
            else ""
        ),
        "astrometry_ephemeris_consistency_status": ephemeris_consistency_status,
        "astrometry_ephemeris_consistency_failures": ephemeris_consistency_failures,
        "astrometry_ephemeris_manifest": ephemeris_manifest,
        "astrometry_ephemeris_consistency_controls": {
            "frame": frame,
            "perturber_names": sorted(str(name) for name in perturbers),
            "observer_geometry_models": geometry_models,
            "future_asteroid_state_use": "validation_only",
        },
        "astrometry_geometry_validation_status": geometry_validation_status,
        "astrometry_light_time_days_median": float(np.median(light_time_days)),
        "astrometry_light_time_days_max": float(np.max(light_time_days)),
        "astrometry_topocentric_range_au_median": float(np.median(topocentric_range_au)),
        "astrometry_topocentric_range_au_min": float(np.min(topocentric_range_au)),
        "astrometry_topocentric_range_au_max": float(np.max(topocentric_range_au)),
        "astrometry_observer_velocity_source": str(obs["observer_velocity_source"]),
        "astrometry_weighting_model": "reported_ADES_RMS_or_precision_with_catalog_date_floor_station_catalog_quality",
        "astrometry_weight_sigma_arcsec_median": float(np.median(sigma_arcsec)),
        "astrometry_weight_sigma_arcsec_min": float(np.min(sigma_arcsec)),
        "astrometry_weight_ra_sigma_arcsec_median": float(np.median(sigma_ra_arcsec)),
        "astrometry_weight_dec_sigma_arcsec_median": float(np.median(sigma_dec_arcsec)),
        "astrometry_weight_correlation_abs_max": float(np.max(np.abs(sigma_correlation))),
        "astrometry_weighting_covariance_model": "ADES_per_axis_correlated_tangent_plane_whitening",
        "astrometry_station_count": station_count,
        "astrometry_catalogs": sorted({str(value) for value in obs["astcat"] if str(value)}),
        "astrometry_debias_status": str(debias_model.get("status", "")),
        "astrometry_debias_model": debias_model,
        "astrometry_debias_parameter_count": int(debias_parameter_count),
        "astrometry_debias_catalog_parameter_count": int(len(debias_model.get("catalog", {}))),
        "astrometry_debias_station_parameter_count": int(len(debias_model.get("station", {}))),
        "astrometry_debias_station_catalog_parameter_count": int(len(debias_model.get("station_catalog", {}))),
        "astrometry_debias_max_abs_arcsec": float(np.max(bias_norm_arcsec)) if len(bias_norm_arcsec) else 0.0,
        "astrometry_residual_east_rms_arcsec": float(np.sqrt(np.mean(np.asarray(residual_east, dtype=float) ** 2))),
        "astrometry_residual_north_rms_arcsec": float(np.sqrt(np.mean(np.asarray(residual_north, dtype=float) ** 2))),
        "astrometry_residual_station_summary": station_summaries,
        "astrometry_residual_diagnostics_by_structure": {
            "by_station": station_summaries,
            "by_catalog": [
                {
                    "catalog": catalog_name,
                    "count": int(np.count_nonzero(np.asarray([str(value) == catalog_name for value in obs["astcat"]], dtype=bool))),
                    "raw_rms_arcsec": float(
                        np.sqrt(
                            np.mean(
                                raw_angular_arcsec[np.asarray([str(value) == catalog_name for value in obs["astcat"]], dtype=bool)]
                                ** 2
                            )
                        )
                    ),
                    "debiased_rms_arcsec": float(
                        np.sqrt(
                            np.mean(
                                angular_arcsec[np.asarray([str(value) == catalog_name for value in obs["astcat"]], dtype=bool)]
                                ** 2
                            )
                        )
                    ),
                }
                for catalog_name in sorted({str(value) for value in obs["astcat"] if str(value)})
            ],
        },
        "astrometry_residual_table_rows": residual_rows,
        "astrometry_outlier_rejection_limit_arcsec": float(rejection_limit),
        "astrometry_fit_success": bool(result.success or joint_force_fit_success),
        "astrometry_fit_status": int(result.status),
        "astrometry_fit_message": str(result.message),
        "astrometry_fit_cost": float(result.cost),
        "astrometry_fit_nfev": int(result.nfev),
        "astrometry_joint_state_force_fit_success": bool(joint_force_fit_success),
        "astrometry_fit_coarse_step_days": float(coarse_fit_step_days),
        "astrometry_fit_integrator_method": str(fit_integrator_method),
        "astrometry_forecast_integrator_method": str(integrator_method),
        "astrometry_fit_coarse_rtol": float(coarse_fit_rtol),
        "astrometry_fit_coarse_atol": float(coarse_fit_atol),
        "astrometry_fit_polish_step_days": float(polish_fit_step_days),
        "astrometry_fit_polish_rtol": float(polish_fit_rtol),
        "astrometry_fit_polish_atol": float(polish_fit_atol),
        "astrometry_fit_stage_timing_seconds": {
            "endpoint_shooting": float(shooting_elapsed_seconds),
            "short_arc_and_multi_apparition_screen": float(
                branch_discovery_elapsed_seconds
            ),
            "full_pre_cutoff": float(full_arc_elapsed_seconds),
            "final_refinement": float(final_refinement_elapsed_seconds),
        },
        "astrometry_fit_multi_apparition_screen_method": (
            "single_state_only_nbody_forward_score_after_short_arc_fit"
            if fit_integrator_method == "DOP853"
            else "rk4_differential_correction"
        ),
        "astrometry_fit_multi_apparition_screen_timeout_seconds": (
            8.0 if fit_integrator_method == "DOP853" else 0.0
        ),
        "astrometry_fit_branch_discovery_count": int(len(discovery_results)),
        "astrometry_fit_branch_discovery_records": [
            {
                "seed_rank": int(record["seed_rank"]),
                "multi_apparition_score": float(record["score"]),
                "multi_apparition_nfev": int(record["nfev"]),
                "latest_topocentric_range_au": float(
                    record["latest_topocentric_range_au"]
                ),
                "range_bin": int(record["range_bin"]),
                "promoted_to_full_arc": bool(record["promoted"]),
                "promotion_reason": str(record["promotion_reason"]),
            }
            for record in discovery_results
        ],
        "astrometry_fit_branch_promotion_method": (
            "best_multi_apparition_candidate_per_log_range_bin_then_score"
        ),
        "astrometry_fit_branch_range_bin_factor": float(range_bin_factor),
        "astrometry_fit_full_arc_promoted_count": int(len(promoted_records)),
        "astrometry_fit_full_arc_completed_count": int(len(coarse_results)),
        "astrometry_fit_coarse_seed_evaluations": int(len(coarse_results)),
        "astrometry_fit_coarse_best_cost": float(min((row[0] for row in coarse_results), default=float("nan"))),
        "astrometry_fit_coarse_max_nfev": int(coarse_pass_nfev),
        "astrometry_fit_short_stage_max_nfev": int(short_pass_nfev),
        "astrometry_fit_multi_stage_max_nfev": int(multi_pass_nfev),
        "astrometry_fit_final_refined_seed_count": int(final_refined_seed_count),
        "astrometry_fit_final_max_nfev": int(final_pass_nfev),
        "astrometry_fit_rms_arcsec": retained_rms_arcsec,
        "astrometry_fit_all_obs_rms_arcsec": all_obs_rms_arcsec,
        "astrometry_fit_holdout_rms_arcsec": holdout_rms_arcsec,
        "astrometry_fit_raw_rms_arcsec": raw_retained_rms_arcsec,
        "astrometry_fit_raw_all_obs_rms_arcsec": all_raw_rms_arcsec,
        "astrometry_fit_raw_holdout_rms_arcsec": raw_holdout_rms_arcsec,
        "astrometry_fit_debiased_rms_arcsec": debiased_retained_rms_arcsec,
        "astrometry_fit_debiased_all_obs_rms_arcsec": all_debiased_rms_arcsec,
        "astrometry_fit_debiased_holdout_rms_arcsec": debiased_holdout_rms_arcsec,
        "astrometry_fit_holdout_normalized_rms": holdout_normalized_rms,
        "astrometry_fit_max_arcsec": float(np.max(np.abs(retained_arcsec))),
        "astrometry_fit_all_obs_max_arcsec": float(np.max(np.abs(angular_arcsec))),
        "astrometry_fit_condition_number": condition,
        "astrometry_square_root_information_status": square_root_information_status,
        "astrometry_square_root_information_rank": int(square_root_information_rank),
        "astrometry_square_root_information_min_singular": float(square_root_information_min_singular),
        "astrometry_covariance_calibration_status": covariance_calibration_status,
        "astrometry_covariance_inflation_factor": float(covariance_inflation),
        "astrometry_fit_state_covariance_diag": fit_covariance_diag,
        "astrometry_fit_state_covariance_matrix": fit_covariance_matrix,
        "astrometry_fit_state_covariance_epoch_jd_tdb": float(fit_epoch_jd),
        "astrometry_state_covariance_transition_status": covariance_transition_status,
        "astrometry_state_covariance_transition_condition_number": covariance_transition_condition,
        "astrometry_state_covariance_diag": covariance_diag,
        "astrometry_state_covariance_matrix": covariance_matrix,
        "astrometry_state_covariance_epoch_jd_tdb": float(cutoff_jd),
        "astrometry_state_covariance_units": "au,au,au,au_per_day,au_per_day,au_per_day",
        "tier_c_preforecast_failure_decomposition": {
            "od_residual_failure": bool(not od_fit_gate_passed or not od_holdout_gate_passed),
            "branch_ambiguity": bool(not branch_ambiguity_passed),
            "force_model_drift": force_parameter_gate_status,
            "close_approach_sensitivity": "evaluated_by_forecast_gates_after_propagation",
            "cad_anchor_mismatch": "evaluated_by_forecast_gates_after_propagation",
        },
    }
    diagnostics.update(selection_diagnostics)
    diagnostics.update(holdout_group_diagnostics)
    diagnostics.update(seed_diagnostics)
    diagnostics["astrometry_state_convention_status"] = astrometry_convention_diagnostics[
        "state_convention_status"
    ]
    diagnostics["astrometry_state_convention_metadata_status"] = (
        "accepted-explicit"
        if bool(obs.get("state_metadata_explicit"))
        else "rejected-inferred-legacy-metadata"
    )
    diagnostics["astrometry_state_convention_contract"] = astrometry_convention_diagnostics
    diagnostics["astrometry_fit_accepted_despite_status"] = False
    diagnostics["astrometry_fit_failure_reason"] = (
        "" if bool(diagnostics["astrometry_fit_success"]) else str(result.message)
    )
    return cutoff_state, diagnostics


def write_synthetic_tier_c_astrometry_csv(
    path: Path,
    cutoff_jd: float,
    state_at_cutoff_au_d: Iterable[float],
    observation_count: int = 48,
    arc_days: float = 160.0,
    station_count: int = 6,
    sigma_arcsec: float = 0.10,
    noise_arcsec: float = 0.0,
) -> Path:
    """Write deterministic synthetic topocentric astrometry for OD recovery tests."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = np.asarray(list(state_at_cutoff_au_d), dtype=float)
    if state.shape != (6,):
        raise SourceError("synthetic OD truth state must have six components")
    count = max(8, int(observation_count))
    stations = max(2, int(station_count))
    cutoff = float(cutoff_jd)
    arc = max(float(arc_days), 2.0)
    c_au_d = C_M_S * SECONDS_PER_DAY / AU_M
    jds = np.linspace(cutoff - arc, cutoff - 1.0, count)
    omega = 2.0 * math.pi / 365.256363004

    def object_position(jd_value: float) -> Any:
        dt_days = float(jd_value) - cutoff
        return state[:3] + state[3:] * dt_days

    def observer_state(row_index: int, jd_value: float) -> tuple[Any, Any]:
        phase = omega * (float(jd_value) - cutoff) + 2.0 * math.pi * (row_index % stations) / stations
        wobble = 0.37 * math.sin(0.11 * row_index)
        radius_x = 0.16 + 0.015 * math.sin(row_index)
        radius_y = 0.13 + 0.010 * math.cos(0.7 * row_index)
        radius_z = 0.035
        x = radius_x * math.cos(phase + wobble)
        y = radius_y * math.sin(phase - 0.5 * wobble)
        z = radius_z * math.sin(0.53 * phase + 0.2 * row_index)
        vx = -radius_x * omega * math.sin(phase + wobble)
        vy = radius_y * omega * math.cos(phase - 0.5 * wobble)
        vz = radius_z * 0.53 * omega * math.cos(0.53 * phase + 0.2 * row_index)
        return np.asarray([x, y, z], dtype=float), np.asarray([vx, vy, vz], dtype=float)

    rows: list[dict[str, Any]] = []
    for index, jd_value in enumerate(jds):
        observer, observer_velocity = observer_state(index, float(jd_value))
        receive_pos = object_position(float(jd_value))
        emit_pos = receive_pos.copy()
        for _ in range(4):
            rel_iter = emit_pos - observer
            light_time_days = float(np.linalg.norm(rel_iter)) / max(c_au_d, 1.0e-300)
            emit_pos = object_position(float(jd_value) - light_time_days)
        rel = emit_pos - observer
        unit = rel / max(float(np.linalg.norm(rel)), 1.0e-300)
        apparent = _apply_first_order_aberration(unit.reshape(1, 3), observer_velocity.reshape(1, 3))[0]
        if float(noise_arcsec) > 0.0:
            ref = np.asarray([0.0, 0.0, 1.0], dtype=float)
            if abs(float(np.dot(ref, apparent))) > 0.92:
                ref = np.asarray([0.0, 1.0, 0.0], dtype=float)
            east = np.cross(ref, apparent)
            east = east / max(float(np.linalg.norm(east)), 1.0e-300)
            north = np.cross(apparent, east)
            north = north / max(float(np.linalg.norm(north)), 1.0e-300)
            deterministic_noise = (
                math.sin(1.7 * index) * east + math.cos(2.3 * index) * north
            ) * (float(noise_arcsec) / ARCSEC_PER_RAD)
            apparent = apparent + deterministic_noise
            apparent = apparent / max(float(np.linalg.norm(apparent)), 1.0e-300)
        ra_deg, dec_deg = _ra_dec_from_ecliptic_unit(apparent)
        rows.append(
            {
                "jd_tdb": f"{float(jd_value):.9f}",
                "date_tdb": _jd_to_iso_date(float(jd_value)),
                "ra_deg": f"{ra_deg:.12f}",
                "dec_deg": f"{dec_deg:.12f}",
                "observer_x_au": f"{float(observer[0]):.15e}",
                "observer_y_au": f"{float(observer[1]):.15e}",
                "observer_z_au": f"{float(observer[2]):.15e}",
                "observer_vx_au_d": f"{float(observer_velocity[0]):.15e}",
                "observer_vy_au_d": f"{float(observer_velocity[1]):.15e}",
                "observer_vz_au_d": f"{float(observer_velocity[2]):.15e}",
                "sigma_arcsec": f"{float(sigma_arcsec):.6g}",
                "rms_ra_arcsec": f"{float(sigma_arcsec):.6g}",
                "rms_dec_arcsec": f"{float(sigma_arcsec):.6g}",
                "precision_ra_arcsec": f"{float(sigma_arcsec):.6g}",
                "precision_dec_arcsec": f"{float(sigma_arcsec):.6g}",
                "stn": f"S{index % stations:02d}",
                "obsid": f"synthetic-{index:04d}",
                "astcat": "synthetic_truth",
                "observer_geometry": "synthetic_spice_grade_topocentric",
                "observer_kernel_set_sha256": "synthetic_truth_fixture",
                "state_origin": "SSB",
                "state_frame": "J2000_ecliptic",
                "time_scale": "TDB",
                "position_unit": "au",
                "velocity_unit": "au/day",
                "ra_dec_frame": "ICRF",
                "source": "deterministic synthetic OD truth harness",
            }
        )
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_synthetic_od_recovery_truth_test(
    output_dir: Path,
    cutoff_jd: float = 2460000.5,
    state_at_cutoff_au_d: Iterable[float] | None = None,
    observation_count: int = 48,
    arc_days: float = 160.0,
    station_count: int = 6,
    noise_arcsec: float = 0.0,
) -> dict[str, Any]:
    """Generate synthetic astrometry, fit it through Tier C OD, and score recovery."""
    import numpy as np

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    truth_state = np.asarray(
        list(state_at_cutoff_au_d)
        if state_at_cutoff_au_d is not None
        else [1.03, -0.18, 0.07, -7.2e-4, 1.05e-3, 1.8e-4],
        dtype=float,
    )
    csv_path = write_synthetic_tier_c_astrometry_csv(
        output_dir / "synthetic_tier_c_astrometry.csv",
        cutoff_jd,
        truth_state,
        observation_count=observation_count,
        arc_days=arc_days,
        station_count=station_count,
        sigma_arcsec=0.10,
        noise_arcsec=noise_arcsec,
    )

    class SyntheticNeo:
        physical = PhysicalParameters()

    fitted_state, diagnostics = _fit_pre_cutoff_astrometric_state(
        csv_path,
        float(cutoff_jd),
        min(18, max(8, int(observation_count) // 2)),
        SyntheticNeo(),
        None,
        {},
        "barycentric",
        (0.0, 0.0, 0.0),
        1.0,
        0.0,
        0.0,
        "DOP853",
        1.0e-11,
        1.0e-13,
        False,
        False,
        0,
        12,
        240,
        max(2, int(observation_count) // 8),
        None,
        0.0,
    )
    fitted_state = np.asarray(fitted_state, dtype=float)
    position_error_km = float(np.linalg.norm(fitted_state[:3] - truth_state[:3]) * AU_KM)
    velocity_error_m_s = float(np.linalg.norm(fitted_state[3:] - truth_state[3:]) * AU_M / SECONDS_PER_DAY)
    fit_rms = float(diagnostics.get("astrometry_fit_rms_arcsec", float("nan")))
    holdout_rms = float(diagnostics.get("astrometry_fit_holdout_rms_arcsec", float("nan")))
    passed = bool(
        math.isfinite(position_error_km)
        and position_error_km <= 1_000.0
        and math.isfinite(velocity_error_m_s)
        and velocity_error_m_s <= 0.10
        and math.isfinite(fit_rms)
        and fit_rms <= 0.05
        and math.isfinite(holdout_rms)
        and holdout_rms <= 0.05
    )
    summary = {
        "passed": passed,
        "synthetic_astrometry_csv": str(csv_path),
        "cutoff_jd_tdb": float(cutoff_jd),
        "truth_state_au_d": [float(value) for value in truth_state],
        "fitted_state_au_d": [float(value) for value in fitted_state],
        "position_error_km": position_error_km,
        "velocity_error_m_s": velocity_error_m_s,
        "fit_rms_arcsec": fit_rms,
        "holdout_rms_arcsec": holdout_rms,
        "observation_count": int(observation_count),
        "arc_days": float(arc_days),
        "station_count": int(station_count),
        "diagnostics": diagnostics,
    }
    write_json_artifact(output_dir / "synthetic_od_recovery_report.json", summary)
    _write_tier_c_astrometry_residuals(output_dir, diagnostics)
    return summary


def _fetch_planetary_perturbers(
    bodies: list[str],
    date_min: str,
    date_max: str,
    step: str,
    earth_helio_au: Any,
    jd_grid: Any,
    frame: str,
    refine_step: str | None = None,
    refine_window_days: float = 0.0,
    refine_centers: list[float] | None = None,
) -> dict[str, dict[str, Any]]:
    import numpy as np

    jd = np.asarray(jd_grid, dtype=float)
    out: dict[str, dict[str, Any]] = {}

    def fetch_body(command: str, center: str) -> HorizonsVectors:
        base = fetch_horizons_vectors(command, center, date_min, date_max, step)
        if not refine_step or not refine_centers or refine_window_days <= 0.0:
            return base
        additions = [
            fetch_horizons_vectors(command, center, _jd_to_iso_date(center_jd - refine_window_days), _jd_to_iso_date(center_jd + refine_window_days), refine_step)
            for center_jd in refine_centers
        ]
        return _merge_horizons_vectors(base, additions)

    for body in bodies:
        spec = PLANETARY_PERTURBERS[body]
        if frame == "heliocentric" and body == "earth":
            positions = np.asarray(earth_helio_au, dtype=float)
            states = np.column_stack([positions, np.gradient(positions, jd, axis=0)])
            source = "derived from paired Horizons asteroid vectors: helio-target minus geo-target"
            source_version = "derived"
        else:
            center = "500@0" if frame == "barycentric" else "500@10"
            vectors = fetch_body(str(spec["command"]), center)
            states = _interp_state_on_grid(vectors, jd)
            positions = states[:, :3]
            source = vectors.source.url
            source_version = vectors.source.version or "unknown"
        out[body] = {
            "jd_tdb": jd.copy(),
            "mu_au3_d2": float(spec["gm_m3_s2"]) * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3),
            "positions_au": positions,
            "velocities_au_d": states[:, 3:6],
            "source": source,
            "source_version": source_version,
            "command": str(spec["command"]),
        }
    return out


def _fetch_earth_position_for_frame(
    frame: str,
    date_min: str,
    date_max: str,
    step: str,
    earth_helio_au: Any,
    jd_grid: Any,
    refine_step: str | None = None,
    refine_window_days: float = 0.0,
    refine_centers: list[float] | None = None,
) -> tuple[Any, str]:
    import numpy as np

    if frame == "heliocentric":
        return np.asarray(earth_helio_au, dtype=float), "derived from paired Horizons asteroid vectors"
    vectors = fetch_horizons_vectors("399", "500@0", date_min, date_max, step)
    if refine_step and refine_centers and refine_window_days > 0.0:
        additions = [
            fetch_horizons_vectors("399", "500@0", _jd_to_iso_date(center_jd - refine_window_days), _jd_to_iso_date(center_jd + refine_window_days), refine_step)
            for center_jd in refine_centers
        ]
        vectors = _merge_horizons_vectors(vectors, additions)
    states = _interp_state_on_grid(vectors, jd_grid)
    return states[:, :3], vectors.source.url


def _integrate_cascade_dynamics(
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    jd: Any,
    initial_state_au_d: Any,
    reference_state_au_d: Any,
    perturbers: dict[str, dict[str, Any]],
    frame: str,
    weights: tuple[float, float, float],
    max_step_days: float,
    phase_warp_gain: float,
    cascade_accel_au_d2: float | None,
    integrator_method: str,
    integrator_rtol: float,
    integrator_atol: float,
    segment_days: float,
    reset_jds: list[float],
    include_relativity: bool,
    include_standard_nongrav: bool,
    deadline_monotonic: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    jd_arr = np.asarray(jd, dtype=float)
    reference_state = np.asarray(reference_state_au_d, dtype=float)
    state = np.zeros((len(jd_arr), 6), dtype=float)
    state[0] = np.asarray(initial_state_au_d, dtype=float)
    mu_sun = GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3)
    max_step = max(float(max_step_days), 1e-4)
    method = _parse_integrator_method(integrator_method)
    cascade_norms: list[float] = []
    phase_norms: list[float] = []
    gr_norms: list[float] = []
    nongrav_norms: list[float] = []
    earth_j2_norms: list[float] = []
    reset_indices: set[int] = set()
    if segment_days and float(segment_days) > 0.0:
        last_jd = float(jd_arr[0])
        for idx, value in enumerate(jd_arr[1:], start=1):
            if float(value) - last_jd >= float(segment_days):
                reset_indices.add(idx)
                last_jd = float(value)
    for reset_jd in reset_jds:
        idx = int(np.argmin(np.abs(jd_arr - float(reset_jd))))
        if 0 < idx < len(jd_arr):
            reset_indices.add(idx)

    perturber_runtime: dict[str, dict[str, Any]] = {}
    for name, body in perturbers.items():
        body_jd = body.get("jd_tdb", jd_arr)
        perturber_runtime[str(name)] = {
            "mu": float(body["mu_au3_d2"]),
            "position": _make_vector_interpolator(body_jd, body["positions_au"]),
            "velocity": _make_vector_interpolator(body_jd, body["velocities_au_d"]),
        }
    sun_runtime = perturber_runtime.get("sun")

    def rhs(t_jd: float, y: Any) -> Any:
        if (
            deadline_monotonic is not None
            and time.monotonic() > float(deadline_monotonic)
        ):
            raise TimeoutError("state propagation exceeded its runtime guard")
        r = np.asarray(y[:3], dtype=float)
        v = np.asarray(y[3:], dtype=float)
        if frame == "barycentric":
            acc = np.zeros(3, dtype=float)
            if sun_runtime is not None:
                r_sun = sun_runtime["position"](t_jd)
                v_sun = sun_runtime["velocity"](t_jd)
            else:
                r_sun = np.zeros(3, dtype=float)
                v_sun = np.zeros(3, dtype=float)
            cascade_r = r - r_sun
            cascade_v = v - v_sun
        else:
            r_norm = max(float(np.linalg.norm(r)), 1e-300)
            acc = -mu_sun * r / (r_norm**3)
            cascade_r = r
            cascade_v = v

        for body_name, body_runtime in perturber_runtime.items():
            if frame == "heliocentric" and body_name == "sun":
                continue
            r_body = body_runtime["position"](t_jd)
            rel = r_body - r
            rel_norm = max(float(np.linalg.norm(rel)), 1e-300)
            if frame == "barycentric":
                acc += body_runtime["mu"] * rel / (rel_norm**3)
            else:
                body_norm = max(float(np.linalg.norm(r_body)), 1e-300)
                acc += body_runtime["mu"] * (rel / (rel_norm**3) - r_body / (body_norm**3))
            if body_name == "earth":
                earth_j2, _ = _earth_j2_acceleration_and_jacobian_au_d2(r - r_body)
                acc += earth_j2
        if include_relativity:
            acc += _solar_relativistic_correction_au_d2(cascade_r, cascade_v, mu_sun)
        if include_standard_nongrav:
            acc += _standard_nongrav_acceleration_au_d2(cascade_r, cascade_v, neo)
        cascade_acc = _cascade_acceleration_au_d2(cascade_r, cascade_v, neo, hypothesis, weights, cascade_accel_au_d2)
        acc += cascade_acc + _phase_modulated_acceleration_au_d2(cascade_acc, hypothesis, phase_warp_gain)
        return np.concatenate([v, acc])

    def cascade_relative_state(t_jd: float, y: Any) -> tuple[Any, Any]:
        if frame == "barycentric" and sun_runtime is not None:
            sun_pos = sun_runtime["position"](t_jd)
            sun_vel = sun_runtime["velocity"](t_jd)
            return np.asarray(y[:3], dtype=float) - sun_pos, np.asarray(y[3:], dtype=float) - sun_vel
        return np.asarray(y[:3], dtype=float), np.asarray(y[3:], dtype=float)

    if method == "DOP853":
        try:
            from scipy.integrate import solve_ivp  # type: ignore
        except Exception as exc:
            raise SourceError("DOP853 integration requires scipy.integrate.solve_ivp") from exc

        boundaries = sorted({0, len(jd_arr) - 1, *reset_indices})
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if start in reset_indices or start == 0:
                state[start] = reference_state[start]
            if end <= start:
                continue
            t_eval = jd_arr[start : end + 1]
            sol = solve_ivp(
                rhs,
                (float(t_eval[0]), float(t_eval[-1])),
                state[start],
                method="DOP853",
                t_eval=t_eval,
                rtol=float(integrator_rtol),
                atol=float(integrator_atol),
                max_step=max_step,
            )
            if not sol.success:
                raise SourceError(f"DOP853 integration failed: {sol.message}")
            state[start : end + 1] = sol.y.T
    else:
        for i in range(1, len(jd_arr)):
            if i in reset_indices:
                state[i] = reference_state[i]
                continue
            t0 = float(jd_arr[i - 1])
            t1 = float(jd_arr[i])
            y = state[i - 1].copy()
            total_dt = t1 - t0
            substeps = max(1, int(math.ceil(abs(total_dt) / max_step)))
            h = total_dt / substeps
            t = t0
            for _ in range(substeps):
                k1 = rhs(t, y)
                k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
                k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
                k4 = rhs(t + h, y + h * k3)
                cascade_r, cascade_v = cascade_relative_state(t, y)
                cascade_acc = _cascade_acceleration_au_d2(cascade_r, cascade_v, neo, hypothesis, weights, cascade_accel_au_d2)
                y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                warp = _phase_warp_displacement_au(cascade_acc, h, hypothesis, phase_warp_gain)
                y[:3] += warp
                t += h
                phase_norms.append(float(np.linalg.norm(warp)))
            state[i] = y

    for t_jd, y in zip(jd_arr, state):
        cascade_r, cascade_v = cascade_relative_state(float(t_jd), y)
        cascade_acc = _cascade_acceleration_au_d2(cascade_r, cascade_v, neo, hypothesis, weights, cascade_accel_au_d2)
        cascade_norms.append(float(np.linalg.norm(cascade_acc)))
        if method == "DOP853":
            phase_norms.append(float(np.linalg.norm(_phase_modulated_acceleration_au_d2(cascade_acc, hypothesis, phase_warp_gain))))
        gr_norms.append(float(np.linalg.norm(_solar_relativistic_correction_au_d2(cascade_r, cascade_v, mu_sun))) if include_relativity else 0.0)
        nongrav_norms.append(float(np.linalg.norm(_standard_nongrav_acceleration_au_d2(cascade_r, cascade_v, neo))) if include_standard_nongrav else 0.0)
        earth_runtime = perturber_runtime.get("earth")
        if earth_runtime is not None:
            earth_position = earth_runtime["position"](float(t_jd))
            earth_j2, _ = _earth_j2_acceleration_and_jacobian_au_d2(
                np.asarray(y[:3], dtype=float) - earth_position
            )
            earth_j2_norms.append(float(np.linalg.norm(earth_j2)))
        else:
            earth_j2_norms.append(0.0)

    diagnostics = {
        "integrator_substep_max_days": float(max_step),
        "integrator_method": method,
        "integrator_rtol": float(integrator_rtol),
        "integrator_atol": float(integrator_atol),
        "dynamics_frame": frame,
        "nbody_perturber_count": float(len(perturbers)),
        "nbody_perturbers": ",".join(perturbers.keys()),
        "nbody_force_model": "barycentric direct N-body accelerations from Horizons vectors" if frame == "barycentric" else "heliocentric indirect third-body perturbations from Horizons planet vectors",
        "state_refresh_count": float(len(reset_indices)),
        "state_refresh_indices": sorted(int(i) for i in reset_indices),
        "state_refresh_segment_days": float(segment_days),
        "state_refresh_reset_jds": [float(value) for value in reset_jds],
        "cascade_vector_weight_velocity": float(weights[0]),
        "cascade_vector_weight_radial": float(weights[1]),
        "cascade_vector_weight_normal": float(weights[2]),
        "cascade_acceleration_source": "SBDB A1/A2/A3 norm" if cascade_accel_au_d2 is None else "user-specified",
        "cascade_acceleration_au_d2_median": float(np.median(cascade_norms)) if cascade_norms else 0.0,
        "cascade_acceleration_au_d2_max": float(np.max(cascade_norms)) if cascade_norms else 0.0,
        "solar_relativity_enabled": bool(include_relativity),
        "solar_gr_acceleration_au_d2_median": float(np.median(gr_norms)) if gr_norms else 0.0,
        "solar_gr_acceleration_au_d2_max": float(np.max(gr_norms)) if gr_norms else 0.0,
        "standard_nongrav_enabled": bool(include_standard_nongrav),
        "standard_nongrav_acceleration_au_d2_median": float(np.median(nongrav_norms)) if nongrav_norms else 0.0,
        "standard_nongrav_acceleration_au_d2_max": float(np.max(nongrav_norms)) if nongrav_norms else 0.0,
        "earth_j2_enabled": bool("earth" in perturber_runtime),
        "earth_j2_model": "J2_about_J2000_Earth_pole",
        "earth_j2_acceleration_au_d2_median": float(np.median(earth_j2_norms)) if earth_j2_norms else 0.0,
        "earth_j2_acceleration_au_d2_max": float(np.max(earth_j2_norms)) if earth_j2_norms else 0.0,
        "phase_warp_gain": float(phase_warp_gain),
        "phase_warp_application": "discrete-rk4-position-warp" if method == "RK4" else "continuous-adaptive-acceleration-modulation",
        "phase_acceleration_au_d2_median": float(np.median(phase_norms)) if phase_norms else 0.0,
        "phase_acceleration_au_d2_max": float(np.max(phase_norms)) if phase_norms else 0.0,
    }
    return state, diagnostics


def _force_component_vectors_au_d2(
    neo: Any,
    hypothesis: HypothesisTerms,
    jd_tdb: float,
    state_au_d: Any,
    perturbers: dict[str, dict[str, Any]],
    frame: str,
    weights: tuple[float, float, float],
    cascade_accel_au_d2: float | None,
    phase_warp_gain: float,
    include_relativity: bool,
    include_standard_nongrav: bool,
) -> dict[str, Any]:
    import numpy as np

    state = np.asarray(state_au_d, dtype=float)
    r = state[:3]
    v = state[3:]
    mu_sun = GM_SUN_M3_S2 * SECONDS_PER_DAY**2 / AU_M**3
    components: dict[str, Any] = {}
    runtime = {
        str(name): {
            "mu": float(body["mu_au3_d2"]),
            "position": _make_vector_interpolator(body.get("jd_tdb", []), body["positions_au"]),
            "velocity": _make_vector_interpolator(body.get("jd_tdb", []), body["velocities_au_d"]),
        }
        for name, body in perturbers.items()
    }
    sun = runtime.get("sun")
    if frame == "barycentric":
        sun_position = sun["position"](jd_tdb) if sun is not None else np.zeros(3, dtype=float)
        sun_velocity = sun["velocity"](jd_tdb) if sun is not None else np.zeros(3, dtype=float)
        cascade_r = r - sun_position
        cascade_v = v - sun_velocity
    else:
        cascade_r = r
        cascade_v = v
        radius = max(float(np.linalg.norm(r)), 1.0e-300)
        components["sun"] = -mu_sun * r / radius**3
    for name, body in runtime.items():
        if frame == "heliocentric" and name == "sun":
            continue
        body_position = body["position"](jd_tdb)
        rel = body_position - r
        rel_norm = max(float(np.linalg.norm(rel)), 1.0e-300)
        if frame == "barycentric":
            components[name] = body["mu"] * rel / rel_norm**3
        else:
            body_norm = max(float(np.linalg.norm(body_position)), 1.0e-300)
            components[name] = body["mu"] * (
                rel / rel_norm**3 - body_position / body_norm**3
            )
        if name == "earth":
            earth_j2, _ = _earth_j2_acceleration_and_jacobian_au_d2(r - body_position)
            components["earth_j2"] = earth_j2
    if include_relativity:
        components["solar_1pn"] = _solar_relativistic_correction_au_d2(
            cascade_r,
            cascade_v,
            mu_sun,
        )
    if include_standard_nongrav:
        components["standard_a1_a2_a3"] = _standard_nongrav_acceleration_au_d2(
            cascade_r,
            cascade_v,
            neo,
        )
    cascade = _cascade_acceleration_au_d2(
        cascade_r,
        cascade_v,
        neo,
        hypothesis,
        weights,
        cascade_accel_au_d2,
    )
    components["hypothesis_cascade"] = cascade + _phase_modulated_acceleration_au_d2(
        cascade,
        hypothesis,
        phase_warp_gain,
    )
    return components


def _write_tier_c_state_and_force_diagnostics(
    output_dir: Path,
    neo: Any,
    hypothesis: HypothesisTerms,
    jd: Any,
    tier_c_initial_state: Any,
    tier_c_integrated_state: Any,
    reference_state: Any,
    earth_for_distance: Any,
    perturbers: dict[str, dict[str, Any]],
    frame: str,
    weights: tuple[float, float, float],
    max_step_days: float,
    phase_warp_gain: float,
    cascade_accel_au_d2: float | None,
    integrator_method: str,
    integrator_rtol: float,
    integrator_atol: float,
    include_relativity: bool,
    include_standard_nongrav: bool,
    diagnostics: dict[str, Any],
) -> list[str]:
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    jd_arr = np.asarray(jd, dtype=float)
    reference = np.asarray(reference_state, dtype=float)
    tier_c_path = np.asarray(tier_c_integrated_state, dtype=float)
    earth = np.asarray(earth_for_distance, dtype=float)
    horizons_seed = np.asarray(reference[0], dtype=float)
    horizons_reference = np.repeat(horizons_seed.reshape(1, 6), len(jd_arr), axis=0)
    horizons_path, _ = _integrate_cascade_dynamics(
        neo,
        hypothesis,
        jd_arr,
        horizons_seed,
        horizons_reference,
        perturbers,
        frame,
        weights,
        max_step_days,
        phase_warp_gain,
        cascade_accel_au_d2,
        integrator_method,
        integrator_rtol,
        integrator_atol,
        0.0,
        [],
        include_relativity,
        include_standard_nongrav,
    )
    rows: list[dict[str, Any]] = []
    horizon_days = [0.0, 1.0, 7.0, 30.0, 90.0, 365.0]
    scenarios = [
        ("horizons_cutoff_state_current_propagator", horizons_path),
        ("tier_c_cutoff_state_current_propagator", tier_c_path),
    ]
    for scenario, path in scenarios:
        for horizon in horizon_days:
            target_jd = float(jd_arr[0] + horizon)
            if target_jd > float(jd_arr[-1]) + 1.0e-9:
                continue
            index = int(np.argmin(np.abs(jd_arr - target_jd)))
            delta = np.asarray(path[index], dtype=float) - reference[index]
            path_range = float(np.linalg.norm(np.asarray(path[index, :3]) - earth[index]))
            reference_range = float(np.linalg.norm(reference[index, :3] - earth[index]))
            rows.append(
                {
                    "scenario": scenario,
                    "horizon_days": float(jd_arr[index] - jd_arr[0]),
                    "jd_tdb": float(jd_arr[index]),
                    "position_error_km": float(np.linalg.norm(delta[:3]) * AU_KM),
                    "velocity_error_m_s": float(
                        np.linalg.norm(delta[3:]) * AU_M / SECONDS_PER_DAY
                    ),
                    "geocentric_range_error_km": float(
                        abs(path_range - reference_range) * AU_KM
                    ),
                    "state_origin": "SSB" if frame == "barycentric" else "SUN",
                    "state_frame": "J2000_ecliptic",
                }
            )
    cutoff_delta = np.asarray(tier_c_initial_state, dtype=float) - reference[0]
    rows.append(
        {
            "scenario": "tier_c_fitted_vs_hidden_horizons_cutoff_state",
            "horizon_days": 0.0,
            "jd_tdb": float(jd_arr[0]),
            "position_error_km": float(np.linalg.norm(cutoff_delta[:3]) * AU_KM),
            "velocity_error_m_s": float(
                np.linalg.norm(cutoff_delta[3:]) * AU_M / SECONDS_PER_DAY
            ),
            "geocentric_range_error_km": float(
                abs(
                    np.linalg.norm(np.asarray(tier_c_initial_state, dtype=float)[:3] - earth[0])
                    - np.linalg.norm(reference[0, :3] - earth[0])
                )
                * AU_KM
            ),
            "state_origin": "SSB" if frame == "barycentric" else "SUN",
            "state_frame": "J2000_ecliptic",
        }
    )
    rows.sort(key=lambda row: (float(row["jd_tdb"]), str(row["scenario"])))
    state_path = output_dir / "table_tier_c_state_substitution_diagnostics.csv"
    with state_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    final_shadow = max(
        (
            row
            for row in rows
            if row["scenario"] == "horizons_cutoff_state_current_propagator"
        ),
        key=lambda row: float(row["horizon_days"]),
    )
    propagator_limit_km = 500_000.0
    propagator_velocity_limit_m_s = 100.0
    required_shadow_horizon_days = 365.0
    propagator_accepted = bool(
        float(final_shadow["horizon_days"]) >= required_shadow_horizon_days - 1.0
        and float(final_shadow["position_error_km"]) <= propagator_limit_km
        and float(final_shadow["geocentric_range_error_km"]) <= propagator_limit_km
        and float(final_shadow["velocity_error_m_s"]) <= propagator_velocity_limit_m_s
    )
    diagnostics["tier_c_state_substitution_status"] = (
        "accepted-propagator-parity" if propagator_accepted else "rejected-propagator-parity"
    )
    diagnostics["tier_c_state_substitution_propagator_limit_km"] = propagator_limit_km
    diagnostics["tier_c_state_substitution_propagator_velocity_limit_m_s"] = (
        propagator_velocity_limit_m_s
    )
    diagnostics["tier_c_state_substitution_required_horizon_days"] = (
        required_shadow_horizon_days
    )
    diagnostics["tier_c_state_substitution_horizons_seed_final_horizon_days"] = float(
        final_shadow["horizon_days"]
    )
    diagnostics["tier_c_state_substitution_horizons_seed_position_error_km"] = float(
        final_shadow["position_error_km"]
    )
    diagnostics["tier_c_state_substitution_od_cutoff_position_error_km"] = float(
        np.linalg.norm(cutoff_delta[:3]) * AU_KM
    )
    diagnostics["tier_c_state_substitution_diagnostic_use"] = (
        "post_forecast_validation_only_never_used_as_tier_c_initial_state"
    )

    reference_components = _force_component_vectors_au_d2(
        neo,
        hypothesis,
        float(jd_arr[0]),
        reference[0],
        perturbers,
        frame,
        weights,
        cascade_accel_au_d2,
        phase_warp_gain,
        include_relativity,
        include_standard_nongrav,
    )
    tier_c_components = _force_component_vectors_au_d2(
        neo,
        hypothesis,
        float(jd_arr[0]),
        tier_c_initial_state,
        perturbers,
        frame,
        weights,
        cascade_accel_au_d2,
        phase_warp_gain,
        include_relativity,
        include_standard_nongrav,
    )
    force_rows: list[dict[str, Any]] = []
    for component in sorted(set(reference_components) | set(tier_c_components)):
        reference_norm = float(
            np.linalg.norm(reference_components.get(component, np.zeros(3, dtype=float)))
        )
        tier_c_norm = float(
            np.linalg.norm(tier_c_components.get(component, np.zeros(3, dtype=float)))
        )
        relative = abs(tier_c_norm - reference_norm) / max(reference_norm, 1.0e-30)
        force_rows.append(
            {
                "component": component,
                "horizons_state_acceleration_au_d2": reference_norm,
                "tier_c_state_acceleration_au_d2": tier_c_norm,
                "relative_norm_drift": float(relative),
                "model_status": "active" if max(reference_norm, tier_c_norm) > 0.0 else "zero",
            }
        )
    force_path = output_dir / "table_tier_c_force_model_parity.csv"
    with force_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(force_rows[0].keys()))
        writer.writeheader()
        writer.writerows(force_rows)
    diagnostics["tier_c_force_parity_status"] = "computed"
    diagnostics["tier_c_force_parity_component_count"] = int(len(force_rows))
    return [str(state_path), str(force_path)]


def _write_tier_c_encounter_validation(
    output_dir: Path,
    jd: Any,
    residual_km: Any,
    encounter_jd: float,
    diagnostics: dict[str, Any],
) -> list[str]:
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    jd_arr = np.asarray(jd, dtype=float)
    residual = np.asarray(residual_km, dtype=float)
    definitions = [
        ("pre_encounter_365_to_30d", encounter_jd - 365.0, encounter_jd - 30.0, 500_000.0),
        ("incoming_30d", encounter_jd - 30.0, encounter_jd - 1.0, 100_000.0),
        ("closest_approach_pm1d", encounter_jd - 1.0, encounter_jd + 1.0, 25_000.0),
        ("outgoing_30d", encounter_jd + 1.0, encounter_jd + 30.0, 100_000.0),
        ("long_post_encounter", encounter_jd + 30.0, float(jd_arr[-1]), 500_000.0),
    ]
    rows: list[dict[str, Any]] = []
    gate_statuses: dict[str, bool] = {}
    for name, start, end, limit in definitions:
        mask = (jd_arr >= float(start)) & (jd_arr <= float(end))
        if int(np.count_nonzero(mask)) == 0:
            continue
        values = residual[mask]
        rmse = float(np.sqrt(np.mean(values * values)))
        accepted = bool(rmse <= float(limit))
        gate_statuses[name] = accepted
        rows.append(
            {
                "window": name,
                "start_jd_tdb": float(max(start, jd_arr[0])),
                "end_jd_tdb": float(min(end, jd_arr[-1])),
                "sample_count": int(np.count_nonzero(mask)),
                "rmse_km": rmse,
                "mae_km": float(np.mean(np.abs(values))),
                "max_abs_error_km": float(np.max(np.abs(values))),
                "gate_limit_km": float(limit),
                "gate_accepted": accepted,
            }
        )
    if not rows:
        diagnostics["tier_c_encounter_validation_status"] = "rejected-no-encounter-windows"
        return []
    path = output_dir / "table_tier_c_encounter_validation.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    diagnostics["tier_c_encounter_validation_windows"] = gate_statuses
    required_windows = [name for name, _, _, _ in definitions]
    missing_windows = [name for name in required_windows if name not in gate_statuses]
    diagnostics["tier_c_encounter_validation_status"] = (
        "accepted"
        if not missing_windows and all(gate_statuses.values())
        else "rejected"
    )
    diagnostics["tier_c_encounter_validation_failed_windows"] = [
        name for name, accepted in gate_statuses.items() if not accepted
    ] + missing_windows
    return [str(path)]


def _write_od_covariance_forecast(
    output_dir: Path,
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    jd: Any,
    initial_state_au_d: Any,
    state_covariance: Any,
    earth_for_distance: Any,
    nominal_distance_au: Any,
    meta: dict[str, Any],
    perturbers: dict[str, dict[str, Any]],
    frame: str,
    weights: tuple[float, float, float],
    max_step_days: float,
    phase_warp_gain: float,
    cascade_accel_au_d2: float | None,
    integrator_method: str,
    integrator_rtol: float,
    integrator_atol: float,
    include_relativity: bool,
    include_standard_nongrav: bool,
    anchor_rows: list[dict[str, Any]],
    sample_count: int,
    numerical_diagnostics: dict[str, Any],
) -> list[str]:
    import csv
    import numpy as np

    table_paths: list[str] = []
    if int(sample_count) <= 0:
        numerical_diagnostics["od_covariance_forecast_status"] = "skipped-zero-uncertainty-samples"
        return table_paths
    cov = np.asarray(state_covariance, dtype=float)
    if cov.shape != (6, 6) or not np.all(np.isfinite(cov)):
        numerical_diagnostics["od_covariance_forecast_status"] = "skipped-no-finite-state-covariance"
        return table_paths

    cov = 0.5 * (cov + cov.T)
    try:
        eigval, eigvec = np.linalg.eigh(cov)
    except Exception as exc:
        numerical_diagnostics["od_covariance_forecast_status"] = f"skipped-covariance-eigendecomposition-failed: {exc}"
        return table_paths
    positive = np.where(np.isfinite(eigval) & (eigval > 0.0))[0]
    if len(positive) == 0:
        numerical_diagnostics["od_covariance_forecast_status"] = "skipped-no-positive-covariance-modes"
        return table_paths

    ordered = positive[np.argsort(eigval[positive])[::-1]]
    mode_count = min(6, len(ordered), max(1, (int(sample_count) - 1) // 2 if int(sample_count) > 1 else 1))
    nominal = np.asarray(initial_state_au_d, dtype=float)
    ensemble_points: list[Any] = [nominal]
    ensemble_kinds: list[str] = ["nominal"]
    sigma_scale = math.sqrt(float(mode_count))
    for idx in ordered[:mode_count]:
        step = eigvec[:, idx] * math.sqrt(max(float(eigval[idx]), 0.0)) * sigma_scale
        ensemble_points.append(nominal + step)
        ensemble_kinds.append("sigma_point")
        ensemble_points.append(nominal - step)
        ensemble_kinds.append("sigma_point")

    covariance_root = eigvec[:, positive] @ np.diag(np.sqrt(np.maximum(eigval[positive], 0.0)))
    rng = np.random.default_rng(42_942)
    monte_carlo_count = min(32, max(12, int(sample_count) // 4))
    for draw in rng.standard_normal((monte_carlo_count, len(positive))):
        ensemble_points.append(nominal + covariance_root @ draw)
        ensemble_kinds.append("monte_carlo")
    dominant = int(ordered[0])
    dominant_step = eigvec[:, dominant] * math.sqrt(max(float(eigval[dominant]), 0.0))
    for sigma_value in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
        ensemble_points.append(nominal + sigma_value * dominant_step)
        ensemble_kinds.append("line_of_variations")
    for branch in numerical_diagnostics.get("astrometry_branch_candidate_summaries", []):
        if not isinstance(branch, dict) or not bool(branch.get("accepted_for_branch_spread")):
            continue
        branch_state = np.asarray(branch.get("cutoff_state_au_d", []), dtype=float)
        if branch_state.shape == (6,) and np.all(np.isfinite(branch_state)):
            ensemble_points.append(branch_state)
            ensemble_kinds.append("admissible_range_branch")

    jd_arr = np.asarray(jd, dtype=float)
    earth = np.asarray(earth_for_distance, dtype=float)
    distances: list[Any] = []
    propagated_states: list[Any] = []
    propagated_kinds: list[str] = []
    failed = 0
    for point, point_kind in zip(ensemble_points, ensemble_kinds):
        try:
            reference = np.repeat(np.asarray(point, dtype=float).reshape(1, 6), len(jd_arr), axis=0)
            state, _ = _integrate_cascade_dynamics(
                neo,
                hypothesis,
                jd_arr,
                point,
                reference,
                perturbers,
                frame,
                weights,
                max_step_days,
                phase_warp_gain,
                cascade_accel_au_d2,
                integrator_method,
                integrator_rtol,
                integrator_atol,
                0.0,
                [],
                include_relativity,
                include_standard_nongrav,
            )
            geo = np.asarray(state[:, :3], dtype=float) - earth
            distances.append(np.linalg.norm(geo, axis=1) * AU_KM)
            propagated_states.append(np.asarray(state, dtype=float))
            propagated_kinds.append(point_kind)
        except Exception:
            failed += 1
    if len(distances) < 2:
        numerical_diagnostics["od_covariance_forecast_status"] = "skipped-too-few-successful-sigma-points"
        numerical_diagnostics["od_covariance_failed_sigma_points"] = int(failed)
        return table_paths

    dist = np.asarray(distances, dtype=float)
    q05, q16, q50, q84, q95 = np.quantile(dist, [0.05, 0.16, 0.5, 0.84, 0.95], axis=0)
    width90 = q95 - q05
    validation_mask = np.asarray(meta.get("forecast_validation_mask", np.ones(len(jd_arr), dtype=bool)), dtype=bool)
    nominal_km = np.asarray(nominal_distance_au, dtype=float) * AU_KM
    calendar = list(meta.get("calendar", ["" for _ in range(len(jd_arr))]))
    max_rows = 512
    stride = max(1, int(math.ceil(len(jd_arr) / max_rows)))
    rows: list[dict[str, Any]] = []
    for i in range(0, len(jd_arr), stride):
        rows.append(
            {
                "jd_tdb": float(jd_arr[i]),
                "calendar_tdb": str(calendar[i]),
                "forecast_validation_sample": bool(validation_mask[i]),
                "nominal_integrated_distance_km": float(nominal_km[i]),
                "od_covariance_p05_km": float(q05[i]),
                "od_covariance_p16_km": float(q16[i]),
                "od_covariance_p50_km": float(q50[i]),
                "od_covariance_p84_km": float(q84[i]),
                "od_covariance_p95_km": float(q95[i]),
                "od_covariance_width90_km": float(width90[i]),
                "sigma_point_count": int(len(distances)),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "table_tier_c_od_covariance_forecast.csv"
    with table_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    table_paths.append(str(table_path))

    val_width = width90[validation_mask] if np.any(validation_mask) else width90
    numerical_diagnostics["od_covariance_sigma_point_count"] = int(len(distances))
    numerical_diagnostics["od_covariance_failed_sigma_points"] = int(failed)
    propagation_success_fraction = float(
        len(distances) / max(len(ensemble_points), 1)
    )
    numerical_diagnostics["od_covariance_propagation_success_fraction"] = (
        propagation_success_fraction
    )
    numerical_diagnostics["od_covariance_forecast_status"] = (
        "ok"
        if propagation_success_fraction >= 0.80
        else "rejected-insufficient-clone-propagation-coverage"
    )
    numerical_diagnostics["od_covariance_mode_count"] = int(mode_count)
    numerical_diagnostics["od_covariance_nonlinear_monte_carlo_count"] = int(
        sum(kind == "monte_carlo" for kind in propagated_kinds)
    )
    numerical_diagnostics["od_covariance_line_of_variations_count"] = int(
        sum(kind == "line_of_variations" for kind in propagated_kinds)
    )
    numerical_diagnostics["od_covariance_range_branch_count"] = int(
        sum(kind == "admissible_range_branch" for kind in propagated_kinds)
    )
    numerical_diagnostics["od_covariance_width90_km_median_validation"] = float(np.median(val_width))
    numerical_diagnostics["od_covariance_width90_km_max_validation"] = float(np.max(val_width))
    if anchor_rows:
        nearest_anchor = min(anchor_rows, key=lambda row: float(row["cad_distance_km"]))
        cad_jd = float(nearest_anchor["cad_jd_tdb"])
        cad_distances = np.asarray(
            [np.interp(cad_jd, jd_arr, clone_distance) for clone_distance in dist],
            dtype=float,
        )
        cad_q05, cad_q95 = np.quantile(cad_distances, [0.05, 0.95])
        numerical_diagnostics["nearest_cad_od_covariance_width90_km"] = float(cad_q95 - cad_q05)
        encounter_mask = np.abs(jd_arr - cad_jd) <= 7.0
        encounter_indices = np.flatnonzero(encounter_mask)
        if len(encounter_indices) >= 3 and propagated_states:
            nominal_path = propagated_states[0]
            earth_velocity = np.gradient(earth, jd_arr, axis=0, edge_order=1)
            incoming_index = int(encounter_indices[0])

            def incoming_asymptote_b_vector(state_path: Any) -> tuple[Any, Any, float, float]:
                relative_position_km = (
                    np.asarray(state_path[incoming_index, :3], dtype=float)
                    - earth[incoming_index]
                ) * AU_KM
                relative_velocity_km_s = (
                    np.asarray(state_path[incoming_index, 3:], dtype=float)
                    - earth_velocity[incoming_index]
                ) * AU_KM / SECONDS_PER_DAY
                return _earth_hyperbolic_asymptote_b_vector(
                    relative_position_km,
                    relative_velocity_km_s,
                )

            try:
                incoming, _, nominal_v_infinity, nominal_eccentricity = (
                    incoming_asymptote_b_vector(nominal_path)
                )
            except Exception as exc:
                numerical_diagnostics["tier_c_clone_bplane_status"] = (
                    f"rejected-nominal-hyperbola: {exc}"
                )
                return table_paths

            earth_motion = np.asarray(
                earth_velocity[incoming_index],
                dtype=float,
            )
            zeta_axis = -(
                earth_motion - incoming * float(np.dot(earth_motion, incoming))
            )
            if float(np.linalg.norm(zeta_axis)) < 1.0e-12:
                pole = np.asarray(
                    _equatorial_to_ecliptic([0.0, 0.0, 1.0]),
                    dtype=float,
                )
                zeta_axis = pole - incoming * float(np.dot(pole, incoming))
            zeta_axis = zeta_axis / max(
                float(np.linalg.norm(zeta_axis)),
                1.0e-300,
            )
            xi_axis = np.cross(zeta_axis, incoming)
            xi_axis = xi_axis / max(float(np.linalg.norm(xi_axis)), 1.0e-300)
            bplane_rows: list[dict[str, Any]] = []
            rejected_hyperbolic_clones = 0
            for clone_index, (state_path, kind) in enumerate(
                zip(propagated_states, propagated_kinds)
            ):
                relative = state_path[:, :3] - earth
                distance = np.linalg.norm(relative, axis=1)
                tca_index = int(
                    encounter_indices[int(np.argmin(distance[encounter_mask]))]
                )
                try:
                    (
                        _,
                        b_vector_km,
                        v_infinity_km_s,
                        hyperbolic_eccentricity,
                    ) = incoming_asymptote_b_vector(state_path)
                except Exception:
                    rejected_hyperbolic_clones += 1
                    continue
                bplane_rows.append(
                    {
                        "clone_id": int(clone_index),
                        "clone_kind": kind,
                        "tca_jd_tdb": float(jd_arr[tca_index]),
                        "miss_distance_km": float(distance[tca_index] * AU_KM),
                        "bplane_xi_km": float(np.dot(b_vector_km, xi_axis)),
                        "bplane_zeta_km": float(np.dot(b_vector_km, zeta_axis)),
                        "v_infinity_km_s": float(v_infinity_km_s),
                        "hyperbolic_eccentricity": float(hyperbolic_eccentricity),
                        "propagation_status": "accepted",
                    }
                )
            minimum_bplane_clones = max(
                3,
                int(math.ceil(0.8 * len(ensemble_points))),
            )
            if len(bplane_rows) < minimum_bplane_clones:
                numerical_diagnostics["tier_c_clone_bplane_status"] = (
                    "rejected-too-few-resolved-hyperbolic-clones"
                )
                numerical_diagnostics[
                    "tier_c_clone_bplane_rejected_hyperbolic_clone_count"
                ] = int(rejected_hyperbolic_clones)
                return table_paths
            bplane_path = output_dir / "table_tier_c_clone_bplane.csv"
            with bplane_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(bplane_rows[0].keys()))
                writer.writeheader()
                writer.writerows(bplane_rows)
            table_paths.append(str(bplane_path))
            xi_values = np.asarray([row["bplane_xi_km"] for row in bplane_rows], dtype=float)
            zeta_values = np.asarray([row["bplane_zeta_km"] for row in bplane_rows], dtype=float)
            numerical_diagnostics["tier_c_clone_bplane_status"] = "accepted"
            numerical_diagnostics["tier_c_clone_bplane_count"] = int(len(bplane_rows))
            numerical_diagnostics[
                "tier_c_clone_bplane_rejected_hyperbolic_clone_count"
            ] = int(rejected_hyperbolic_clones)
            numerical_diagnostics["tier_c_clone_bplane_basis"] = (
                "Earth-centered incoming hyperbolic asymptote; zeta opposes "
                "Earth velocity projected normal to the nominal incoming asymptote"
            )
            numerical_diagnostics["tier_c_clone_bplane_incoming_epoch_jd_tdb"] = (
                float(jd_arr[incoming_index])
            )
            numerical_diagnostics["tier_c_clone_bplane_nominal_v_infinity_km_s"] = (
                nominal_v_infinity
            )
            numerical_diagnostics[
                "tier_c_clone_bplane_nominal_hyperbolic_eccentricity"
            ] = nominal_eccentricity
            numerical_diagnostics["tier_c_clone_bplane_xi_width90_km"] = float(
                np.quantile(xi_values, 0.95) - np.quantile(xi_values, 0.05)
            )
            numerical_diagnostics["tier_c_clone_bplane_zeta_width90_km"] = float(
                np.quantile(zeta_values, 0.95) - np.quantile(zeta_values, 0.05)
            )
        else:
            numerical_diagnostics["tier_c_clone_bplane_status"] = (
                "rejected-insufficient-encounter-samples"
            )
    else:
        numerical_diagnostics["tier_c_clone_bplane_status"] = "rejected-no-cad-anchor"
    return table_paths


def _write_tier_c_astrometry_residuals(
    output_dir: Path,
    numerical_diagnostics: dict[str, Any],
) -> list[str]:
    import csv

    rows = numerical_diagnostics.get("astrometry_residual_table_rows")
    if not isinstance(rows, list) or not rows:
        numerical_diagnostics["astrometry_residual_table_status"] = "skipped-no-residual-rows"
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "table_tier_c_astrometry_residuals.csv"
    fieldnames = [
        "source_index",
        "jd_tdb",
        "obsid",
        "station",
        "astcat",
        "fit_role",
        "sigma_arcsec",
        "residual_arcsec",
        "residual_raw_arcsec",
        "residual_debiased_arcsec",
        "residual_east_arcsec",
        "residual_north_arcsec",
        "residual_debiased_east_arcsec",
        "residual_debiased_north_arcsec",
        "debias_east_arcsec",
        "debias_north_arcsec",
        "light_time_days",
        "topocentric_range_au",
        "retained_for_fit",
        "held_out",
        "rejected",
    ]
    with table_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    numerical_diagnostics["astrometry_residual_table_status"] = "ok"
    numerical_diagnostics["astrometry_residual_table"] = str(table_path)
    return [str(table_path)]


def _write_tier_c_radar_residuals(
    output_dir: Path,
    numerical_diagnostics: dict[str, Any],
) -> list[str]:
    rows = numerical_diagnostics.get("tier_c_plus_radar_residual_rows")
    if not isinstance(rows, list) or not rows:
        return []
    sorted_rows = sorted(rows, key=lambda row: float(row["jd_tdb"]))
    path = output_dir / "table_tier_c_radar_residuals.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sorted_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sorted_rows)
    return [str(path)]


def _write_dynamics_tables(
    output_dir: Path,
    meta: dict[str, Any],
    integrated_state: Any,
    integrated_distance_au: Any,
    residual_km: Any,
    anchor_rows: list[dict[str, Any]],
) -> list[str]:
    import csv
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    jd = np.asarray(meta["jd"], dtype=float)
    calendar = list(meta["calendar"])
    state = np.asarray(integrated_state, dtype=float)
    dist = np.asarray(integrated_distance_au, dtype=float)
    residual = np.asarray(residual_km, dtype=float)
    validation_mask = np.asarray(meta.get("forecast_validation_mask", np.ones(len(jd), dtype=bool)), dtype=bool)
    days_since_origin = np.asarray(meta.get("forecast_days_since_origin", jd - jd[0]), dtype=float)
    rows: list[dict[str, Any]] = []
    for i in range(len(jd)):
        rows.append(
            {
                "jd_tdb": float(jd[i]),
                "calendar_tdb": calendar[i],
                "forecast_days_since_origin": float(days_since_origin[i]),
                "forecast_validation_sample": bool(validation_mask[i]),
                "horizons_geocentric_distance_au": float(meta["dist_au"][i]),
                "integrated_geocentric_distance_au": float(dist[i]),
                "integrated_minus_horizons_km": float(residual[i]),
                "integrated_helio_x_au": float(state[i, 0]),
                "integrated_helio_y_au": float(state[i, 1]),
                "integrated_helio_z_au": float(state[i, 2]),
                "integrated_helio_vx_au_d": float(state[i, 3]),
                "integrated_helio_vy_au_d": float(state[i, 4]),
                "integrated_helio_vz_au_d": float(state[i, 5]),
                "gi_log10_abs": float(meta["gi_log"][i]),
                "oi_log10_abs": float(meta["oi_log"][i]),
            }
        )
    ts_path = output_dir / "table_dynamical_integrator_timeseries.csv"
    with ts_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    paths.append(str(ts_path))

    if anchor_rows:
        anchor_path = output_dir / "table_dynamical_integrator_anchor_validation.csv"
        with anchor_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(anchor_rows[0].keys()))
            writer.writeheader()
            writer.writerows(anchor_rows)
        paths.append(str(anchor_path))
    return paths


def _write_dynamics_plots(
    output_dir: Path,
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    meta: dict[str, Any],
    integrated_distance_au: Any,
    residual_km: Any,
    integrated_state: Any,
    anchor_rows: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    perturbers: dict[str, dict[str, Any]] | None = None,
    frame: str = "barycentric",
    weights: tuple[float, float, float] = (1.0, 0.0, 1.0),
    cascade_accel_au_d2: float | None = None,
    phase_warp_gain: float = 1.0,
) -> list[str]:
    import numpy as np
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []
    jd = np.asarray(meta["jd"], dtype=float)
    t_year = (jd - jd[0]) / 365.25636
    horizons_km = np.asarray(meta["dist_au"], dtype=float) * AU_KM
    integrated_km = np.asarray(integrated_distance_au, dtype=float) * AU_KM
    residual = np.asarray(residual_km, dtype=float)
    earth_radius_km = 6371.0
    lunar_distance_km = 384400.0
    seconds_per_day = float(SECONDS_PER_DAY)
    au_d_to_km_s = AU_KM / seconds_per_day
    au_d2_to_nm_s2 = AU_M * 1.0e9 / (seconds_per_day * seconds_per_day)
    au2_d2_to_km2_s2 = (AU_KM / seconds_per_day) ** 2
    au2_d2_to_m2_s2 = (AU_M / seconds_per_day) ** 2

    def _save(fig: Any, stem: str, dpi: int = 220) -> None:
        for suffix in ["png", "svg", "pdf"]:
            path = output_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=dpi if suffix == "png" else None, bbox_inches="tight")
            figures.append(str(path))
        plt.close(fig)

    def _short_date(text: Any) -> str:
        parts = str(text).replace("A.D.", "").strip().split()
        if len(parts) >= 2:
            return " ".join(parts[:2])
        return str(text)

    def _annotate_panel(ax: Any, label: str) -> None:
        ax.text(
            0.02,
            0.96,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.18", "alpha": 0.92},
        )

    anchor_jd = np.asarray([float(row["cad_jd_tdb"]) for row in anchor_rows], dtype=float) if anchor_rows else np.asarray([], dtype=float)
    anchor_t_year = (anchor_jd - jd[0]) / 365.25636 if len(anchor_jd) else np.asarray([], dtype=float)
    anchor_labels = [_short_date(row["cad_date_tdb"]) for row in anchor_rows]
    closest_anchor_idx = int(np.argmin([float(row["cad_distance_km"]) for row in anchor_rows])) if anchor_rows else 0

    fig, ax = plt.subplots(figsize=(12.8, 6.3))
    ax.plot(t_year, horizons_km, color="#1d3557", lw=1.5, label="Horizons geocentric range")
    ax.plot(t_year, integrated_km, color="#d1495b", lw=1.1, label="numerical cascade integration")
    if anchor_rows:
        ax.scatter(
            [(float(row["cad_jd_tdb"]) - jd[0]) / 365.25636 for row in anchor_rows],
            [float(row["cad_distance_km"]) for row in anchor_rows],
            s=42,
            color="#edae49",
            edgecolor="black",
            linewidth=0.5,
            label="CAD anchors",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Years from start")
    ax.set_ylabel("Geocentric distance (km)")
    ax.set_title("Dynamics-First Cascade Propagation Against Horizons")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _save(fig, "fig_dynamical_integrator_distance")

    fig, ax = plt.subplots(figsize=(12.8, 5.8))
    ax.plot(t_year, residual, color="#2a9d8f", lw=1.1)
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax.set_xlabel("Years from start")
    ax.set_ylabel("Integrated minus Horizons distance (km)")
    ax.set_title("Numerical Propagation Residual Relative to Horizons")
    ax.grid(True, alpha=0.25)
    _save(fig, "fig_dynamical_integrator_residuals")

    if len(jd) >= 3:
        trend_coeff = np.polyfit(t_year, residual, deg=1)
        trend = np.polyval(trend_coeff, t_year)
        detrended = residual - trend
        fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.0), sharex=True, facecolor="white")
        axes[0].plot(t_year, residual, color="#2a9d8f", lw=1.0, label="raw residual")
        axes[0].plot(t_year, trend, color="#d1495b", lw=1.0, ls="--", label="linear trend")
        axes[0].axhline(0.0, color="black", lw=0.7, alpha=0.55)
        axes[0].set_ylabel("Residual (km)")
        axes[0].set_title("Residual Structure: Raw Drift and Linear Trend")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="best", fontsize=8)
        axes[1].plot(t_year, detrended, color="#1d3557", lw=1.0, label="residual minus linear trend")
        axes[1].axhline(0.0, color="black", lw=0.7, alpha=0.55)
        axes[1].set_xlabel("Years from start")
        axes[1].set_ylabel("Detrended residual (km)")
        axes[1].set_title("Curvature After Removing Straight-Line Drift")
        axes[1].grid(True, alpha=0.25)
        for axis in axes:
            for value in anchor_t_year:
                axis.axvline(value, color="#999999", lw=0.55, alpha=0.18)
            if anchor_rows:
                axis.axvline(anchor_t_year[closest_anchor_idx], color="#d1495b", lw=0.9, ls="--", alpha=0.6)
        _save(fig, "fig_dynamical_integrator_residual_structure", dpi=230)

    focus_jd = float(anchor_rows[closest_anchor_idx]["cad_jd_tdb"]) if anchor_rows else float(jd[int(np.argmin(integrated_km))])
    zoom_days = 45.0 if anchor_rows else max(10.0, min(45.0, 0.25 * (float(jd[-1]) - float(jd[0]))))
    zoom_mask = np.abs(jd - focus_jd) <= zoom_days
    if int(np.count_nonzero(zoom_mask)) >= 4:
        fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.2), sharex=True, facecolor="white")
        days_from_focus = jd[zoom_mask] - focus_jd
        axes[0].plot(days_from_focus, horizons_km[zoom_mask] / lunar_distance_km, color="#1d3557", lw=1.5, label="Horizons sampled range")
        axes[0].plot(days_from_focus, integrated_km[zoom_mask] / lunar_distance_km, color="#d1495b", lw=1.1, label="integrated predictor range")
        axes[0].axhline(1.0, color="#666666", lw=0.8, ls=":", label="1 lunar distance")
        if anchor_rows:
            axes[0].scatter(
                [(float(row["cad_jd_tdb"]) - focus_jd) for row in anchor_rows if abs(float(row["cad_jd_tdb"]) - focus_jd) <= zoom_days],
                [float(row["cad_distance_km"]) / lunar_distance_km for row in anchor_rows if abs(float(row["cad_jd_tdb"]) - focus_jd) <= zoom_days],
                s=42,
                color="#edae49",
                edgecolor="black",
                linewidth=0.5,
                label="CAD anchor",
                zorder=5,
            )
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Distance (lunar distances)")
        axes[0].set_title("Close-Approach Zoom: Distance Structure")
        axes[0].grid(True, which="both", alpha=0.25)
        axes[0].legend(loc="best", fontsize=8)
        axes[1].plot(days_from_focus, residual[zoom_mask], color="#6a994e", lw=1.2)
        axes[1].axhline(0.0, color="black", lw=0.8, alpha=0.6)
        axes[1].set_xlabel("Days from closest CAD/minimum epoch")
        axes[1].set_ylabel("Integrated minus Horizons (km)")
        axes[1].set_title("Close-Approach Zoom: Residual Structure")
        axes[1].grid(True, alpha=0.25)
        _save(fig, "fig_dynamical_integrator_close_approach_zoom", dpi=240)

    state_for_potential = np.asarray(integrated_state, dtype=float)
    perturber_map = perturbers or {}
    phi_standard_au2_d2 = np.zeros(len(jd), dtype=float)
    if frame == "heliocentric" or "sun" not in perturber_map:
        r_solar = np.linalg.norm(state_for_potential[:, :3], axis=1)
        phi_standard_au2_d2 += -GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3) / np.maximum(r_solar, 1e-300)
    for body in perturber_map.values():
        body_pos = np.asarray(body.get("positions_au", []), dtype=float)
        if body_pos.shape != state_for_potential[:, :3].shape:
            continue
        sep = np.linalg.norm(state_for_potential[:, :3] - body_pos, axis=1)
        phi_standard_au2_d2 += -float(body["mu_au3_d2"]) / np.maximum(sep, 1e-300)

    cascade_acc = np.zeros((len(jd), 3), dtype=float)
    for i, row in enumerate(state_for_potential):
        r = row[:3]
        v = row[3:6]
        if frame == "barycentric" and "sun" in perturber_map:
            r = r - np.asarray(perturber_map["sun"]["positions_au"][i], dtype=float)
            v = v - np.asarray(perturber_map["sun"]["velocities_au_d"][i], dtype=float)
        cacc = _cascade_acceleration_au_d2(r, v, neo, hypothesis, weights, cascade_accel_au_d2)
        cascade_acc[i] = cacc + _phase_modulated_acceleration_au_d2(cacc, hypothesis, phase_warp_gain)
    phi_cascade_au2_d2 = np.zeros(len(jd), dtype=float)
    dr = np.diff(state_for_potential[:, :3], axis=0)
    if len(dr):
        avg_acc = 0.5 * (cascade_acc[1:] + cascade_acc[:-1])
        phi_cascade_au2_d2[1:] = np.cumsum(-np.einsum("ij,ij->i", avg_acc, dr))
    phi_with_gi_oi_au2_d2 = phi_standard_au2_d2 + phi_cascade_au2_d2
    phi_standard_rel = (phi_standard_au2_d2 - phi_standard_au2_d2[0]) * au2_d2_to_km2_s2
    phi_with_rel = (phi_with_gi_oi_au2_d2 - phi_with_gi_oi_au2_d2[0]) * au2_d2_to_km2_s2
    phi_cascade_m2_s2 = phi_cascade_au2_d2 * au2_d2_to_m2_s2

    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.2), sharex=True, facecolor="white")
    axes[0].plot(t_year, phi_standard_rel, color="#1d3557", lw=1.4, label="standard gravity only")
    axes[0].plot(t_year, phi_with_rel, color="#d1495b", lw=1.0, ls="--", label="standard + GI/OI effective contribution")
    axes[0].set_ylabel(r"$\Delta\Phi$ from start (km$^2$/s$^2$)")
    axes[0].set_title("Gravitational Potential Along the Integrated Arc")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)
    axes[1].plot(t_year, phi_cascade_m2_s2, color="#6a994e", lw=1.2)
    axes[1].axhline(0.0, color="black", lw=0.8, alpha=0.6)
    axes[1].set_xlabel("Years from start")
    axes[1].set_ylabel(r"GI/OI path contribution (m$^2$/s$^2$)")
    axes[1].set_title("Path-Integrated GI/OI Cascade Effective Potential")
    axes[1].grid(True, alpha=0.25)
    for axis in axes:
        for value in anchor_t_year:
            axis.axvline(value, color="#999999", lw=0.55, alpha=0.18)
        if anchor_rows:
            axis.axvline(anchor_t_year[closest_anchor_idx], color="#d1495b", lw=0.9, ls="--", alpha=0.6)
    _save(fig, "fig_gravitational_potential_gi_oi_comparison", dpi=240)

    if int(np.count_nonzero(zoom_mask)) >= 4:
        fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.2), sharex=True, facecolor="white")
        axes[0].plot(days_from_focus, phi_standard_rel[zoom_mask], color="#1d3557", lw=1.4, label="standard gravity only")
        axes[0].plot(days_from_focus, phi_with_rel[zoom_mask], color="#d1495b", lw=1.0, ls="--", label="standard + GI/OI effective contribution")
        axes[0].set_ylabel(r"$\Delta\Phi$ from start (km$^2$/s$^2$)")
        axes[0].set_title("Close-Approach Potential Zoom")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="best", fontsize=8)
        axes[1].plot(days_from_focus, phi_cascade_m2_s2[zoom_mask], color="#6a994e", lw=1.2)
        axes[1].axhline(0.0, color="black", lw=0.8, alpha=0.6)
        axes[1].set_xlabel("Days from closest CAD/minimum epoch")
        axes[1].set_ylabel(r"GI/OI contribution (m$^2$/s$^2$)")
        axes[1].set_title("Close-Approach GI/OI Effective Potential Contribution")
        axes[1].grid(True, alpha=0.25)
        _save(fig, "fig_gravitational_potential_close_approach", dpi=240)

    state = np.asarray(integrated_state, dtype=float)
    earth_for_plot = np.asarray(meta.get("dynamics_earth_au", meta["earth_helio_au"]), dtype=float)
    geo_pos = state[:, :3] - earth_for_plot
    fig = plt.figure(figsize=(10.8, 8.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(geo_pos[:, 0] * AU_KM / 1.0e6, geo_pos[:, 1] * AU_KM / 1.0e6, geo_pos[:, 2] * AU_KM / 1.0e6, color="#1d3557", lw=1.0)
    if anchor_rows:
        idxs = [int(np.argmin(np.abs(jd - float(row["cad_jd_tdb"])))) for row in anchor_rows]
        ax.scatter(
            geo_pos[idxs, 0] * AU_KM / 1.0e6,
            geo_pos[idxs, 1] * AU_KM / 1.0e6,
            geo_pos[idxs, 2] * AU_KM / 1.0e6,
            s=42,
            color="#d1495b",
            depthshade=True,
        )
    ax.set_xlabel("X (million km)")
    ax.set_ylabel("Y (million km)")
    ax.set_zlabel("Z (million km)")
    ax.set_title("Integrated Geocentric 3-D Trajectory")
    _save(fig, "fig_dynamical_integrator_3d_trajectory")

    if anchor_rows:
        cad_ld = np.asarray([float(row["cad_distance_km"]) / lunar_distance_km for row in anchor_rows], dtype=float)
        model_minus_cad = np.asarray([float(row["integrated_minus_cad_km"]) for row in anchor_rows], dtype=float)
        colors = ["#2a9d8f"] * len(anchor_rows)
        colors[closest_anchor_idx] = "#d1495b"
        x = np.arange(len(anchor_rows))
        fig, ax = plt.subplots(figsize=(12.8, 6.4))
        bars = ax.bar(x, cad_ld, color=colors, edgecolor="#222222", linewidth=0.6)
        ax.axhline(1.0, color="#1d3557", lw=1.2, ls="--", label="1 lunar distance")
        ax.axhline(0.1, color="#999999", lw=0.8, ls=":", label="0.1 lunar distance")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(anchor_labels, rotation=30, ha="right")
        ax.set_ylabel("CAD Earth distance (lunar distances)")
        ax.set_title(f"{neo.fullname}: Close-Approach Timeline in Lunar Distances")
        ax.grid(True, which="both", axis="y", alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        for i, bar in enumerate(bars):
            label = f"{cad_ld[i]:.2f} LD"
            if i == closest_anchor_idx:
                label += "\nclosest"
            ax.text(bar.get_x() + bar.get_width() / 2.0, cad_ld[i] * 1.08, label, ha="center", va="bottom", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(x, model_minus_cad / 1000.0, color="#264653", marker="o", lw=1.4, label="model-CAD residual")
        ax2.axhline(0.0, color="#264653", lw=0.8, alpha=0.5)
        ax2.set_ylabel("Integrated minus CAD (thousand km)")
        lines, names = ax.get_legend_handles_labels()
        lines2, names2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, names + names2, loc="best", fontsize=8)
        _save(fig, "fig_public_close_approach_timeline", dpi=240)

    state = np.asarray(integrated_state, dtype=float)
    earth_for_plot = np.asarray(meta.get("dynamics_earth_au", meta["earth_helio_au"]), dtype=float)
    geo_pos = state[:, :3] - earth_for_plot
    geo_km = geo_pos * AU_KM
    range_rate_km_s = np.asarray(meta["geo_range_rate_au_d"], dtype=float) * au_d_to_km_s
    nearest_jd = float(anchor_rows[closest_anchor_idx]["cad_jd_tdb"]) if anchor_rows else float(jd[int(np.argmin(integrated_km))])
    window_days = 35.0
    zoom = np.abs(jd - nearest_jd) <= window_days
    if int(np.count_nonzero(zoom)) < 8:
        zoom = np.ones_like(jd, dtype=bool)
    t_zoom_days = jd[zoom] - nearest_jd
    geo_zoom_re = geo_km[zoom] / earth_radius_km
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), facecolor="white")
    ax = axes[0, 0]
    ax.plot(t_zoom_days, integrated_km[zoom] / lunar_distance_km, color="#1d3557", lw=1.8, label="integrated range")
    ax.plot(t_zoom_days, horizons_km[zoom] / lunar_distance_km, color="#2a9d8f", lw=1.1, ls="--", label="Horizons sampled range")
    ax.axhline(1.0, color="#666666", lw=0.8, ls=":", label="Moon distance")
    ax.set_yscale("log")
    ax.set_xlabel("Days from nearest CAD epoch")
    ax.set_ylabel("Distance from Earth (lunar distances)")
    ax.set_title("How Close Is the Encounter?")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _annotate_panel(ax, "A")

    ax = axes[0, 1]
    ax.plot(t_zoom_days, range_rate_km_s[zoom], color="#d1495b", lw=1.5)
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax.set_xlabel("Days from nearest CAD epoch")
    ax.set_ylabel("Range rate (km/s)")
    ax.set_title("Inbound and Outbound Motion")
    ax.grid(True, alpha=0.25)
    _annotate_panel(ax, "B")

    ax = axes[1, 0]
    geom_zoom = np.abs(jd - nearest_jd) <= 1.0
    if int(np.count_nonzero(geom_zoom)) < 4:
        geom_zoom = zoom
    geo_geom_re = geo_km[geom_zoom] / earth_radius_km
    ax.plot(geo_geom_re[:, 0], geo_geom_re[:, 1], color="#264653", lw=1.4, label="integrated path")
    earth = plt.Circle((0.0, 0.0), 1.0, color="#2a9df4", alpha=0.55, label="Earth")
    moon = plt.Circle((0.0, 0.0), lunar_distance_km / earth_radius_km, fill=False, color="#888888", lw=1.0, ls="--", label="Moon orbit scale")
    ax.add_patch(earth)
    ax.add_patch(moon)
    ax.scatter([0.0], [0.0], s=25, color="#003049", zorder=5)
    if anchor_rows:
        anchor_idx = int(np.argmin(np.abs(jd - nearest_jd)))
        ax.scatter([geo_km[anchor_idx, 0] / earth_radius_km], [geo_km[anchor_idx, 1] / earth_radius_km], s=80, color="#d1495b", edgecolor="black", zorder=6, label="nearest CAD epoch")
    ax.set_xlabel("Geocentric X (Earth radii)")
    ax.set_ylabel("Geocentric Y (Earth radii)")
    ax.set_title("Earth-Moon Scale Encounter Geometry")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    lim = max(float(np.nanmax(np.abs(geo_geom_re))) * 1.08, lunar_distance_km / earth_radius_km * 1.12, 10.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    try:
        ax.set_aspect("equal", adjustable="box")
    except Exception:
        pass
    _annotate_panel(ax, "C")

    ax = axes[1, 1]
    ax.plot(t_zoom_days, residual[zoom], color="#6a994e", lw=1.3)
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax.set_xlabel("Days from nearest CAD epoch")
    ax.set_ylabel("Integrated minus Horizons (km)")
    ax.set_title("Prediction Residual Near Encounter")
    ax.grid(True, alpha=0.25)
    _annotate_panel(ax, "D")
    fig.suptitle("Close-Approach Dashboard for Public and Society Talks", fontsize=15, y=0.995)
    _save(fig, "fig_public_close_approach_dashboard", dpi=240)

    helio_pos = np.asarray(meta["helio_pos_au"], dtype=float)
    earth_helio = np.asarray(meta["earth_helio_au"], dtype=float)
    fig, ax = plt.subplots(figsize=(9.4, 9.0), facecolor="white")
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    ax.plot(np.cos(theta), np.sin(theta), color="#999999", lw=0.9, ls="--", label="1 au reference circle")
    ax.plot(earth_helio[:, 0], earth_helio[:, 1], color="#2a9df4", lw=1.5, label="Earth path from Horizons")
    ax.plot(helio_pos[:, 0], helio_pos[:, 1], color="#d1495b", lw=1.2, label="NEO heliocentric path from Horizons")
    ax.scatter([0.0], [0.0], s=180, color="#f4a261", edgecolor="#7a3b00", linewidth=0.8, label="Sun")
    if anchor_rows:
        idxs = [int(np.argmin(np.abs(jd - float(row["cad_jd_tdb"])))) for row in anchor_rows]
        ax.scatter(earth_helio[idxs, 0], earth_helio[idxs, 1], s=40, color="#1d3557", edgecolor="white", linewidth=0.5, zorder=5, label="Earth at CAD epochs")
        ax.scatter(helio_pos[idxs, 0], helio_pos[idxs, 1], s=42, color="#edae49", edgecolor="black", linewidth=0.5, zorder=6, label="NEO at CAD epochs")
    ax.set_xlabel("Ecliptic X (au)")
    ax.set_ylabel("Ecliptic Y (au)")
    ax.set_title("Solar-System Context: Earth and NEO Paths")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    try:
        ax.set_aspect("equal", adjustable="box")
    except Exception:
        pass
    _save(fig, "fig_public_solar_system_context", dpi=240)

    accel_labels = ["solar GR", "SBDB A1/A2/A3", "cascade", "phase"]
    accel_median = np.asarray(
        [
            float(diagnostics.get("solar_gr_acceleration_au_d2_median", 0.0)),
            float(diagnostics.get("standard_nongrav_acceleration_au_d2_median", 0.0)),
            float(diagnostics.get("cascade_acceleration_au_d2_median", 0.0)),
            float(diagnostics.get("phase_acceleration_au_d2_median", 0.0)),
        ],
        dtype=float,
    ) * au_d2_to_nm_s2
    accel_max = np.asarray(
        [
            float(diagnostics.get("solar_gr_acceleration_au_d2_max", 0.0)),
            float(diagnostics.get("standard_nongrav_acceleration_au_d2_max", 0.0)),
            float(diagnostics.get("cascade_acceleration_au_d2_max", 0.0)),
            float(diagnostics.get("phase_acceleration_au_d2_max", 0.0)),
        ],
        dtype=float,
    ) * au_d2_to_nm_s2
    fig, ax = plt.subplots(figsize=(10.8, 6.2), facecolor="white")
    x = np.arange(len(accel_labels))
    width = 0.36
    floor = 1e-12
    ax.bar(x - width / 2.0, np.maximum(accel_median, floor), width, color="#2a9d8f", label="median")
    ax.bar(x + width / 2.0, np.maximum(accel_max, floor), width, color="#d1495b", label="maximum")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(accel_labels)
    ax.set_ylabel("Acceleration scale (nm/s^2)")
    ax.set_title("Force-Budget Scale in the Experimental Predictor")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(loc="best")
    for i, value in enumerate(accel_median):
        ax.text(i - width / 2.0, max(value, floor) * 1.08, f"{value:.2g}", ha="center", va="bottom", fontsize=8)
    _save(fig, "fig_public_force_budget", dpi=240)

    pdf = meta.get("pdf_arrays", {})
    diagnostic_items = [
        ("gamma", abs(float(hypothesis.inputs.gamma_ratio))),
        ("tilt rad", abs(float(hypothesis.inputs.orbital_tilt_rad))),
        ("Seqcr", abs(float(hypothesis.seqcr))),
        ("TrajLoss", abs(float(hypothesis.trajectory_loss))),
        ("GI_N", abs(float(hypothesis.gi_n_raw))),
        ("OI_N", abs(float(hypothesis.oi_n_raw))),
        ("neo phasing", abs(float(hypothesis.scaled_terms.get("neo_phasing", 0.0)))),
        ("time norm", abs(float(hypothesis.scaled_terms.get("time_norm", 0.0)))),
    ]
    log_values = np.asarray([math.log10(max(value, 1e-300)) for _, value in diagnostic_items], dtype=float)
    finite = np.isfinite(log_values)
    if np.any(finite):
        lo = float(np.min(log_values[finite]))
        hi = float(np.max(log_values[finite]))
        normalized = (log_values - lo) / max(hi - lo, 1e-12)
    else:
        normalized = np.zeros_like(log_values)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), facecolor="white")
    ax = axes[0]
    y = np.arange(len(diagnostic_items))
    ax.barh(y, normalized, color=["#2a9d8f", "#2a9d8f", "#edae49", "#edae49", "#d1495b", "#d1495b", "#6a994e", "#6a994e"])
    ax.set_yticks(y)
    ax.set_yticklabels([name for name, _ in diagnostic_items])
    ax.invert_yaxis()
    ax.set_xlabel("Normalized log magnitude")
    ax.set_title("NEO Hypothesis Diagnostic Scale")
    ax.grid(True, axis="x", alpha=0.25)
    for i, (_, value) in enumerate(diagnostic_items):
        ax.text(min(normalized[i] + 0.02, 1.02), i, f"log10={log_values[i]:.1f}", va="center", fontsize=8)
    _annotate_panel(ax, "A")

    ax = axes[1]
    ax.plot(t_year, meta["gi_log"], color="#1d3557", lw=1.3, label="log10 |GI_N|")
    ax.plot(t_year, meta["oi_log"], color="#d1495b", lw=1.3, label="log10 |OI_N|")
    if "neo_phasing" in pdf:
        ax.plot(t_year, np.log10(np.maximum(np.abs(np.asarray(pdf["neo_phasing"], dtype=float)), 1e-300)), color="#6a994e", lw=1.0, label="log10 |neo phasing|")
    ax.set_xlabel(f"Years from {meta['calendar'][0]}")
    ax.set_ylabel("Log magnitude")
    ax.set_title("Hypothesis Diagnostics Along the Arc")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    for value in anchor_t_year:
        ax.axvline(value, color="#999999", lw=0.55, alpha=0.18)
    _annotate_panel(ax, "B")
    fig.suptitle("Plain-Language Diagnostic View of the NEO Hypothesis Layer", fontsize=15, y=0.995)
    _save(fig, "fig_public_hypothesis_diagnostics", dpi=240)

    caption_path = output_dir / "dynamical_integrator_captions.md"
    caption_path.write_text(
        "\n\n".join(
            [
                "# Dynamical Integrator Figures",
                "Figure: Dynamics-first cascade propagation against Horizons. The numerical trajectory is propagated from a Horizons state in the selected dynamics frame with live-Horizons N-body perturbing bodies and the GI_N/OI_N cascade field, while CAD anchors remain validation overlays.",
                "Figure: Numerical propagation residual relative to Horizons. Residuals expose drift introduced by integrating a simplified force model rather than refitting to Horizons or CAD labels.",
                "Figure: Residual structure with linear trend removed. The top panel shows raw range residuals and their best-fit linear drift; the lower panel removes that straight-line component so post-encounter curvature remains visible.",
                "Figure: Close-approach zoom. The distance panel uses lunar-distance units around the nearest CAD/minimum epoch, while the residual panel shows the local predictor-minus-Horizons structure that can be hidden in full-arc plots.",
                "Figure: Gravitational potential with and without GI/OI. The standard curve is the direct gravitational potential along the integrated path; the GI/OI curve adds the path-integrated cascade work as an effective contribution because the cascade force is not generally conservative.",
                "Figure: Close-approach gravitational potential zoom. The same standard and GI/OI-effective potential quantities are shown around the nearest CAD/minimum epoch to expose local encounter-scale behavior.",
                "Figure: Integrated geocentric 3-D trajectory. The curve is the propagated state transformed into the Earth-centered frame for spatial inspection of the encounter geometry.",
                "Figure: Close-approach timeline in lunar distances. CAD anchors are converted into Moon-distance units and paired with model-minus-CAD residuals so general audiences can understand both encounter scale and predictor error.",
                "Figure: Close-approach dashboard. A four-panel public-facing view shows distance in lunar distances, inbound/outbound range rate, Earth-centered encounter geometry in Earth radii, and the local prediction residual around the nearest CAD epoch.",
                "Figure: Solar-system context. Earth and NEO heliocentric paths are shown in the ecliptic plane with CAD epochs marked on both tracks, making the encounter geometry visible without requiring state-vector notation.",
                "Figure: Force-budget scale. Median and maximum acceleration magnitudes are compared for relativistic, standard non-gravitational, cascade, and phasing terms in nm/s^2.",
                "Figure: Public hypothesis diagnostics. The static PDF-derived terms and the time-varying GI_N/OI_N diagnostics are shown on log-magnitude scales to explain what the hypothesis layer contributes without presenting it as accepted force modeling.",
                f"Cascade diagnostics: median acceleration={diagnostics.get('cascade_acceleration_au_d2_median', 0.0):.6e} au/d^2; max phase acceleration={diagnostics.get('phase_acceleration_au_d2_max', 0.0):.6e} au/d^2.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    figures.append(str(caption_path))
    return figures


def run_dynamical_propagation(
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    target: str,
    date_min: str,
    date_max: str,
    horizons_step: str,
    output_dir: Path,
    refine_step: str = "1h",
    refine_window_days: float = 5.0,
    refine: bool = True,
    uncertainty_samples: int = 768,
    cascade_vector_weights: str = "1,0,1",
    integrator_max_step_days: float = 0.125,
    phase_warp_gain: float = 1.0,
    cascade_accel_au_d2: float | None = None,
    nbody_bodies: str = "mercury,venus,earth,moon,mars,jupiter,saturn,uranus,neptune,ceres,pallas,vesta",
    dynamics_frame: str = "barycentric",
    integrator_method: str = "DOP853",
    integrator_rtol: float = 1e-11,
    integrator_atol: float = 1e-13,
    state_refresh_days: float = 0.0,
    post_encounter_reset_days: float = 0.0,
    validation_start_date: str | None = None,
    forecast_tier: str = "auto",
    astrometry_csv: Path | None = None,
    astrometry_min_observations: int = 6,
    astrometry_max_fit_observations: int = 0,
    astrometry_seed_candidates: int = 16,
    astrometry_fit_max_nfev: int = 300,
    astrometry_holdout_observations: int = 0,
    astrometry_max_arc_days: float = 0.0,
    astrometry_start_date: str | None = None,
    radar_csv: Path | None = None,
    include_relativity: bool = True,
    include_standard_nongrav: bool = True,
    generate_plots: bool = True,
) -> DynamicalPropagationReport:
    import numpy as np

    geo = fetch_horizons_vectors(target, "500@399", date_min, date_max, horizons_step)
    helio = fetch_horizons_vectors(target, "500@10", date_min, date_max, horizons_step)
    refine_centers: list[float] = []
    if refine:
        refine_centers = _refinement_center_jds(
            geo,
            refine_window_days,
            anchor_jds=[ca.jd_tdb for ca in neo.close_approaches],
        )
        geo, helio = _refine_horizons_near_minima(
            target,
            geo,
            helio,
            refine_step=refine_step,
            window_days=refine_window_days,
            anchor_jds=[ca.jd_tdb for ca in neo.close_approaches],
        )

    _, _, _, meta = _build_ml_feature_matrix(neo, hypothesis, geo, helio)
    meta = dict(meta)
    jd = np.asarray(meta["jd"], dtype=float)
    helio_state = np.asarray(meta["helio_pos_au"], dtype=float)
    helio_vel = np.asarray(meta["helio_vel_au_d"], dtype=float)
    earth_helio = np.asarray(meta["earth_helio_au"], dtype=float)
    weights = _parse_vector_weights(cascade_vector_weights)
    frame = _parse_dynamics_frame(dynamics_frame)
    nbody_names = _parse_nbody_bodies(nbody_bodies)
    if frame == "barycentric" and "sun" not in nbody_names:
        nbody_names = ["sun"] + nbody_names
    perturbers = _fetch_planetary_perturbers(
        nbody_names,
        date_min,
        date_max,
        horizons_step,
        earth_helio,
        jd,
        frame,
        refine_step=refine_step if refine else None,
        refine_window_days=refine_window_days,
        refine_centers=refine_centers,
    )
    earth_for_distance, earth_source = _fetch_earth_position_for_frame(
        frame,
        date_min,
        date_max,
        horizons_step,
        earth_helio,
        jd,
        refine_step=refine_step if refine else None,
        refine_window_days=refine_window_days,
        refine_centers=refine_centers,
    )
    meta["dynamics_earth_au"] = earth_for_distance
    if frame == "barycentric":
        bary_target = fetch_horizons_vectors(target, "500@0", date_min, date_max, horizons_step)
        if refine and refine_centers:
            bary_target = _merge_horizons_vectors(
                bary_target,
                [
                    fetch_horizons_vectors(target, "500@0", _jd_to_iso_date(center_jd - refine_window_days), _jd_to_iso_date(center_jd + refine_window_days), refine_step)
                    for center_jd in refine_centers
                ],
            )
        bary_state = _interp_state_on_grid(bary_target, jd)
        reference_state = np.asarray(bary_state, dtype=float)
    else:
        reference_state = np.column_stack([helio_state, helio_vel])
    reference_convention_diagnostics = _audit_state_conventions(
        frame,
        jd,
        reference_state,
        observer_au=earth_for_distance,
    )

    source_arc_start_jd = float(jd[0])
    source_arc_start_date = str(meta["calendar"][0])
    validation_start_jd_requested = source_arc_start_jd
    if validation_start_date:
        validation_start_jd_requested = _iso_date_to_jd(validation_start_date)
        if validation_start_jd_requested < float(jd[0]) or validation_start_jd_requested > float(jd[-1]):
            raise SourceError(
                "validation-start-date must fall inside the Horizons dynamics interval "
                f"({meta['calendar'][0]} to {meta['calendar'][-1]})"
            )
    validation_mask_full = jd >= validation_start_jd_requested
    if not np.any(validation_mask_full):
        raise SourceError("validation-start-date left no samples for holdout validation")

    reset_jds: list[float] = []
    if post_encounter_reset_days and float(post_encounter_reset_days) > 0.0:
        horizons_dist_au_for_reset = np.asarray(meta["dist_au"], dtype=float)
        for idx in range(1, len(jd) - 1):
            if horizons_dist_au_for_reset[idx] <= horizons_dist_au_for_reset[idx - 1] and horizons_dist_au_for_reset[idx] <= horizons_dist_au_for_reset[idx + 1]:
                reset_jds.append(float(jd[idx] + float(post_encounter_reset_days)))
    object_state_refresh_requested = bool(float(state_refresh_days) > 0.0 or reset_jds)

    requested_tier = _parse_forecast_tier(forecast_tier)
    if requested_tier == "AUTO":
        if object_state_refresh_requested:
            effective_tier = "A"
        elif astrometry_csv is not None:
            effective_tier = "C"
        elif validation_start_date:
            effective_tier = "B"
        else:
            effective_tier = "LEGACY"
    else:
        effective_tier = requested_tier
    if effective_tier == "A" and not object_state_refresh_requested:
        raise SourceError("Tier A reconstruction requires --state-refresh-days or --post-encounter-reset-days")
    if effective_tier in {"B", "C"} and object_state_refresh_requested:
        raise SourceError("Tier B/C forecast modes forbid future asteroid state refreshes")
    if effective_tier in {"B", "C"} and not validation_start_date:
        raise SourceError("Tier B/C forecast modes require --validation-start-date as the forecast cutoff")
    if effective_tier == "C" and astrometry_csv is None:
        raise SourceError("Tier C requires --astrometry-csv with pre-cutoff angular observations")

    forecast_start_idx = 0
    if effective_tier in {"B", "C"}:
        forecast_start_idx = _forecast_origin_index(jd, validation_start_jd_requested)
        if forecast_start_idx <= 0:
            raise SourceError("Tier B/C require a cutoff after at least one pre-cutoff Horizons sample")

    initial_state_diagnostics: dict[str, Any] = {}
    dynamics_neo = neo
    if effective_tier in {"B", "C"}:
        forecast_origin_jd = float(jd[forecast_start_idx])
        if effective_tier == "C":
            initial_state, fit_diag = _fit_pre_cutoff_astrometric_state(
                Path(str(astrometry_csv)),
                forecast_origin_jd,
                int(astrometry_min_observations),
                dynamics_neo,
                hypothesis,
                perturbers,
                frame,
                weights,
                integrator_max_step_days,
                phase_warp_gain,
                cascade_accel_au_d2,
                integrator_method,
                integrator_rtol,
                integrator_atol,
                include_relativity,
                include_standard_nongrav,
                astrometry_max_fit_observations,
                astrometry_seed_candidates,
                astrometry_fit_max_nfev,
                astrometry_holdout_observations,
                _iso_date_to_jd(astrometry_start_date) if astrometry_start_date else None,
                astrometry_max_arc_days,
                radar_csv,
            )
            initial_state_source = "pre_cutoff_astrometry_fit"
            state_estimation_method = "nbody_topocentric_angular_od_from_pre_cutoff_astrometry_observation_only_seed"
            initial_state_diagnostics.update(fit_diag)
            if fit_diag.get("astrometry_force_parameter_gate_status") == "accepted":
                fitted_force = fit_diag.get("astrometry_force_parameters_estimated_au_d2", {})
                if isinstance(fitted_force, dict):
                    dynamics_neo = _neo_with_non_grav_parameters(
                        neo,
                        _safe_optional_float(fitted_force.get("A1")),
                        _safe_optional_float(fitted_force.get("A2")),
                        _safe_optional_float(fitted_force.get("A3")),
                    )
        else:
            cutoff_guess = np.asarray(reference_state[forecast_start_idx], dtype=float)
            initial_state = cutoff_guess
            initial_state_source = "pre_cutoff_horizons_state"
            state_estimation_method = "last_pre_cutoff_horizons_derived_state_at_cutoff"

        jd = jd[forecast_start_idx:]
        reference_state = reference_state[forecast_start_idx:]
        earth_for_distance = np.asarray(earth_for_distance, dtype=float)[forecast_start_idx:]
        helio_state = np.asarray(helio_state, dtype=float)[forecast_start_idx:]
        helio_vel = np.asarray(helio_vel, dtype=float)[forecast_start_idx:]
        earth_helio = np.asarray(earth_helio, dtype=float)[forecast_start_idx:]
        meta = _slice_time_meta(meta, forecast_start_idx)
        meta["dynamics_earth_au"] = earth_for_distance
        for body in perturbers.values():
            if "jd_tdb" in body:
                body["jd_tdb"] = np.asarray(body["jd_tdb"], dtype=float)[forecast_start_idx:]
            body["positions_au"] = np.asarray(body["positions_au"], dtype=float)[forecast_start_idx:]
            body["velocities_au_d"] = np.asarray(body["velocities_au_d"], dtype=float)[forecast_start_idx:]
        validation_start_jd = validation_start_jd_requested
        validation_mask = jd >= validation_start_jd
        reference_state_for_integrator = np.repeat(np.asarray(initial_state, dtype=float).reshape(1, 6), len(jd), axis=0)
    else:
        initial_state = np.asarray(reference_state[0], dtype=float)
        initial_state_source = "future_horizons_state_refresh" if effective_tier == "A" else "initial_horizons_state"
        state_estimation_method = "osculating_state_refresh_reconstruction" if effective_tier == "A" else "single_initial_horizons_state"
        reference_state_for_integrator = (
            reference_state
            if object_state_refresh_requested
            else np.repeat(initial_state.reshape(1, 6), len(jd), axis=0)
        )
        validation_start_jd = validation_start_jd_requested
        validation_mask = jd >= validation_start_jd

    integrated_state, dyn_diag = _integrate_cascade_dynamics(
        dynamics_neo,
        hypothesis,
        jd,
        initial_state,
        reference_state_for_integrator,
        perturbers,
        frame,
        weights,
        integrator_max_step_days,
        phase_warp_gain,
        cascade_accel_au_d2,
        integrator_method,
        integrator_rtol,
        integrator_atol,
        state_refresh_days,
        reset_jds,
        include_relativity,
        include_standard_nongrav,
    )
    integrated_convention_diagnostics = _audit_state_conventions(
        frame,
        jd,
        integrated_state,
        observer_au=earth_for_distance,
    )
    dyn_diag["state_convention_status"] = "accepted"
    dyn_diag["reference_state_convention"] = reference_convention_diagnostics
    dyn_diag["integrated_state_convention"] = integrated_convention_diagnostics
    dyn_diag["nbody_perturber_commands"] = {name: body["command"] for name, body in perturbers.items()}
    dyn_diag["nbody_perturber_sources"] = {name: body["source"] for name, body in perturbers.items()}
    dyn_diag["earth_distance_state_source"] = earth_source
    dyn_diag["object_state_reference_rows_available_to_integrator"] = int(len(jd) if object_state_refresh_requested else 1)
    dyn_diag["perturber_refinement_enabled"] = bool(refine and refine_centers)
    dyn_diag["perturber_refinement_window_count"] = float(len(refine_centers))
    integrated_geo = integrated_state[:, :3] - earth_for_distance
    integrated_dist_au = np.linalg.norm(integrated_geo, axis=1)
    horizons_dist_au = np.asarray(meta["dist_au"], dtype=float)
    residual_km = (integrated_dist_au - horizons_dist_au) * AU_KM
    if not np.any(validation_mask):
        raise SourceError("validation-start-date left no samples for holdout validation")
    validation_indices = np.flatnonzero(validation_mask)
    validation_residual_km = residual_km[validation_mask]
    mae_km = float(np.mean(np.abs(validation_residual_km)))
    rmse_km = float(np.sqrt(np.mean(validation_residual_km * validation_residual_km)))
    true_min_idx = int(validation_indices[int(np.argmin(horizons_dist_au[validation_mask]))])
    pred_min_idx = int(validation_indices[int(np.argmin(integrated_dist_au[validation_mask]))])
    nearest_error_km = float((integrated_dist_au[pred_min_idx] - horizons_dist_au[pred_min_idx]) * AU_KM)
    refresh_count = float(dyn_diag.get("state_refresh_count", 0.0))
    if effective_tier == "A":
        prediction_mode = "tier_a_reconstruction"
        forecast_protocol = "future_state_refresh_reconstruction"
        future_object_state_use = "state_refresh_and_validation"
        tier_purpose = "checks interpolation/integration consistency"
        trust_claim = "not forecast evidence"
    elif effective_tier == "B":
        prediction_mode = "tier_b_horizons_pre_cutoff_forecast"
        forecast_protocol = "pre_cutoff_horizons_state_forecast"
        future_object_state_use = "validation_only"
        tier_purpose = "tests propagation and force-model forecast ability"
        trust_claim = "independent-style forecast"
    elif effective_tier == "C":
        prediction_mode = (
            "tier_c_plus_radar_pre_cutoff_forecast"
            if radar_csv is not None
            else "tier_c_astrometry_pre_cutoff_forecast"
        )
        forecast_protocol = (
            "pre_cutoff_astrometry_plus_radar_fit_forecast"
            if radar_csv is not None
            else "pre_cutoff_astrometry_fit_forecast"
        )
        future_object_state_use = "validation_only"
        tier_purpose = "tests astrometry-derived initial-state forecast ability"
        if initial_state_diagnostics.get("astrometry_preforecast_gate_passed") is True:
            trust_claim = "pending Tier C forecast gates"
        else:
            trust_claim = "not forecast evidence; astrometry holdout gate rejected"
    elif refresh_count <= 0.0:
        prediction_mode = "single_arc_predictor"
        forecast_protocol = "full_arc_single_state_validation"
        future_object_state_use = "validation_only"
        tier_purpose = "legacy single-arc propagation"
        trust_claim = "diagnostic only unless a cutoff is declared"
    else:
        prediction_mode = "osculating_reconstruction"
        forecast_protocol = "osculating_state_reconstruction"
        future_object_state_use = "state_refresh_and_validation"
        tier_purpose = "legacy reconstruction"
        trust_claim = "not forecast evidence"
    pre_cutoff_arc_days = float(validation_start_jd - source_arc_start_jd)
    dyn_diag.update(initial_state_diagnostics)
    dyn_diag["forecast_tier"] = effective_tier
    dyn_diag["forecast_tier_label"] = {
        "A": "Tier A: Reconstruction",
        "B": "Tier B: Horizons pre-cutoff forecast",
        "C": "Tier C: Astrometry-only pre-cutoff forecast",
    }.get(effective_tier, "Legacy single-arc diagnostic")
    dyn_diag["tier_purpose"] = tier_purpose
    dyn_diag["trust_claim"] = trust_claim
    dyn_diag["initial_state_source"] = initial_state_source
    dyn_diag["state_estimation_method"] = state_estimation_method
    dyn_diag["source_arc_start_jd_tdb"] = source_arc_start_jd
    dyn_diag["source_arc_start_date_tdb"] = source_arc_start_date
    dyn_diag["forecast_cutoff_jd_tdb"] = float(validation_start_jd)
    dyn_diag["initial_state_epoch_jd_tdb"] = float(jd[0])
    dyn_diag["initial_state_epoch_date_tdb"] = str(meta["calendar"][0])
    dyn_diag["forecast_origin_leq_cutoff"] = bool(float(jd[0]) <= float(validation_start_jd) + 1.0e-9)
    dyn_diag["forecast_origin_to_cutoff_days"] = float(validation_start_jd - float(jd[0]))
    dyn_diag["pre_cutoff_arc_days"] = pre_cutoff_arc_days
    dyn_diag["prediction_mode"] = prediction_mode
    dyn_diag["forecast_protocol"] = forecast_protocol
    dyn_diag["forecast_origin_jd_tdb"] = float(jd[0])
    dyn_diag["forecast_origin_date_tdb"] = str(meta["calendar"][0])
    dyn_diag["validation_start_jd_tdb"] = float(validation_start_jd)
    dyn_diag["validation_start_date_tdb"] = str(meta["calendar"][int(validation_indices[0])])
    dyn_diag["validation_sample_count"] = int(np.sum(validation_mask))
    dyn_diag["validation_sample_fraction"] = float(np.mean(validation_mask))
    dyn_diag["forecast_lead_time_days"] = pre_cutoff_arc_days
    dyn_diag["forecast_span_days"] = float(float(jd[-1]) - float(jd[0]))
    dyn_diag["source_arc_span_days"] = float(float(jd[-1]) - source_arc_start_jd)
    dyn_diag["future_object_state_use"] = future_object_state_use
    dyn_diag["cad_anchor_training_use"] = "none_validation_overlay_only"
    dyn_diag["hypothesis_layer_role"] = "predeclared_perturbation_not_fitted_to_holdout"
    dyn_diag["validation_residual_source"] = "integrated_minus_horizons_on_declared_validation_window"
    meta["forecast_validation_mask"] = validation_mask
    meta["forecast_days_since_origin"] = jd - float(jd[0])

    anchor_rows: list[dict[str, Any]] = []
    for i, ca in enumerate(neo.close_approaches, start=1):
        cad_jd = float(ca.jd_tdb)
        idx = int(np.argmin(np.abs(jd - cad_jd)))
        integrated_at_cad = float(np.interp(cad_jd, jd, integrated_dist_au) * AU_KM)
        horizons_at_cad = float(np.interp(cad_jd, jd, horizons_dist_au) * AU_KM)
        cad_km = float(ca.distance_au * AU_KM)
        anchor_rows.append(
            {
                "anchor_id": i,
                "cad_date_tdb": ca.calendar_date_tdb,
                "cad_jd_tdb": cad_jd,
                "cad_distance_km": cad_km,
                "integrated_distance_km": integrated_at_cad,
                "integrated_minus_cad_km": integrated_at_cad - cad_km,
                "horizons_interpolated_distance_km": horizons_at_cad,
                "horizons_interpolated_minus_cad_km": horizons_at_cad - cad_km,
                "nearest_sample_date_tdb": meta["calendar"][idx],
                "nearest_sample_offset_hours": float((jd[idx] - cad_jd) * 24.0),
                "in_forecast_validation_window": bool(cad_jd >= validation_start_jd),
                "v_rel_km_s": ca.v_rel_km_s,
                "orbit_id": ca.orbit_id,
            }
        )

    scored_anchor_rows = [row for row in anchor_rows if bool(row.get("in_forecast_validation_window", True))]
    object_identity = " ".join(
        [
            str(neo.designation or ""),
            str(neo.fullname or ""),
            str(neo.spkid or ""),
        ]
    ).lower()
    cad_anchor_required = bool(
        "apophis" in object_identity or "99942" in object_identity
    )
    dyn_diag["cad_anchor_required"] = cad_anchor_required
    dyn_diag["cad_anchor_count"] = int(len(anchor_rows))
    dyn_diag["cad_anchor_scored_count"] = int(len(scored_anchor_rows))
    if cad_anchor_required:
        dyn_diag["cad_anchor_gate_applicability"] = (
            "required_available"
            if scored_anchor_rows
            else "required_missing_no_scored_cad_anchors"
        )
    else:
        dyn_diag["cad_anchor_gate_applicability"] = (
            "optional_available"
            if scored_anchor_rows
            else "not_applicable_no_required_cad_anchors"
        )
    if scored_anchor_rows:
        cad_residuals = np.asarray([row["integrated_minus_cad_km"] for row in scored_anchor_rows], dtype=float)
        dyn_diag["cad_anchor_integrated_rmse_km"] = float(np.sqrt(np.mean(cad_residuals * cad_residuals)))
        dyn_diag["cad_anchor_integrated_mae_km"] = float(np.mean(np.abs(cad_residuals)))
        nearest_anchor = min(scored_anchor_rows, key=lambda row: row["cad_distance_km"])
        cad_error = float(nearest_anchor["integrated_minus_cad_km"])
        dyn_diag["nearest_cad_integrated_error_km"] = cad_error
    else:
        cad_error = None

    tier_c_covariance_paths: list[str] = []
    tier_c_diagnostic_paths: list[str] = []
    if effective_tier == "C":
        tier_c_diagnostic_paths.extend(
            _write_tier_c_state_and_force_diagnostics(
                output_dir,
                dynamics_neo,
                hypothesis,
                jd,
                initial_state,
                integrated_state,
                reference_state,
                earth_for_distance,
                perturbers,
                frame,
                weights,
                integrator_max_step_days,
                phase_warp_gain,
                cascade_accel_au_d2,
                integrator_method,
                integrator_rtol,
                integrator_atol,
                include_relativity,
                include_standard_nongrav,
                dyn_diag,
            )
        )
        encounter_jd = (
            float(min(scored_anchor_rows, key=lambda row: float(row["cad_distance_km"]))["cad_jd_tdb"])
            if scored_anchor_rows
            else float(jd[true_min_idx])
        )
        tier_c_diagnostic_paths.extend(
            _write_tier_c_encounter_validation(
                output_dir,
                jd,
                residual_km,
                encounter_jd,
                dyn_diag,
            )
        )
        tier_c_covariance_paths = _write_od_covariance_forecast(
            output_dir,
            dynamics_neo,
            hypothesis,
            jd,
            initial_state,
            dyn_diag.get("astrometry_state_covariance_matrix"),
            earth_for_distance,
            integrated_dist_au,
            meta,
            perturbers,
            frame,
            weights,
            integrator_max_step_days,
            phase_warp_gain,
            cascade_accel_au_d2,
            integrator_method,
            integrator_rtol,
            integrator_atol,
            include_relativity,
            include_standard_nongrav,
            anchor_rows,
            uncertainty_samples,
            dyn_diag,
        )
        trust_metrics = dict(dyn_diag)
        trust_metrics.update(
            {
                "validation_rmse_km": float(rmse_km),
                "cad_anchor_required": cad_anchor_required,
                "tier_c_plus_radar_required": radar_csv is not None,
                "cad_anchor_rmse_km": dyn_diag.get("cad_anchor_integrated_rmse_km"),
                "nearest_cad_error_km": cad_error,
            }
        )
        trust_result = evaluate_tier_c_trust(trust_metrics)
        trust_statuses = trust_result["gate_statuses"]
        dyn_diag["tier_c_trust_contract_version"] = "shared-v1"
        dyn_diag["tier_c_trust_gate_statuses"] = trust_statuses
        dyn_diag["tier_c_forecast_gate_failures"] = trust_result["gate_failures"]
        dyn_diag["tier_c_forecast_trust_status"] = trust_result["trust_status"]
        dyn_diag["trust_claim"] = trust_result["trust_claim"]
        dyn_diag["tier_c_forecast_rmse_limit_km"] = 500_000.0
        dyn_diag["tier_c_forecast_rmse_gate_status"] = "accepted" if trust_statuses["global_forecast_rmse"] else "rejected"
        dyn_diag["tier_c_cad_anchor_rmse_limit_km"] = 25_000.0
        dyn_diag["tier_c_cad_anchor_gate_status"] = "accepted" if trust_statuses["cad_anchor_rmse"] else "rejected"
        dyn_diag["tier_c_nearest_cad_error_limit_km"] = 5_000.0
        dyn_diag["tier_c_nearest_cad_gate_status"] = "accepted" if trust_statuses["nearest_cad_error"] else "rejected"
        dyn_diag["tier_c_sensitivity_rmse_gate_status"] = "accepted" if trust_statuses["sensitivity_rmse_drift"] else "missing-or-rejected"
        dyn_diag["tier_c_sensitivity_cad_anchor_gate_status"] = "accepted" if trust_statuses["sensitivity_cad_drift"] else "missing-or-rejected"
        dyn_diag["tier_c_branch_ambiguity_gate_status"] = "accepted" if trust_statuses["branch_ambiguity"] else "rejected"
        dyn_diag["tier_c_forecast_failure_decomposition"] = {
            "od_residual_failure": not trust_statuses["astrometry_preforecast"],
            "solver_or_measurement_model_failure": not (
                trust_statuses["optimizer_convergence"]
                and trust_statuses["exact_forecast_polish"]
                and trust_statuses["variational_jacobian"]
            ),
            "branch_ambiguity": not trust_statuses["branch_ambiguity"],
            "force_model_drift": not trust_statuses["force_parameter_model"],
            "geometry_or_ephemeris_failure": not (
                trust_statuses["observer_geometry"]
                and trust_statuses["ephemeris_provenance"]
                and trust_statuses["state_conventions"]
            ),
            "covariance_failure": not (
                trust_statuses["covariance_calibration"]
                and trust_statuses["stm_covariance_transition"]
                and trust_statuses["od_covariance_forecast"]
                and trust_statuses["square_root_information"]
            ),
            "propagator_parity_failure": not trust_statuses["state_substitution_parity"],
            "nonlinear_bplane_failure": not trust_statuses["clone_bplane"],
            "encounter_window_failure": not trust_statuses["encounter_window_validation"],
            "close_approach_sensitivity": not (
                trust_statuses["sensitivity_rmse_drift"] and trust_statuses["sensitivity_cad_drift"]
            ),
            "cad_anchor_mismatch": not (
                trust_statuses["cad_anchor_available"]
                and trust_statuses["cad_anchor_rmse"]
                and trust_statuses["nearest_cad_error"]
            ),
            "global_forecast_rmse_failure": not trust_statuses["global_forecast_rmse"],
        }
        dyn_diag["tier_c_forecast_failure_mode"] = (
            "none" if trust_result["accepted"] else str(trust_result["gate_failures"][0])
        )

    table_paths = _write_dynamics_tables(output_dir, meta, integrated_state, integrated_dist_au, residual_km, anchor_rows)
    if effective_tier == "C":
        table_paths.extend(_write_tier_c_astrometry_residuals(output_dir, dyn_diag))
        table_paths.extend(_write_tier_c_radar_residuals(output_dir, dyn_diag))
        table_paths.extend(tier_c_diagnostic_paths)
        table_paths.extend(tier_c_covariance_paths)
    uncertainty_table_paths, uncertainty_figures, uncertainty_publication_assets = _write_uncertainty_propagation(
        output_dir,
        neo,
        hypothesis,
        geo,
        helio,
        anchor_rows,
        uncertainty_samples,
        dyn_diag,
    )
    table_paths.extend(uncertainty_table_paths)
    dyn_diag["dynamics_plots_generated"] = bool(generate_plots)
    if generate_plots:
        figure_paths = _write_dynamics_plots(
            output_dir,
            neo,
            hypothesis,
            meta,
            integrated_dist_au,
            residual_km,
            integrated_state,
            anchor_rows,
            dyn_diag,
            perturbers=perturbers,
            frame=frame,
            weights=weights,
            cascade_accel_au_d2=cascade_accel_au_d2,
            phase_warp_gain=phase_warp_gain,
        )
    else:
        figure_paths = []
    figure_paths.extend(uncertainty_figures)
    publication_assets = [path for path in figure_paths if path.endswith("_captions.md") or path.endswith("captions.md")]
    publication_assets.extend(uncertainty_publication_assets)

    return DynamicalPropagationReport(
        enabled=True,
        method="Dynamics-first numerical propagation with no supervised residual correction or CAD-trained surrogate",
        force_model=("Barycentric direct N-body gravity from live Horizons body vectors" if frame == "barycentric" else "Heliocentric solar gravity plus indirect third-body perturbations from live Horizons body vectors") + " + solar 1PN relativistic correction + SBDB A1/A2/A3 radial-transverse-normal non-gravitational acceleration + GI_N/OI_N cascade acceleration directed by velocity/radial/orbital-normal weights; Neo/gravity phasing is applied as a bounded position warp in RK4 mode and as continuous acceleration modulation in adaptive mode",
        n_samples=len(jd),
        horizons_step=f"{horizons_step} + refinement {refine_step} within +/-{refine_window_days:g}d of coarse minima" if refine else horizons_step,
        integrator=f"{_parse_integrator_method(integrator_method)} with max step {integrator_max_step_days:g} d, rtol={integrator_rtol:g}, atol={integrator_atol:g}; osculating refresh count={dyn_diag.get('state_refresh_count', 0):.0f}",
        validation_mae_km=mae_km,
        validation_rmse_km=rmse_km,
        nearest_horizons_date=meta["calendar"][true_min_idx],
        nearest_horizons_distance_au=float(horizons_dist_au[true_min_idx]),
        nearest_integrated_date=meta["calendar"][pred_min_idx],
        nearest_integrated_distance_au=float(integrated_dist_au[pred_min_idx]),
        nearest_integrated_error_km=nearest_error_km,
        cad_validation_error_km=cad_error,
        numerical_diagnostics=dyn_diag,
        anchor_validation=anchor_rows,
        figures=figure_paths,
        tables=table_paths,
        publication_assets=publication_assets,
        caveats=[
            "This branch removes supervised ML residual correction from the prediction path; CAD anchors are validation overlays only.",
            "Planetary perturbing-body positions are fetched from JPL Horizons at runtime; barycentric mode applies direct N-body accelerations, while heliocentric mode applies indirect third-body accelerations.",
            "Default dynamics mode is a single-arc predictor with no osculating refreshes; if refresh options are enabled, Horizons state vectors are used at declared segment/reset boundaries for controlled reconstruction, not operational forecasting.",
            "Tier A reconstruction uses future Horizons state refreshes and must not be reported as forecast evidence.",
            "Tier B starts at a declared cutoff using only the pre-cutoff Horizons-derived object state; future Horizons object vectors are validation labels, not propagation inputs.",
            "Tier C starts at a declared cutoff using a pre-cutoff astrometry CSV N-body topocentric angular OD fit with observation-only range-grid seeding, light-time correction, first-order observer-velocity aberration, and held-out residual covariance calibration.",
            "The cascade acceleration magnitude is source-backed by SBDB non-gravitational A1/A2/A3 terms unless explicitly supplied by the user.",
            "The GI_N/OI_N cascade and phasing terms remain hypothesis-driven perturbations and are not an accepted replacement for JPL force modeling or orbit determination.",
            "Tier C no longer uses a Horizons asteroid state as the optimizer seed; strict trust still depends on passing the Apophis hard-threshold benchmark suite.",
        ],
    )


def _ml_figure_caption_library() -> dict[str, tuple[str, str]]:
    return {
        "fig_ml_surrogate_distance": (
            "Surrogate Distance History Against Horizons Vectors",
            "Geocentric range from JPL Horizons state vectors is compared with the no-CAD-anchor surrogate prediction over the full sampled interval. When available, the arc-wide global model and the final global-plus-local refined surrogate are both shown, while the shaded band reports the calibrated uncertainty envelope and CAD epochs appear only as external validation anchors rather than training labels.",
        ),
        "fig_ml_validation_residuals": (
            "Blocked Validation Residual History",
            "Residuals on the purged time-block validation split, defined as surrogate minus Horizons geocentric distance, are shown as a function of epoch. The plot makes the temporal structure of the error field explicit and reports the corresponding MAE and RMSE in physical units.",
        ),
        "fig_ml_validation_parity": (
            "Validation Parity Plot",
            "Parity between Horizons geocentric distance and surrogate prediction on withheld validation samples. The one-to-one line marks perfect agreement, while departures from the line expose regime-dependent bias across the dynamic range of close and distant configurations.",
        ),
        "fig_pdf_feature_dynamics": (
            "PDF Feature Dynamics Versus Range",
            "The geocentric distance history is plotted together with the log-magnitude GI_N and OI_N diagnostics derived from the NEO hypothesis algebra. This view shows where the hypothesis-driven feature family intensifies relative to the underlying orbital geometry.",
        ),
        "fig_publication_orbital_physics": (
            "Orbital Physics Overview",
            "Publication-style state-vector summary for the sampled interval. Panel A shows geocentric and heliocentric distance histories; panel B resolves the velocity field into total, radial, transverse, and heliocentric components; panel C reports acceleration-scale diagnostics; panel D shows specific angular momentum together with instantaneous heliocentric eccentricity; panel E gives the geocentric ecliptic projection; and panel F shows the distance-rate phase portrait. CAD epochs remain validation anchors only.",
        ),
        "fig_publication_hypothesis_parameters": (
            "NEO Hypothesis Parameter Overview",
            "Publication-style overview of the NEO hypothesis parameter family used as surrogate features. Panels summarize the J_sun,crit range, time-scale diagnostics, transport and phasing terms, sequence diagnostics, outcome proxies, and the coupled GI/OI scaled diagnostics so that the stability and concentration of the PDF-derived feature family can be assessed directly against epoch.",
        ),
        "fig_tensorflow_gate_blend_selection": (
            "TensorFlow Calibration Gate Blend Selection",
            "Calibration-gate diagnostics for the neural residual branches. Candidate blend strengths are evaluated against the untouched calibration block, with the accepted blend marked explicitly. A zero accepted blend means the TensorFlow proposal failed to improve on the state-vector physics baseline under the predeclared gate.",
        ),
        "fig_tensorflow_correction_field": (
            "Rejected and Accepted TensorFlow Correction Field",
            "Time-resolved neural correction field relative to the state-vector range baseline. The full TensorFlow residual proposal is shown separately from the accepted correction after calibration gating, making visible when the neural branch is active, suppressed, or entirely rejected.",
        ),
        "fig_tensorflow_anchor_synthesis": (
            "CAD Anchor Synthesis of Gate Outcomes",
            "CAD-anchor residuals are compared for the nearest Horizons sample, the unconstrained TensorFlow global residual proposal, the accepted gated surrogate, and the TensorFlow continuous-time encounter reconstructor. This separates raw sampling offset, rejected neural residual behavior, and the dedicated close-approach reconstruction model at authoritative anchors.",
        ),
        "fig_anchor_distance_comparison": (
            "Anchor Distance Comparison",
            "CAD close-approach distances are compared against the nearest Horizons sample and the surrogate prediction at the same epochs. The logarithmic axis exposes the wide range of Earth-approach scales while keeping direct visual contact with the authoritative anchor values.",
        ),
        "fig_anchor_residual_bars": (
            "Anchor Residual Comparison",
            "Residuals relative to CAD anchors are shown separately for the nearest Horizons sample and for the surrogate prediction. This isolates sampling error from surrogate error and clarifies how much improvement comes from the learned challenger model relative to raw stepwise sampling.",
        ),
        "fig_anchor_parity": (
            "Anchor Parity Against CAD",
            "Parity plot of CAD anchor distance versus both the nearest Horizons sample and the surrogate prediction. Points closer to the one-to-one line indicate better agreement with the authoritative anchor values.",
        ),
        "fig_anchor_conformal_intervals": (
            "CAD Anchors With Conformal Intervals",
            "CAD anchor distances are plotted against surrogate predictions together with the conformal uncertainty interval at each anchor epoch. The figure is intended for manuscript use when discussing empirical coverage and the degree to which the authoritative anchors fall within the surrogate uncertainty band.",
        ),
        "fig_3d_surrogate_residual_vs_cad": (
            "Three-Dimensional Residual Trajectory in CAD Anchor Space",
            "Diagnostic phase-space trajectory built from CAD anchor epoch, CAD anchor distance, and surrogate residual. The construction avoids implying a literal three-dimensional orbit and instead presents a faithful three-axis residual geometry for validation against authoritative close-approach anchors.",
        ),
        "fig_3d_encounter_model": (
            "Three-Dimensional Encounter Reconstruction",
            "Geocentric 3-D close-approach reconstruction for the nearest CAD encounter. The Horizons state-vector trajectory supplies the spatial path, the JPL CAD range is represented as an authoritative range shell placed along the Horizons line of sight, and the TensorFlow continuous-time encounter reconstruction is overlaid as the model-predicted CAD-epoch range for direct visual comparison.",
        ),
        "fig_ml_close_approach_zoom": (
            "Close-Approach Zoom",
            "Refined view around the Horizons minimum-distance window, showing the sampled Horizons range, the arc-wide global model, the final local-refined surrogate, its calibrated uncertainty envelope, and any CAD overlays that fall within the zoom interval. This panel is appropriate for close-approach discussion in the results section of a manuscript.",
        ),
        "fig_ml_model_comparison": (
            "TensorFlow Model Family Comparison",
            "Validation RMSE across the retained TensorFlow challenger models. The reported point predictor is selected on purged chronological folds and is not blended with CAD anchors.",
        ),
        "fig_ml_primary_selection_cv": (
            "Primary TensorFlow Selection by Purged Cross-Validation",
            "Mean blocked cross-validation RMSE with one-standard-deviation error bars for the candidate TensorFlow neural configurations considered for the primary surrogate. The selected configuration is highlighted to document that the final point-prediction engine was chosen using a purged time-based model-selection step rather than by ad hoc preference.",
        ),
        "fig_ml_coverage_by_regime": (
            "Empirical Interval Coverage by Distance Regime",
            "Observed 90% interval coverage across near, intermediate, and far validation regimes, defined by validation-distance terciles. The dashed line marks nominal coverage and allows direct assessment of whether the conformalized interval calibration is conservative, well-calibrated, or under-dispersed in different orbital-distance ranges.",
        ),
        "fig_ml_feature_importance": (
            "Primary TensorFlow Feature Salience",
            "Relative first-layer salience from the primary TensorFlow surrogate. The ranking indicates which orbital-physics and hypothesis-derived inputs most strongly influence the challenger model across the sampled range history.",
        ),
        "fig_ml_residual_distribution": (
            "Residual Distribution on Withheld Validation Samples",
            "Histogram of surrogate residuals on the blocked validation set. The caption is intended to accompany reported conformal coverage and to show whether the error field is centered, skewed, or heavy-tailed in physical distance units.",
        ),
    }


def _write_figure_captions(output_dir: Path, figure_catalog: list[dict[str, str]]) -> list[str]:
    if not figure_catalog:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    md_path = output_dir / "figure_captions.md"
    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("# Figure Captions\n\n")
        for idx, entry in enumerate(figure_catalog, start=1):
            fh.write(f"## Figure {idx}. {entry['title']}\n\n")
            fh.write(f"Files: `{entry['png_name']}`, `{entry['svg_name']}`, `{entry['pdf_name']}`\n\n")
            fh.write(entry["caption"] + "\n\n")
    paths.append(str(md_path))

    def _latex_escape(text: str) -> str:
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        return "".join(replacements.get(ch, ch) for ch in text)

    tex_path = output_dir / "figure_captions.tex"
    with tex_path.open("w", encoding="utf-8") as fh:
        for entry in figure_catalog:
            fh.write("\\begin{figure}[htbp]\n")
            fh.write("  \\centering\n")
            fh.write(f"  \\includegraphics[width=\\linewidth]{{{_latex_escape(entry['pdf_name'])}}}\n")
            fh.write(f"  \\caption{{{_latex_escape(entry['caption'])}}}\n")
            fh.write(f"  \\label{{fig:{_latex_escape(entry['label'])}}}\n")
            fh.write("\\end{figure}\n\n")
    paths.append(str(tex_path))
    return paths


def _build_ml_feature_matrix(
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    geo: HorizonsVectors,
    helio: HorizonsVectors,
) -> tuple[Any, Any, list[str], dict[str, Any]]:
    import numpy as np

    geo_state = np.asarray(geo.state_au_d, dtype=float)
    helio_state = np.asarray(helio.state_au_d, dtype=float)
    n = min(len(geo_state), len(helio_state), len(geo.jd_tdb), len(helio.jd_tdb))
    if n < 2:
        raise SourceError(f"Horizons metadata needs at least 2 paired vector samples; got {n}")
    geo_state = geo_state[:n]
    helio_state = helio_state[:n]
    jd = np.asarray(geo.jd_tdb[:n], dtype=float)

    geo_pos = geo_state[:, :3]
    geo_vel = geo_state[:, 3:6]
    helio_pos = helio_state[:, :3]
    helio_vel = helio_state[:, 3:6]

    dist_au = np.linalg.norm(geo_pos, axis=1)
    v_geo_au_d = np.linalg.norm(geo_vel, axis=1)
    range_rate_au_d = np.einsum("ij,ij->i", geo_pos, geo_vel) / np.maximum(dist_au, 1e-300)
    transverse_speed_au_d = np.sqrt(np.maximum(v_geo_au_d * v_geo_au_d - range_rate_au_d * range_rate_au_d, 0.0))
    geo_unit = geo_pos / np.maximum(dist_au[:, None], 1e-300)
    geo_h_vec_au2_d = np.cross(geo_pos, geo_vel)
    geo_ang_mom_au2_d = np.linalg.norm(geo_h_vec_au2_d, axis=1)

    r_helio_au = np.linalg.norm(helio_pos, axis=1)
    v_helio_au_d = np.linalg.norm(helio_vel, axis=1)
    helio_unit = helio_pos / np.maximum(r_helio_au[:, None], 1e-300)
    helio_h_vec_au2_d = np.cross(helio_pos, helio_vel)
    j_helio_au2_d = np.linalg.norm(helio_h_vec_au2_d, axis=1)
    cos_geo_helio = np.einsum("ij,ij->i", geo_pos, helio_pos) / np.maximum(dist_au * r_helio_au, 1e-300)
    geo_accel_au_d2 = np.gradient(geo_vel, jd, axis=0)
    geo_jerk_au_d3 = np.gradient(geo_accel_au_d2, jd, axis=0)
    helio_accel_au_d2 = np.gradient(helio_vel, jd, axis=0)
    geo_accel_norm_au_d2 = np.linalg.norm(geo_accel_au_d2, axis=1)
    helio_accel_norm_au_d2 = np.linalg.norm(helio_accel_au_d2, axis=1)
    mu_sun_au3_d2 = GM_SUN_M3_S2 * (SECONDS_PER_DAY * SECONDS_PER_DAY) / (AU_M**3)
    helio_energy_au2_d2 = 0.5 * v_helio_au_d * v_helio_au_d - mu_sun_au3_d2 / np.maximum(r_helio_au, 1e-300)
    helio_ecc_vec = np.cross(helio_vel, helio_h_vec_au2_d) / max(mu_sun_au3_d2, 1e-300) - helio_unit
    helio_ecc_inst = np.linalg.norm(helio_ecc_vec, axis=1)
    sma_denom = 2.0 * helio_energy_au2_d2
    sma_denom = np.where(np.abs(sma_denom) > 1e-300, sma_denom, np.sign(sma_denom + 1e-300) * 1e-300)
    helio_sma_inst_au = -mu_sun_au3_d2 / sma_denom

    v_helio_m_s = v_helio_au_d * AU_M / SECONDS_PER_DAY
    r_helio_m = r_helio_au * AU_M
    j_helio_m2_s = j_helio_au2_d * (AU_M * AU_M) / SECONDS_PER_DAY
    cos_helio_tilt = np.clip(
        helio_h_vec_au2_d[:, 2] / np.maximum(j_helio_au2_d, 1e-300),
        -1.0,
        1.0,
    )
    helio_orbital_tilt_rad = np.maximum(np.abs(np.arccos(cos_helio_tilt)), 1.0e-12)
    gamma = hypothesis.inputs.gamma_ratio
    gi_n = gamma * j_helio_m2_s / (1.0 + helio_orbital_tilt_rad * helio_orbital_tilt_rad)
    energy = 0.5 * v_helio_m_s * v_helio_m_s - GM_SUN_M3_S2 / np.maximum(r_helio_m, 1e-300)
    oi_n = (energy**4) * (j_helio_m2_s**2) * (gamma**2) - 1.0

    t_days = jd - jd[0]
    range_accel_au_d2 = np.gradient(range_rate_au_d, jd)
    range_jerk_au_d3 = np.gradient(range_accel_au_d2, jd)
    log_range_curve_d2 = np.gradient(np.gradient(np.log(np.maximum(dist_au, 1e-300)), jd), jd)
    log_range_third_d3 = np.gradient(log_range_curve_d2, jd)
    geo_speed_slope_au_d2 = np.gradient(v_geo_au_d, jd)
    helio_speed_slope_au_d2 = np.gradient(v_helio_au_d, jd)
    period = max(neo.elements.period_days, 1.0)
    ecc = neo.elements.eccentricity
    delta_t = neo.elements.period_days * SECONDS_PER_DAY

    # Time-varying PDF-derived terms. These are engineered features, not labels.
    # The feature set intentionally carries the full extracted PDF term family:
    # low/median/high N-range quantities, sequence terms, scaled diagnostics,
    # and GI/OI-like invariants. They are kept as candidate explanatory
    # coordinates for the surrogate rather than as an orbit propagator.
    pdf_terms: dict[str, list[float]] = {
        "jsuncritical_low": [],
        "jsuncritical_median": [],
        "jsuncritical_high": [],
        "time_norm_low": [],
        "time_norm_median": [],
        "time_norm_high": [],
        "time_cause": [],
        "acceleration_cause_inverse": [],
        "trajectory_slip_low": [],
        "trajectory_slip_median": [],
        "trajectory_slip_high": [],
        "trajectory_precession_low": [],
        "trajectory_precession_median": [],
        "trajectory_precession_high": [],
        "neo_phasing": [],
        "gravity_neo_phasing": [],
        "bound_factor_low": [],
        "bound_factor_median": [],
        "bound_factor_high": [],
        "time_slip_low": [],
        "time_slip_median": [],
        "time_slip_high": [],
        "lapse_factor_low": [],
        "lapse_factor_median": [],
        "lapse_factor_high": [],
        "sequence_1": [],
        "sequence_2": [],
        "sequence_3": [],
        "sequence_4": [],
        "sequence_5": [],
        "trajectory_loss": [],
        "seqcr": [],
        "likelihood_proxy": [],
        "new_eccentricity_proxy": [],
        "new_sma_au_proxy": [],
        "scaled_time_norm": [],
        "scaled_time_cause": [],
        "scaled_acceleration_cause_inverse": [],
        "scaled_trajectory_slip": [],
        "scaled_jsuncritical": [],
        "scaled_neo_phasing": [],
    }
    f_dist = (neo.elements.aphelion_au - neo.elements.perihelion_au) * AU_M
    jsun_obj = neo.elements.perihelion_au * AU_M
    prat = jsun_obj / max(f_dist, 1e-300)
    scale = float(PDF_SCALING["scale"])

    for idx, U in enumerate(v_helio_m_s):
        try:
            Uf = float(U)
            high_jsun = _range_stats(calc_jsuncrit(k, delta_t, ecc, f_dist, gamma, Uf) for k in N_RANGE_HIGH)
            tilt = float(helio_orbital_tilt_rad[idx])
            low_tnorm = _range_stats(calc_time_norm(k, gamma, ecc, f_dist, tilt, Uf) for k in N_RANGE_LOW)
            low_tslip = _range_stats(calc_trajectory_slip(k, gamma, ecc, f_dist, tilt, Uf) for k in N_RANGE_LOW)
            high_tprec = _range_stats(calc_trajectory_precession(k, delta_t, ecc, gamma, jsun_obj, Uf) for k in N_RANGE_HIGH)
            high_bfac = _range_stats(calc_bound_factor(k, delta_t, ecc, gamma, Uf) for k in N_RANGE_HIGH)
            low_time_slip = _range_stats(calc_time_slip(k, gamma, ecc, f_dist, tilt, Uf, jsun_obj) for k in N_RANGE_LOW)
            low_lfac = _range_stats(calc_lapse_factor(k, delta_t, gamma, ecc, f_dist, tilt, Uf, jsun_obj) for k in N_RANGE_LOW)
            tcause = calc_time_cause(gamma, ecc, f_dist, tilt, Uf, jsun_obj)
            acinv = calc_acceleration_cause_inverse(gamma, ecc, f_dist, Uf, jsun_obj, tilt)
            neoph = calc_neo_phasing(Uf, tilt, delta_t, ecc, gamma)
            gneoph = calc_gravity_neo_phasing(G_SI, delta_t, ecc, gamma, Uf, tilt)
            s1, s2, s3, s4, s5, trajectory_loss, seqcr = _sequence_terms(
                low_tslip.median,
                high_tprec.median,
                neoph,
                low_lfac.median,
                gneoph,
                high_bfac.median,
                acinv,
            )
            likelihood = (low_lfac.median / s4) / max(prat, 1e-300)
            new_ecc = ((1.0 - trajectory_loss / seqcr) / max(prat, 1e-300)) / 2.0
            new_peri = high_jsun.median * math.sqrt(abs(low_lfac.median))
            new_aph = new_peri * (1.0 + new_ecc) / max(1.0 - new_ecc, 1e-300)
            new_sma_au = 0.5 * (new_peri + new_aph) / AU_M
            values = {
                "jsuncritical_low": high_jsun.low,
                "jsuncritical_median": high_jsun.median,
                "jsuncritical_high": high_jsun.high,
                "time_norm_low": low_tnorm.low,
                "time_norm_median": low_tnorm.median,
                "time_norm_high": low_tnorm.high,
                "time_cause": tcause,
                "acceleration_cause_inverse": acinv,
                "trajectory_slip_low": low_tslip.low,
                "trajectory_slip_median": low_tslip.median,
                "trajectory_slip_high": low_tslip.high,
                "trajectory_precession_low": high_tprec.low,
                "trajectory_precession_median": high_tprec.median,
                "trajectory_precession_high": high_tprec.high,
                "neo_phasing": neoph,
                "gravity_neo_phasing": gneoph,
                "bound_factor_low": high_bfac.low,
                "bound_factor_median": high_bfac.median,
                "bound_factor_high": high_bfac.high,
                "time_slip_low": low_time_slip.low,
                "time_slip_median": low_time_slip.median,
                "time_slip_high": low_time_slip.high,
                "lapse_factor_low": low_lfac.low,
                "lapse_factor_median": low_lfac.median,
                "lapse_factor_high": low_lfac.high,
                "sequence_1": s1,
                "sequence_2": s2,
                "sequence_3": s3,
                "sequence_4": s4,
                "sequence_5": s5,
                "trajectory_loss": trajectory_loss,
                "seqcr": seqcr,
                "likelihood_proxy": likelihood,
                "new_eccentricity_proxy": new_ecc,
                "new_sma_au_proxy": new_sma_au,
                "scaled_time_norm": _scaled(PDF_SCALING["time_norm"], low_tnorm.median, scale),
                "scaled_time_cause": _scaled(PDF_SCALING["time_cause"], tcause, scale),
                "scaled_acceleration_cause_inverse": _scaled(PDF_SCALING["acceleration_cause_inverse"], acinv, scale),
                "scaled_trajectory_slip": _scaled(PDF_SCALING["trajectory_slip"], low_tslip.median, scale),
                "scaled_jsuncritical": _scaled(PDF_SCALING["jsuncritical"], high_jsun.median, scale),
                "scaled_neo_phasing": _scaled(PDF_SCALING["neo_phasing"], neoph, scale),
            }
        except Exception:
            values = {name: float("nan") for name in pdf_terms}
        for name in pdf_terms:
            pdf_terms[name].append(float(values[name]))

    pdf_arrays = {name: _finite_array(values) for name, values in pdf_terms.items()}

    feature_names: list[str] = []
    feature_columns: list[Any] = []

    def add_feature(name: str, values: Any) -> None:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            arr = np.full(n, float(arr))
        feature_names.append(name)
        feature_columns.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))

    def add_vector(prefix: str, values: Any, suffixes: tuple[str, str, str] = ("x", "y", "z")) -> None:
        arr = np.asarray(values, dtype=float)
        for j, suffix in enumerate(suffixes):
            add_feature(f"{prefix}_{suffix}", arr[:, j])

    add_feature("t_norm", t_days / max(t_days[-1], 1.0))
    add_feature("sin_orbit_phase", np.sin(2.0 * np.pi * t_days / period))
    add_feature("cos_orbit_phase", np.cos(2.0 * np.pi * t_days / period))
    add_feature("sin_earth_year", np.sin(2.0 * np.pi * t_days / 365.25636))
    add_feature("cos_earth_year", np.cos(2.0 * np.pi * t_days / 365.25636))

    add_vector("geo_pos_au", geo_pos)
    add_vector("geo_vel_au_d", geo_vel)
    add_vector("geo_unit_los", geo_unit)
    add_vector("geo_h_vec_au2_d", geo_h_vec_au2_d)
    add_vector("geo_accel_au_d2", geo_accel_au_d2)
    add_vector("geo_jerk_au_d3", geo_jerk_au_d3)
    add_vector("helio_pos_au", helio_pos)
    add_vector("helio_vel_au_d", helio_vel)
    add_vector("helio_unit", helio_unit)
    add_vector("helio_h_vec_au2_d", helio_h_vec_au2_d)
    add_vector("helio_accel_au_d2", helio_accel_au_d2)
    add_vector("helio_ecc_vec", helio_ecc_vec)

    for name, values in [
        ("geo_distance_au", dist_au),
        ("log_geo_distance_au", np.log10(np.maximum(dist_au, 1e-300))),
        ("ln_geo_distance_au", np.log(np.maximum(dist_au, 1e-300))),
        ("geo_speed_au_d", v_geo_au_d),
        ("geo_range_rate_au_d", range_rate_au_d),
        ("geo_transverse_speed_au_d", transverse_speed_au_d),
        ("geo_range_accel_au_d2", range_accel_au_d2),
        ("geo_range_jerk_au_d3", range_jerk_au_d3),
        ("geo_log_range_curvature_d2", log_range_curve_d2),
        ("geo_log_range_third_d3", log_range_third_d3),
        ("geo_speed_slope_au_d2", geo_speed_slope_au_d2),
        ("geo_ang_mom_au2_d", geo_ang_mom_au2_d),
        ("geo_accel_norm_au_d2", geo_accel_norm_au_d2),
        ("helio_r_au", r_helio_au),
        ("helio_speed_au_d", v_helio_au_d),
        ("helio_speed_slope_au_d2", helio_speed_slope_au_d2),
        ("helio_accel_norm_au_d2", helio_accel_norm_au_d2),
        ("helio_specific_energy_au2_d2", helio_energy_au2_d2),
        ("helio_specific_energy_m2_s2", energy),
        ("helio_eccentricity_inst", helio_ecc_inst),
        ("helio_sma_inst_au", helio_sma_inst_au),
        ("helio_orbital_tilt_rad", helio_orbital_tilt_rad),
        ("cos_geo_helio", cos_geo_helio),
        ("log_helio_j", _safe_log10_abs(j_helio_m2_s)),
        ("log_gi_n", _safe_log10_abs(gi_n)),
        ("sign_gi_n", np.sign(gi_n)),
        ("log_oi_n", _safe_log10_abs(oi_n)),
        ("sign_oi_n", np.sign(oi_n)),
        ("pdf_gamma", np.full(n, gamma)),
        ("pdf_eccentricity", np.full(n, ecc)),
        ("pdf_focal_distance_m", np.full(n, f_dist)),
        ("pdf_perihelion_m", np.full(n, jsun_obj)),
        ("pdf_delta_t_s", np.full(n, delta_t)),
    ]:
        add_feature(name, values)

    for name, values in pdf_arrays.items():
        add_feature(f"log_pdf_{name}", _safe_log10_abs(values))
        add_feature(f"sign_pdf_{name}", np.sign(values))

    X = np.column_stack(feature_columns)
    y = np.log10(np.maximum(dist_au, 1e-300))
    meta = {
        "jd": jd,
        "calendar": geo.calendar_tdb[:n],
        "dist_au": dist_au,
        "geo_pos_au": geo_pos,
        "geo_vel_au_d": geo_vel,
        "geo_unit_los": geo_unit,
        "geo_h_vec_au2_d": geo_h_vec_au2_d,
        "geo_ang_mom_au2_d": geo_ang_mom_au2_d,
        "geo_speed_au_d": v_geo_au_d,
        "geo_range_rate_au_d": range_rate_au_d,
        "geo_transverse_speed_au_d": transverse_speed_au_d,
        "geo_accel_au_d2": geo_accel_au_d2,
        "geo_jerk_au_d3": geo_jerk_au_d3,
        "geo_accel_norm_au_d2": geo_accel_norm_au_d2,
        "geo_range_accel_au_d2": range_accel_au_d2,
        "geo_range_jerk_au_d3": range_jerk_au_d3,
        "geo_log_range_curvature_d2": log_range_curve_d2,
        "geo_log_range_third_d3": log_range_third_d3,
        "geo_speed_slope_au_d2": geo_speed_slope_au_d2,
        "helio_pos_au": helio_pos,
        "helio_vel_au_d": helio_vel,
        "earth_helio_au": helio_pos - geo_pos,
        "helio_unit": helio_unit,
        "helio_h_vec_au2_d": helio_h_vec_au2_d,
        "helio_speed_au_d": v_helio_au_d,
        "helio_accel_au_d2": helio_accel_au_d2,
        "helio_accel_norm_au_d2": helio_accel_norm_au_d2,
        "helio_speed_slope_au_d2": helio_speed_slope_au_d2,
        "helio_specific_energy_au2_d2": helio_energy_au2_d2,
        "helio_specific_energy_m2_s2": energy,
        "helio_ecc_vec": helio_ecc_vec,
        "helio_eccentricity_inst": helio_ecc_inst,
        "helio_sma_inst_au": helio_sma_inst_au,
        "helio_orbital_tilt_rad": helio_orbital_tilt_rad,
        "cos_geo_helio": cos_geo_helio,
        "gi_log": _safe_log10_abs(gi_n),
        "oi_log": _safe_log10_abs(oi_n),
        "r_helio_au": r_helio_au,
        "pdf_arrays": pdf_arrays,
    }
    return X, y, feature_names, meta


def _write_ml_plots(
    output_dir: Path,
    neo: NEOObject,
    meta: dict[str, Any],
    pred_log: Any,
    lo_log: Any,
    hi_log: Any,
    val_mask: Any,
    report_bits: dict[str, Any],
) -> tuple[list[str], list[str]]:
    import numpy as np
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    jd = meta["jd"]
    t_year = (jd - jd[0]) / 365.25636
    dist = meta["dist_au"]
    global_pred = 10.0 ** np.asarray(report_bits["global_pred_log"], dtype=float) if report_bits.get("global_pred_log") is not None else None
    pred = 10.0 ** pred_log
    lo = 10.0 ** lo_log
    hi = 10.0 ** hi_log

    figures: list[str] = []
    figure_catalog: list[dict[str, str]] = []
    caption_library = _ml_figure_caption_library()
    seconds_per_day = float(SECONDS_PER_DAY)
    au_d_to_km_s = AU_KM / seconds_per_day
    au_d2_to_mm_s2 = AU_M * 1.0e3 / (seconds_per_day * seconds_per_day)
    au2_d_to_gkm2_s = (AU_KM * AU_KM) / seconds_per_day / 1.0e9

    def _save_figure(fig: Any, filename: str, dpi: int = 220, tight: bool = True) -> None:
        path = output_dir / filename
        stem = path.stem
        if tight:
            fig.tight_layout()
        png_path = output_dir / f"{stem}.png"
        svg_path = output_dir / f"{stem}.svg"
        pdf_path = output_dir / f"{stem}.pdf"
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        figures.extend([str(png_path), str(svg_path), str(pdf_path)])
        spec = caption_library.get(stem)
        if spec is not None:
            title, caption = spec
            figure_catalog.append(
                {
                    "label": stem.replace("_", "-"),
                    "title": title,
                    "caption": caption,
                    "png_name": png_path.name,
                    "svg_name": svg_path.name,
                    "pdf_name": pdf_path.name,
                }
            )

    def _panel_label(ax: Any, label: str) -> None:
        ax.text(
            0.01,
            0.98,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.18", "alpha": 0.9},
        )

    cad_idx_all = [int(np.argmin(np.abs(jd - ca.jd_tdb))) for ca in neo.close_approaches]
    closest_cad_i = int(np.argmin([ca.distance_au for ca in neo.close_approaches])) if neo.close_approaches else 0

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(t_year, dist, lw=1.8, color="#12355b", label="Horizons vector distance")
    if global_pred is not None:
        ax.plot(t_year, global_pred, lw=0.9, ls="--", color="#6c757d", label="global arc model")
    ax.plot(t_year, pred, lw=1.2, color="#d1495b", label="ML/DL PDF-feature surrogate")
    ax.fill_between(t_year, lo, hi, color="#d1495b", alpha=0.16, label="TensorFlow conformal band")
    for ca in neo.close_approaches:
        ca_idx = int(np.argmin(np.abs(jd - ca.jd_tdb)))
        ax.scatter(t_year[ca_idx], ca.distance_au, s=42, color="#edae49", edgecolor="black", zorder=5)
    ax.set_yscale("log")
    ax.set_xlabel(f"Years from {meta['calendar'][0]}")
    ax.set_ylabel("Geocentric distance (au, log scale)")
    ax.set_title(f"{neo.fullname}: no-CAD-anchor ML surrogate vs Horizons vectors")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    _save_figure(fig, "fig_ml_surrogate_distance.png", dpi=180)

    residual_km = (pred - dist) * AU_KM
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axhline(0.0, color="black", lw=0.8)
    ax.scatter(t_year[val_mask], residual_km[val_mask], s=10, color="#00798c", alpha=0.75, label="blocked validation samples")
    ax.plot(t_year, residual_km, lw=0.6, color="#555555", alpha=0.45, label="all samples")
    ax.set_xlabel(f"Years from {meta['calendar'][0]}")
    ax.set_ylabel("ML minus Horizons distance (km)")
    ax.set_title(
        f"Validation residuals: MAE={report_bits['mae_km']:.0f} km, "
        f"RMSE={report_bits['rmse_km']:.0f} km"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    _save_figure(fig, "fig_ml_validation_residuals.png", dpi=180)

    fig, ax = plt.subplots(figsize=(6, 6))
    true_val = dist[val_mask]
    pred_val = pred[val_mask]
    ax.scatter(true_val, pred_val, s=12, alpha=0.7, color="#2e86ab")
    mn = min(float(np.min(true_val)), float(np.min(pred_val)))
    mx = max(float(np.max(true_val)), float(np.max(pred_val)))
    ax.plot([mn, mx], [mn, mx], color="black", lw=1.0, label="perfect")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Horizons distance (au)")
    ax.set_ylabel("ML surrogate distance (au)")
    ax.set_title("Blocked validation parity")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    _save_figure(fig, "fig_ml_validation_parity.png", dpi=180)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(t_year, dist, color="#12355b", lw=1.3, label="distance")
    ax1.set_yscale("log")
    ax1.set_xlabel(f"Years from {meta['calendar'][0]}")
    ax1.set_ylabel("Geocentric distance (au)", color="#12355b")
    ax1.tick_params(axis="y", labelcolor="#12355b")
    ax2 = ax1.twinx()
    ax2.plot(t_year, meta["gi_log"], color="#d1495b", lw=0.9, label="log10 |GI_N|")
    ax2.plot(t_year, meta["oi_log"], color="#edae49", lw=0.9, label="log10 |OI_N|")
    ax2.set_ylabel("PDF feature log magnitude", color="#7a3b00")
    ax2.tick_params(axis="y", labelcolor="#7a3b00")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="best")
    ax1.set_title("PDF-derived feature dynamics vs geocentric distance")
    ax1.grid(True, which="both", alpha=0.25)
    _save_figure(fig, "fig_pdf_feature_dynamics.png", dpi=180)

    # Publication-grade orbital-physics overview. This figure keeps to directly
    # interpretable state-vector quantities and derived invariants that are
    # already used in the surrogate feature matrix.
    geo_speed_km_s = np.asarray(meta["geo_speed_au_d"], dtype=float) * au_d_to_km_s
    range_rate_km_s = np.asarray(meta["geo_range_rate_au_d"], dtype=float) * au_d_to_km_s
    transverse_km_s = np.asarray(meta["geo_transverse_speed_au_d"], dtype=float) * au_d_to_km_s
    helio_speed_km_s = np.asarray(meta["helio_speed_au_d"], dtype=float) * au_d_to_km_s
    geo_accel_mm_s2 = np.asarray(meta["geo_accel_norm_au_d2"], dtype=float) * au_d2_to_mm_s2
    helio_accel_mm_s2 = np.asarray(meta["helio_accel_norm_au_d2"], dtype=float) * au_d2_to_mm_s2
    range_accel_mm_s2 = np.asarray(meta["geo_range_accel_au_d2"], dtype=float) * au_d2_to_mm_s2
    speed_slope_mm_s2 = np.asarray(meta["geo_speed_slope_au_d2"], dtype=float) * au_d2_to_mm_s2
    geo_h_gkm2_s = np.asarray(meta["geo_ang_mom_au2_d"], dtype=float) * au2_d_to_gkm2_s
    helio_h_gkm2_s = np.linalg.norm(np.asarray(meta["helio_h_vec_au2_d"], dtype=float), axis=1) * au2_d_to_gkm2_s
    helio_ecc_inst = np.asarray(meta["helio_eccentricity_inst"], dtype=float)
    helio_energy_mj_kg = np.asarray(meta["helio_specific_energy_m2_s2"], dtype=float) / 1.0e6
    geo_xy_mkm = np.asarray(meta["geo_pos_au"], dtype=float)[:, :2] * AU_KM / 1.0e6
    cad_xy_mkm = geo_xy_mkm[cad_idx_all] if cad_idx_all else np.empty((0, 2))

    fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.0), facecolor="white")
    time_axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    ax = axes[0, 0]
    ax.plot(t_year, dist, color="#12355b", lw=1.7, label="geocentric distance")
    ax.plot(t_year, meta["r_helio_au"], color="#2a9d8f", lw=1.3, label="heliocentric distance")
    for i, ca in enumerate(neo.close_approaches):
        ax.scatter(t_year[cad_idx_all[i]], ca.distance_au, s=28, color="#edae49", edgecolor="black", zorder=5)
    ax.set_yscale("log")
    ax.set_ylabel("Distance (au)")
    ax.set_title("Distance History")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "A")

    ax = axes[0, 1]
    ax.plot(t_year, geo_speed_km_s, color="#264653", lw=1.4, label="geocentric speed")
    ax.plot(t_year, np.abs(range_rate_km_s), color="#d1495b", lw=1.2, label="|range rate|")
    ax.plot(t_year, transverse_km_s, color="#f4a261", lw=1.2, label="transverse speed")
    ax.plot(t_year, helio_speed_km_s, color="#4c956c", lw=1.2, label="heliocentric speed")
    ax.set_ylabel("Speed (km s$^{-1}$)")
    ax.set_title("Velocity Decomposition")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "B")

    ax = axes[1, 0]
    ax.plot(t_year, geo_accel_mm_s2, color="#1d3557", lw=1.3, label="|geo acceleration|")
    ax.plot(t_year, np.abs(range_accel_mm_s2), color="#e76f51", lw=1.2, label="|range acceleration|")
    ax.plot(t_year, np.abs(speed_slope_mm_s2), color="#8d99ae", lw=1.1, label="|speed slope|")
    ax.plot(t_year, helio_accel_mm_s2, color="#2a9d8f", lw=1.1, label="|helio acceleration|")
    ax.set_yscale("log")
    ax.set_ylabel("Acceleration scale (mm s$^{-2}$)")
    ax.set_title("Acceleration Scales")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "C")

    ax = axes[1, 1]
    ax.plot(t_year, geo_h_gkm2_s, color="#003049", lw=1.3, label="geo specific angular momentum")
    ax.plot(t_year, helio_h_gkm2_s, color="#6a994e", lw=1.3, label="helio specific angular momentum")
    ax.set_ylabel(r"Specific angular momentum ($10^9$ km$^2$ s$^{-1}$)")
    ax.set_title("Orbital Invariants")
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(t_year, helio_ecc_inst, color="#d62828", lw=1.0, ls="--", label="instantaneous heliocentric eccentricity")
    ax2.set_ylabel("Instantaneous eccentricity", color="#d62828")
    ax2.tick_params(axis="y", labelcolor="#d62828")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="best", fontsize=8)
    _panel_label(ax, "D")

    ax = axes[2, 0]
    ax.plot(geo_xy_mkm[:, 0], geo_xy_mkm[:, 1], color="#355070", lw=1.2, label="geocentric trajectory")
    ax.scatter([0.0], [0.0], s=75, color="#2a9df4", edgecolor="black", zorder=5, label="Earth")
    if len(cad_xy_mkm):
        ax.scatter(cad_xy_mkm[:, 0], cad_xy_mkm[:, 1], s=34, color="#ffb703", edgecolor="black", zorder=6, label="CAD epochs")
        ax.scatter([cad_xy_mkm[closest_cad_i, 0]], [cad_xy_mkm[closest_cad_i, 1]], s=120, facecolor="none", edgecolor="#d62828", linewidth=1.8, zorder=7, label="closest CAD epoch")
    ax.set_xlabel("Geocentric X (million km)")
    ax.set_ylabel("Geocentric Y (million km)")
    ax.set_title("Geocentric Ecliptic Projection")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    try:
        ax.set_aspect("equal", adjustable="box")
    except Exception:
        pass
    _panel_label(ax, "E")

    ax = axes[2, 1]
    ax.plot(dist * AU_KM / 1.0e6, range_rate_km_s, color="#3a506b", lw=1.2, label="trajectory")
    if neo.close_approaches:
        cad_phase_x = np.asarray([ca.distance_au * AU_KM / 1.0e6 for ca in neo.close_approaches], dtype=float)
        cad_phase_y = range_rate_km_s[cad_idx_all]
        ax.scatter(cad_phase_x, cad_phase_y, s=34, color="#ffb703", edgecolor="black", zorder=5, label="CAD epochs")
        ax.scatter([cad_phase_x[closest_cad_i]], [cad_phase_y[closest_cad_i]], s=120, facecolor="none", edgecolor="#d62828", linewidth=1.8, zorder=6)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Geocentric distance (million km)")
    ax.set_ylabel("Range rate (km s$^{-1}$)")
    ax.set_title("Distance-Rate Phase Portrait")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "F")

    for ax in time_axes:
        for i, _ in enumerate(neo.close_approaches):
            ax.axvline(t_year[cad_idx_all[i]], color="#999999", lw=0.55, alpha=0.15)
        if neo.close_approaches:
            ax.axvline(t_year[cad_idx_all[closest_cad_i]], color="#d62828", lw=0.9, ls="--", alpha=0.6)
        ax.set_xlabel(f"Years from {meta['calendar'][0]}")

    fig.suptitle("Orbital Physics Overview: State-Vector Dynamics and Derived Invariants", fontsize=15, y=0.995)
    _save_figure(fig, "fig_publication_orbital_physics.png", dpi=240)

    # Publication-grade hypothesis-parameter overview. The panel set keeps the
    # PDF sequence family explicit so the reader can see which proprietary terms
    # remain stable, which spike near close approaches, and how they compare to
    # GI_N / OI_N diagnostics.
    pdf = meta.get("pdf_arrays", {})

    def _pdf(name: str) -> Any:
        arr = pdf.get(name)
        if arr is None:
            return np.full_like(t_year, np.nan, dtype=float)
        return np.asarray(arr, dtype=float)

    def _logmag(name: str) -> Any:
        return np.log10(np.maximum(np.abs(_pdf(name)), 1e-300))

    fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.0), facecolor="white")

    ax = axes[0, 0]
    js_low = np.maximum(np.abs(_pdf("jsuncritical_low")), 1e-300)
    js_mid = np.maximum(np.abs(_pdf("jsuncritical_median")), 1e-300)
    js_high = np.maximum(np.abs(_pdf("jsuncritical_high")), 1e-300)
    ax.fill_between(t_year, js_low, js_high, color="#cfe8f3", alpha=0.8, label="N=11-14 range")
    ax.plot(t_year, js_mid, color="#0b6e4f", lw=1.5, label="median $J_{sun,crit}$")
    ax.set_yscale("log")
    ax.set_ylabel("Magnitude")
    ax.set_title("$J_{sun,crit}$ Range")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "A")

    ax = axes[0, 1]
    ax.plot(t_year, np.maximum(np.abs(_pdf("time_norm_median")), 1e-300), color="#355070", lw=1.2, label="time_norm")
    ax.plot(t_year, np.maximum(np.abs(_pdf("time_cause")), 1e-300), color="#bc4749", lw=1.2, label="time_cause")
    ax.plot(t_year, np.maximum(np.abs(_pdf("time_slip_median")), 1e-300), color="#f4a261", lw=1.2, label="time_slip")
    ax.plot(t_year, np.maximum(np.abs(_pdf("lapse_factor_median")), 1e-300), color="#6a994e", lw=1.2, label="lapse_factor")
    ax.set_yscale("log")
    ax.set_ylabel("Magnitude")
    ax.set_title("Time-Scale Family")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "B")

    ax = axes[1, 0]
    ax.plot(t_year, np.maximum(np.abs(_pdf("trajectory_slip_median")), 1e-300), color="#5f0f40", lw=1.2, label="trajectory_slip")
    ax.plot(t_year, np.maximum(np.abs(_pdf("trajectory_precession_median")), 1e-300), color="#9a031e", lw=1.2, label="trajectory_precession")
    ax.plot(t_year, np.maximum(np.abs(_pdf("neo_phasing")), 1e-300), color="#0f4c5c", lw=1.2, label="neo_phasing")
    ax.plot(t_year, np.maximum(np.abs(_pdf("gravity_neo_phasing")), 1e-300), color="#fb8b24", lw=1.2, label="gravity_neo_phasing")
    ax.plot(t_year, np.maximum(np.abs(_pdf("bound_factor_median")), 1e-300), color="#6a994e", lw=1.2, label="bound_factor")
    ax.set_yscale("log")
    ax.set_ylabel("Magnitude")
    ax.set_title("Transport and Phasing Terms")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "C")

    ax = axes[1, 1]
    ax.plot(t_year, np.maximum(np.abs(_pdf("sequence_1")), 1e-300), color="#1d3557", lw=1.1, label="|sequence_1|")
    ax.plot(t_year, np.maximum(np.abs(_pdf("sequence_3")), 1e-300), color="#457b9d", lw=1.1, label="|sequence_3|")
    ax.plot(t_year, np.maximum(np.abs(_pdf("sequence_5")), 1e-300), color="#e76f51", lw=1.1, label="|sequence_5|")
    ax.plot(t_year, np.maximum(np.abs(_pdf("trajectory_loss")), 1e-300), color="#2a9d8f", lw=1.1, label="|trajectory_loss|")
    ax.plot(t_year, np.maximum(np.abs(_pdf("seqcr")), 1e-300), color="#6a4c93", lw=1.1, label="|seqcr|")
    ax.set_yscale("log")
    ax.set_ylabel("Magnitude")
    ax.set_title("Sequence Diagnostics")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "D")

    ax = axes[2, 0]
    ax.plot(t_year, _logmag("likelihood_proxy"), color="#d62828", lw=1.2, label="log10 |likelihood proxy|")
    ax.plot(t_year, _logmag("new_eccentricity_proxy"), color="#003049", lw=1.2, label="log10 |new eccentricity proxy|")
    ax.plot(t_year, _logmag("new_sma_au_proxy"), color="#588157", lw=1.2, label="log10 |new SMA proxy (au)|")
    ax.set_ylabel(r"$\log_{10}$ magnitude")
    ax.set_title("Outcome Proxies")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "E")

    ax = axes[2, 1]
    ax.plot(t_year, meta["gi_log"], color="#355070", lw=1.2, label="log10 |GI_N|")
    ax.plot(t_year, meta["oi_log"], color="#bc4749", lw=1.2, label="log10 |OI_N|")
    ax.plot(t_year, _logmag("scaled_jsuncritical"), color="#2a9d8f", lw=1.1, label="log10 |scaled Jsuncritical|")
    ax.plot(t_year, _logmag("scaled_time_norm"), color="#f4a261", lw=1.1, label="log10 |scaled time_norm|")
    ax.plot(t_year, _logmag("scaled_neo_phasing"), color="#6a994e", lw=1.1, label="log10 |scaled neo_phasing|")
    ax.set_ylabel(r"$\log_{10}$ magnitude")
    ax.set_title("GI/OI and Scaled PDF Diagnostics")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    _panel_label(ax, "F")

    for ax in axes.flat:
        ax.set_xlabel(f"Years from {meta['calendar'][0]}")
        for i, _ in enumerate(neo.close_approaches):
            ax.axvline(t_year[cad_idx_all[i]], color="#999999", lw=0.55, alpha=0.12)
        if neo.close_approaches:
            ax.axvline(t_year[cad_idx_all[closest_cad_i]], color="#d62828", lw=0.9, ls="--", alpha=0.55)

    fig.suptitle("NEO Hypothesis Parameters: Publication-Style Diagnostic Overview", fontsize=15, y=0.995)
    _save_figure(fig, "fig_publication_hypothesis_parameters.png", dpi=240)

    diagnostics = report_bits.get("numerical_diagnostics", {})
    global_gate_rows = diagnostics.get("global_residual_blend_selection", [])
    local_gate_rows = diagnostics.get("local_blend_selection", [])
    if global_gate_rows or local_gate_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), facecolor="white")
        gate_specs = [
            (
                axes[0],
                "Global residual gate",
                global_gate_rows,
                float(diagnostics.get("global_residual_blend_strength", 0.0)),
                float(diagnostics.get("global_residual_gate_reference_rmse_km", float("nan"))),
                bool(diagnostics.get("global_residual_gate_accepted", False)),
            ),
            (
                axes[1],
                "Local encounter gate",
                local_gate_rows,
                float(diagnostics.get("local_blend_strength", 0.0)),
                float(diagnostics.get("local_gate_reference_rmse_km", float("nan"))),
                bool(diagnostics.get("local_gate_accepted", False)),
            ),
        ]
        for ax, title, rows, accepted_blend, reference_rmse, accepted in gate_specs:
            if rows:
                blends = np.asarray([float(row.get("blend_strength", np.nan)) for row in rows], dtype=float)
                rmse = np.asarray([float(row.get("rmse_km", np.nan)) for row in rows], dtype=float)
                valid = np.isfinite(blends) & np.isfinite(rmse)
                ax.plot(blends[valid], rmse[valid], marker="o", lw=1.5, color="#12355b", label="calibration RMSE")
                if np.isfinite(reference_rmse):
                    ax.axhline(reference_rmse, color="#6c757d", lw=1.0, ls="--", label="no-correction reference")
                if accepted_blend in blends[valid]:
                    accepted_rmse = float(rmse[valid][np.argmin(np.abs(blends[valid] - accepted_blend))])
                else:
                    accepted_rmse = reference_rmse
                ax.scatter(
                    [accepted_blend],
                    [accepted_rmse],
                    s=95,
                    color="#2a9d8f" if accepted else "#d1495b",
                    edgecolor="black",
                    zorder=5,
                    label="accepted blend" if accepted else "rejected: baseline retained",
                )
                center_metric = np.asarray([float(row.get("center_combined_km_mean", np.nan)) for row in rows], dtype=float)
                if np.any(np.isfinite(center_metric)):
                    ax2 = ax.twinx()
                    ax2.plot(blends, center_metric, marker="s", lw=1.0, color="#edae49", alpha=0.9, label="center objective")
                    ax2.set_ylabel("Encounter-center objective (km)", color="#8a5a00")
                    ax2.tick_params(axis="y", labelcolor="#8a5a00")
                    lines = ax.get_lines() + ax2.get_lines()
                    labels2 = [line.get_label() for line in lines]
                    handles, labels1 = ax.get_legend_handles_labels()
                    ax.legend(handles + [ax2.lines[-1]], labels1 + [labels2[-1]], loc="best", fontsize=8)
                else:
                    ax.legend(loc="best", fontsize=8)
            else:
                ax.text(0.5, 0.5, "No candidate rows", ha="center", va="center", transform=ax.transAxes)
            ax.set_xlabel("Blend strength")
            ax.set_ylabel("Calibration RMSE (km)")
            ax.set_title(title)
            ax.grid(True, alpha=0.25)
        fig.suptitle("Calibration Gate Decisions for TensorFlow Residual Branches", fontsize=13, y=0.99)
        _save_figure(fig, "fig_tensorflow_gate_blend_selection.png", dpi=220)

    baseline_log_for_gate = report_bits.get("global_physics_baseline_log")
    proposal_log_for_gate = report_bits.get("global_residual_full_log")
    local_proposal_log_for_gate = report_bits.get("local_proposal_log")
    if baseline_log_for_gate is not None and proposal_log_for_gate is not None:
        baseline_au = 10.0 ** np.asarray(baseline_log_for_gate, dtype=float)
        proposal_au = 10.0 ** np.asarray(proposal_log_for_gate, dtype=float)
        final_au = np.asarray(pred, dtype=float)
        proposal_correction_km = (proposal_au - baseline_au) * AU_KM
        accepted_correction_km = (final_au - baseline_au) * AU_KM
        fig, axes = plt.subplots(2, 1, figsize=(13.0, 7.6), sharex=True, facecolor="white")
        axes[0].axhline(0.0, color="black", lw=0.8)
        axes[0].plot(t_year, proposal_correction_km, color="#d1495b", lw=0.9, alpha=0.8, label="full TensorFlow global proposal")
        axes[0].plot(t_year, accepted_correction_km, color="#12355b", lw=1.3, label="accepted post-gate correction")
        if local_proposal_log_for_gate is not None:
            local_proposal_au = 10.0 ** np.asarray(local_proposal_log_for_gate, dtype=float)
            local_correction_km = (local_proposal_au - baseline_au) * AU_KM
            axes[0].plot(t_year, local_correction_km, color="#edae49", lw=0.8, alpha=0.75, label="local proposal against baseline")
        for idx in cad_idx_all:
            axes[0].axvline(t_year[idx], color="#999999", lw=0.55, alpha=0.14)
        axes[0].set_ylabel("Correction relative to state-vector baseline (km)")
        axes[0].set_title("TensorFlow Proposed Corrections Versus Accepted Gated Correction")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="best", fontsize=8)

        abs_floor = 1.0
        axes[1].plot(t_year, np.log10(np.maximum(np.abs(proposal_correction_km), abs_floor)), color="#d1495b", lw=0.9, label="|full proposal|")
        axes[1].plot(t_year, np.log10(np.maximum(np.abs(accepted_correction_km), abs_floor)), color="#12355b", lw=1.2, label="|accepted correction|")
        axes[1].fill_between(
            t_year,
            0.0,
            np.asarray(report_bits.get("locality_score", np.zeros_like(t_year)), dtype=float),
            color="#2a9d8f",
            alpha=0.14,
            transform=axes[1].get_xaxis_transform(),
            label="locality support",
        )
        axes[1].set_xlabel(f"Years from {meta['calendar'][0]}")
        axes[1].set_ylabel(r"$\log_{10}(|correction| + 1\,km)$")
        axes[1].set_title("Correction Magnitude and Encounter Locality")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(loc="best", fontsize=8)
        fig.suptitle("TensorFlow Residual Field Under Calibration Gating", fontsize=13, y=0.99)
        _save_figure(fig, "fig_tensorflow_correction_field.png", dpi=220)

    anchor_rows = report_bits.get("anchor_rows", [])
    if anchor_rows:
        labels = [str(row["cad_date_tdb"]).split()[0] for row in anchor_rows]
        cad_km = np.asarray([row["cad_distance_km"] for row in anchor_rows], dtype=float)
        hor_km = np.asarray([row["horizons_sample_distance_km"] for row in anchor_rows], dtype=float)
        ml_km = np.asarray([row["ml_predicted_distance_km"] for row in anchor_rows], dtype=float)
        ml_resid = np.asarray([row["ml_minus_cad_km"] for row in anchor_rows], dtype=float)
        hor_resid = np.asarray([row["horizons_sample_minus_cad_km"] for row in anchor_rows], dtype=float)
        tf_cont_resid = np.asarray([row.get("tensorflow_continuous_minus_cad_km", np.nan) for row in anchor_rows], dtype=float)
        lo_km = np.asarray([row["conformal_lo_km"] for row in anchor_rows], dtype=float)
        hi_km = np.asarray([row["conformal_hi_km"] for row in anchor_rows], dtype=float)
        x = np.arange(len(anchor_rows))

        focus_anchor_index = int(np.argmin(cad_km))
        focus_anchor = anchor_rows[focus_anchor_index]
        focus_jd = float(focus_anchor["cad_jd_tdb"])
        focus_sample_idx = int(np.argmin(np.abs(jd - focus_jd)))
        encounter_window_days = max(float(report_bits.get("zoom_days", 8.0)) * 0.55, 3.0)
        encounter_mask = np.abs(jd - focus_jd) <= encounter_window_days
        if int(np.count_nonzero(encounter_mask)) < 12:
            encounter_window_days = max(float(report_bits.get("zoom_days", 8.0)), 5.0)
            encounter_mask = np.abs(jd - focus_jd) <= encounter_window_days
        encounter_idx = np.where(encounter_mask)[0]
        if len(encounter_idx) > 700:
            keep = np.linspace(0, len(encounter_idx) - 1, 700).astype(int)
            encounter_idx = encounter_idx[keep]

        geo_pos_km = np.asarray(meta["geo_pos_au"], dtype=float) * AU_KM
        encounter_pos_kkm = geo_pos_km[encounter_idx] / 1.0e3
        encounter_hours = (jd[encounter_idx] - focus_jd) * 24.0
        encounter_dist_km = np.linalg.norm(geo_pos_km[encounter_idx], axis=1)
        interpolated_pos_km = np.asarray(
            [
                _local_poly_predict_value(jd, geo_pos_km[:, dim], focus_jd, min_points=9, max_points=17, max_degree=5)
                for dim in range(3)
            ],
            dtype=float,
        )
        los_norm = float(np.linalg.norm(interpolated_pos_km))
        if not math.isfinite(los_norm) or los_norm <= 0.0:
            los_vector = geo_pos_km[focus_sample_idx] / max(float(np.linalg.norm(geo_pos_km[focus_sample_idx])), 1e-300)
        else:
            los_vector = interpolated_pos_km / los_norm
        cad_point_km = los_vector * float(focus_anchor["cad_distance_km"])
        tf_cont_distance_km = float(focus_anchor.get("tensorflow_continuous_distance_km", float("nan")))
        tf_cont_point_km = los_vector * tf_cont_distance_km if math.isfinite(tf_cont_distance_km) else np.full(3, np.nan)
        sample_point_km = geo_pos_km[focus_sample_idx]
        interp_point_km = interpolated_pos_km
        cad_radius_kkm = float(focus_anchor["cad_distance_km"]) / 1.0e3
        tf_radius_kkm = tf_cont_distance_km / 1.0e3 if math.isfinite(tf_cont_distance_km) else float("nan")
        earth_radius_kkm = 6371.0088 / 1.0e3
        geo_radius_kkm = 42164.0 / 1.0e3

        theta = np.linspace(0.0, 2.0 * np.pi, 64)
        phi = np.linspace(0.0, np.pi, 32)
        sphere_x = np.outer(np.cos(theta), np.sin(phi))
        sphere_y = np.outer(np.sin(theta), np.sin(phi))
        sphere_z = np.outer(np.ones_like(theta), np.cos(phi))
        ring_theta = np.linspace(0.0, 2.0 * np.pi, 180)

        fig = plt.figure(figsize=(15.5, 9.0), facecolor="white")
        gs = fig.add_gridspec(2, 3, width_ratios=[1.65, 1.0, 1.0], height_ratios=[1.0, 0.82], wspace=0.25, hspace=0.32)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax3d.plot(
            encounter_pos_kkm[:, 0],
            encounter_pos_kkm[:, 1],
            encounter_pos_kkm[:, 2],
            color="#12355b",
            lw=1.8,
            label="JPL Horizons VECTORS trajectory",
        )
        sc = ax3d.scatter(
            encounter_pos_kkm[:, 0],
            encounter_pos_kkm[:, 1],
            encounter_pos_kkm[:, 2],
            c=encounter_hours,
            cmap="viridis",
            s=12,
            alpha=0.72,
            depthshade=False,
            label="sampled epochs",
        )
        ax3d.plot_surface(
            earth_radius_kkm * sphere_x,
            earth_radius_kkm * sphere_y,
            earth_radius_kkm * sphere_z,
            color="#2a9df4",
            alpha=0.72,
            linewidth=0,
            shade=True,
        )
        ax3d.plot(
            geo_radius_kkm * np.cos(ring_theta),
            geo_radius_kkm * np.sin(ring_theta),
            np.zeros_like(ring_theta),
            color="#8d99ae",
            lw=0.9,
            ls="--",
            alpha=0.75,
            label="GEO radius reference",
        )
        ax3d.plot_wireframe(
            cad_radius_kkm * sphere_x,
            cad_radius_kkm * sphere_y,
            cad_radius_kkm * sphere_z,
            color="#d1495b",
            alpha=0.18,
            linewidth=0.35,
        )
        if math.isfinite(tf_radius_kkm):
            ax3d.plot_wireframe(
                tf_radius_kkm * sphere_x,
                tf_radius_kkm * sphere_y,
                tf_radius_kkm * sphere_z,
                color="#2a9d8f",
                alpha=0.13,
                linewidth=0.28,
            )
        marker_specs = [
            ("nearest Horizons sample", sample_point_km / 1.0e3, "#edae49", 62, "o"),
            ("Horizons local interpolation at CAD epoch", interp_point_km / 1.0e3, "#111111", 72, "^"),
            ("JPL CAD range on Horizons line of sight", cad_point_km / 1.0e3, "#d1495b", 92, "s"),
            ("TensorFlow continuous encounter", tf_cont_point_km / 1.0e3, "#2a9d8f", 112, "*"),
        ]
        for label, point, color, size, marker in marker_specs:
            if np.all(np.isfinite(point)):
                ax3d.scatter([point[0]], [point[1]], [point[2]], s=size, color=color, marker=marker, edgecolor="black", linewidth=0.6, depthshade=False, label=label)
                ax3d.plot([0.0, point[0]], [0.0, point[1]], [0.0, point[2]], color=color, lw=0.85, alpha=0.55)
        lim = float(np.nanmax(np.abs(encounter_pos_kkm))) if len(encounter_pos_kkm) else cad_radius_kkm
        lim = max(lim, cad_radius_kkm * 1.18, geo_radius_kkm * 1.18)
        ax3d.set_xlim(-lim, lim)
        ax3d.set_ylim(-lim, lim)
        ax3d.set_zlim(-lim, lim)
        ax3d.set_xlabel("Geocentric X (10^3 km)")
        ax3d.set_ylabel("Geocentric Y (10^3 km)")
        ax3d.set_zlabel("Geocentric Z (10^3 km)")
        ax3d.set_title("3-D Encounter Geometry")
        ax3d.grid(True, alpha=0.22)
        ax3d.view_init(elev=22, azim=-48)
        try:
            ax3d.set_box_aspect((1.0, 1.0, 1.0))
        except Exception:
            pass
        ax3d.legend(loc="upper left", fontsize=7.5)
        cbar = fig.colorbar(sc, ax=ax3d, shrink=0.58, pad=0.02)
        cbar.set_label("Hours from CAD epoch")

        ax_range = fig.add_subplot(gs[0, 1:])
        ax_range.plot(encounter_hours, encounter_dist_km, color="#12355b", lw=1.8, label="Horizons range")
        ax_range.axvline(0.0, color="black", lw=0.9, ls="--", label="CAD epoch")
        ax_range.axhline(float(focus_anchor["cad_distance_km"]), color="#d1495b", lw=1.2, label="JPL CAD range")
        if math.isfinite(tf_cont_distance_km):
            ax_range.axhline(tf_cont_distance_km, color="#2a9d8f", lw=1.2, label="TensorFlow continuous range")
        ax_range.scatter([float(focus_anchor["sample_time_offset_hours"])], [float(focus_anchor["horizons_sample_distance_km"])], s=58, color="#edae49", edgecolor="black", zorder=5, label="nearest sample")
        ax_range.set_xlabel("Hours from CAD epoch")
        ax_range.set_ylabel("Geocentric range (km)")
        ax_range.set_title("Encounter Range History")
        ax_range.grid(True, alpha=0.25)
        ax_range.legend(loc="best", fontsize=8)

        ax_resid = fig.add_subplot(gs[1, 1])
        residual_labels = ["sample", "interp", "TF continuous"]
        residual_values = [
            float(focus_anchor["ml_minus_cad_km"]),
            float(focus_anchor["ml_interpolated_minus_cad_km"]),
            float(focus_anchor.get("tensorflow_continuous_minus_cad_km", float("nan"))),
        ]
        residual_colors = ["#edae49", "#111111", "#2a9d8f"]
        ax_resid.axhline(0.0, color="black", lw=0.8)
        ax_resid.bar(residual_labels, residual_values, color=residual_colors, alpha=0.9)
        ax_resid.set_ylabel("Residual vs JPL CAD (km)")
        ax_resid.set_title("CAD-Epoch Range Error")
        ax_resid.grid(True, axis="y", alpha=0.25)

        ax_table = fig.add_subplot(gs[1, 2])
        ax_table.axis("off")
        table_rows = [
            ("CAD epoch", str(focus_anchor["cad_date_tdb"])),
            ("CAD range", f"{float(focus_anchor['cad_distance_km']):,.1f} km"),
            ("Nearest sample offset", f"{float(focus_anchor['sample_time_offset_hours']):.3f} h"),
            ("Sample - CAD", f"{float(focus_anchor['ml_minus_cad_km']):,.1f} km"),
            ("Interpolated - CAD", f"{float(focus_anchor['ml_interpolated_minus_cad_km']):,.1f} km"),
            ("TF continuous - CAD", f"{float(focus_anchor.get('tensorflow_continuous_minus_cad_km', float('nan'))):,.1f} km"),
            ("TF model", str(focus_anchor.get("tensorflow_continuous_model", ""))),
            ("TF local CV RMSE", f"{float(focus_anchor.get('tensorflow_continuous_cv_rmse_km', float('nan'))):,.1f} km"),
        ]
        table = ax_table.table(cellText=table_rows, colLabels=["Quantity", "Value"], loc="center", cellLoc="left", colLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(8.0)
        table.scale(1.0, 1.2)
        for key, cell in table.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if key[0] == 0:
                cell.set_facecolor("#f1f3f5")
                cell.set_text_props(weight="bold")
        ax_table.set_title("Comparison Against Online JPL Anchors", pad=6)

        fig.suptitle(f"{neo.fullname}: 3-D Encounter Model Compared With JPL Horizons and CAD", fontsize=14, y=0.985)
        fig.text(
            0.045,
            0.035,
            "CAD provides authoritative close-approach range/time; Horizons VECTORS provide the geocentric state-vector path. CAD and TensorFlow range markers are placed on the Horizons line of sight at the CAD epoch.",
            fontsize=8.2,
            color="#444444",
        )
        fig.subplots_adjust(left=0.045, right=0.985, top=0.92, bottom=0.09)
        _save_figure(fig, "fig_3d_encounter_model.png", dpi=230, tight=False)

        try:
            import json

            def _series(values: Any) -> list[float]:
                return [float(v) for v in np.asarray(values, dtype=float).reshape(-1)]

            sphere_stride = 3
            html_payload = {
                "title": f"{neo.fullname}: 3-D Encounter Model",
                "cadDate": str(focus_anchor["cad_date_tdb"]),
                "sourceText": "State vectors: JPL Horizons VECTORS. Close-approach anchor: JPL SBDB CAD API.",
                "trajectory": {
                    "x": _series(encounter_pos_kkm[:, 0]),
                    "y": _series(encounter_pos_kkm[:, 1]),
                    "z": _series(encounter_pos_kkm[:, 2]),
                    "hours": _series(encounter_hours),
                    "rangeKm": _series(encounter_dist_km),
                },
                "markers": [
                    {"name": label, "x": float(point[0]), "y": float(point[1]), "z": float(point[2]), "color": color, "size": 6 if marker != "*" else 9}
                    for label, point, color, _size, marker in marker_specs
                    if np.all(np.isfinite(point))
                ],
                "earth": {
                    "x": (earth_radius_kkm * sphere_x[::sphere_stride, ::sphere_stride]).tolist(),
                    "y": (earth_radius_kkm * sphere_y[::sphere_stride, ::sphere_stride]).tolist(),
                    "z": (earth_radius_kkm * sphere_z[::sphere_stride, ::sphere_stride]).tolist(),
                },
                "cadShell": {
                    "x": (cad_radius_kkm * sphere_x[::sphere_stride, ::sphere_stride]).tolist(),
                    "y": (cad_radius_kkm * sphere_y[::sphere_stride, ::sphere_stride]).tolist(),
                    "z": (cad_radius_kkm * sphere_z[::sphere_stride, ::sphere_stride]).tolist(),
                },
                "tfShell": {
                    "x": (tf_radius_kkm * sphere_x[::sphere_stride, ::sphere_stride]).tolist() if math.isfinite(tf_radius_kkm) else [],
                    "y": (tf_radius_kkm * sphere_y[::sphere_stride, ::sphere_stride]).tolist() if math.isfinite(tf_radius_kkm) else [],
                    "z": (tf_radius_kkm * sphere_z[::sphere_stride, ::sphere_stride]).tolist() if math.isfinite(tf_radius_kkm) else [],
                },
                "geoRing": {
                    "x": _series(geo_radius_kkm * np.cos(ring_theta)),
                    "y": _series(geo_radius_kkm * np.sin(ring_theta)),
                    "z": _series(np.zeros_like(ring_theta)),
                },
                "summary": table_rows,
            }
            html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{neo.fullname} 3-D Encounter Model</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #17212b; background: #f6f8fa; }}
    header {{ padding: 18px 24px 8px; background: white; border-bottom: 1px solid #d9dee5; }}
    h1 {{ margin: 0 0 6px; font-size: 22px; }}
    p {{ margin: 4px 0; line-height: 1.35; }}
    #wrap {{ display: grid; grid-template-columns: minmax(0, 1fr) 360px; min-height: calc(100vh - 92px); }}
    #plot {{ min-height: 780px; }}
    aside {{ padding: 18px; background: white; border-left: 1px solid #d9dee5; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    td, th {{ border-bottom: 1px solid #e5e8ec; padding: 7px 4px; text-align: left; vertical-align: top; }}
    th {{ color: #445; }}
    .note {{ color: #4b5563; font-size: 13px; }}
  </style>
</head>
<body>
<header>
  <h1>{neo.fullname}: 3-D Encounter Model</h1>
  <p class="note">Comparison sources: JPL Horizons VECTORS trajectory and JPL SBDB CAD close-approach range/time. CAD and TensorFlow markers are range placements along the Horizons line of sight at the CAD epoch.</p>
</header>
<div id="wrap">
  <div id="plot"></div>
  <aside>
    <h2>Encounter Summary</h2>
    <table id="summary"></table>
    <p class="note">Units in the 3-D scene are thousands of kilometers from Earth center. Toggle traces in the legend to isolate the path, CAD shell, or TensorFlow reconstruction.</p>
  </aside>
</div>
<script>
const payload = {json.dumps(html_payload)};
const traces = [
  {{
    type: "scatter3d", mode: "lines+markers", name: "JPL Horizons trajectory",
    x: payload.trajectory.x, y: payload.trajectory.y, z: payload.trajectory.z,
    line: {{color: "#12355b", width: 5}},
    marker: {{size: 2.5, color: payload.trajectory.hours, colorscale: "Viridis", colorbar: {{title: "hours from CAD"}}}},
    text: payload.trajectory.hours.map((h, i) => `t=${{h.toFixed(2)}} h<br>range=${{payload.trajectory.rangeKm[i].toLocaleString(undefined, {{maximumFractionDigits: 1}})}} km`),
    hovertemplate: "%{{text}}<extra></extra>"
  }},
  {{
    type: "surface", name: "Earth", x: payload.earth.x, y: payload.earth.y, z: payload.earth.z,
    opacity: 0.72, colorscale: [[0, "#2a9df4"], [1, "#2a9df4"]], showscale: false, hoverinfo: "skip"
  }},
  {{
    type: "surface", name: "JPL CAD range shell", x: payload.cadShell.x, y: payload.cadShell.y, z: payload.cadShell.z,
    opacity: 0.18, colorscale: [[0, "#d1495b"], [1, "#d1495b"]], showscale: false, hoverinfo: "skip"
  }},
  {{
    type: "surface", name: "TensorFlow range shell", x: payload.tfShell.x, y: payload.tfShell.y, z: payload.tfShell.z,
    opacity: 0.15, colorscale: [[0, "#2a9d8f"], [1, "#2a9d8f"]], showscale: false, hoverinfo: "skip", visible: payload.tfShell.x.length ? true : "legendonly"
  }},
  {{
    type: "scatter3d", mode: "lines", name: "GEO radius reference",
    x: payload.geoRing.x, y: payload.geoRing.y, z: payload.geoRing.z,
    line: {{color: "#8d99ae", width: 2, dash: "dash"}}, hoverinfo: "skip"
  }},
  ...payload.markers.map(m => ({{
    type: "scatter3d", mode: "markers+text", name: m.name,
    x: [m.x], y: [m.y], z: [m.z],
    marker: {{size: m.size, color: m.color, line: {{color: "#111", width: 1}}}},
    text: [m.name], textposition: "top center",
    hovertemplate: `${{m.name}}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>`
  }}))
];
const layout = {{
  paper_bgcolor: "#f6f8fa", plot_bgcolor: "#f6f8fa",
  margin: {{l: 0, r: 0, t: 20, b: 0}},
  legend: {{x: 0.02, y: 0.98, bgcolor: "rgba(255,255,255,0.82)", bordercolor: "#d9dee5", borderwidth: 1}},
  scene: {{
    xaxis: {{title: "X (10^3 km)", zerolinecolor: "#aeb6c2", gridcolor: "#d9dee5"}},
    yaxis: {{title: "Y (10^3 km)", zerolinecolor: "#aeb6c2", gridcolor: "#d9dee5"}},
    zaxis: {{title: "Z (10^3 km)", zerolinecolor: "#aeb6c2", gridcolor: "#d9dee5"}},
    aspectmode: "data",
    camera: {{eye: {{x: 1.55, y: -1.75, z: 1.1}}}}
  }}
}};
Plotly.newPlot("plot", traces, layout, {{responsive: true, displaylogo: false}});
document.getElementById("summary").innerHTML = payload.summary.map(row => `<tr><th>${{row[0]}}</th><td>${{row[1]}}</td></tr>`).join("");
</script>
</body>
</html>
"""
            html_path = output_dir / "fig_3d_encounter_model.html"
            html_path.write_text(html, encoding="utf-8")
            figures.append(str(html_path))
        except Exception:
            pass

        if proposal_log_for_gate is not None:
            proposal_log_arr = np.asarray(proposal_log_for_gate, dtype=float)
            proposal_resid = []
            for row in anchor_rows:
                sample_jd = float(row.get("horizons_sample_jd_tdb", row.get("cad_jd_tdb", float("nan"))))
                idx = int(np.argmin(np.abs(jd - sample_jd)))
                proposal_resid.append(float((10.0 ** proposal_log_arr[idx]) * AU_KM - float(row["cad_distance_km"])))
            proposal_resid_arr = np.asarray(proposal_resid, dtype=float)
            fig, ax = plt.subplots(figsize=(12.8, 5.6), facecolor="white")
            width = 0.20
            ax.axhline(0.0, color="black", lw=0.85)
            ax.bar(x - 1.5 * width, hor_resid, width=width, color="#00798c", label="nearest Horizons sample - CAD")
            ax.bar(x - 0.5 * width, proposal_resid_arr, width=width, color="#edae49", label="full TensorFlow residual proposal - CAD")
            ax.bar(x + 0.5 * width, ml_resid, width=width, color="#d1495b", label="accepted gated surrogate - CAD")
            ax.bar(x + 1.5 * width, tf_cont_resid, width=width, color="#2a9d8f", label="TensorFlow continuous encounter - CAD")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=35, ha="right")
            ax.set_ylabel("Residual against CAD anchor (km)")
            ax.set_title("CAD Anchor Synthesis: Sampling, Neural Proposal, and Accepted Gate Output")
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(loc="best", fontsize=8)
            _save_figure(fig, "fig_tensorflow_anchor_synthesis.png", dpi=220)

        fig, ax = plt.subplots(figsize=(12, 6))
        width = 0.26
        ax.bar(x - width, cad_km, width=width, color="#12355b", label="CAD anchor")
        ax.bar(x, hor_km, width=width, color="#00798c", label="nearest Horizons sample")
        ax.bar(x + width, ml_km, width=width, color="#d1495b", label="surrogate prediction")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("Earth approach distance (km, log scale)")
        ax.set_title("CAD anchor distances vs Horizons samples vs surrogate predictions")
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.legend(loc="best")
        _save_figure(fig, "fig_anchor_distance_comparison.png", dpi=220)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.axhline(0.0, color="black", lw=0.8)
        ax.bar(x - 0.18, hor_resid, width=0.36, color="#00798c", label="Horizons sample - CAD")
        ax.bar(x + 0.18, ml_resid, width=0.36, color="#d1495b", label="surrogate - CAD")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("Residual against CAD anchor (km)")
        ax.set_title("Anchor residuals: sampling error and surrogate error")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="best")
        _save_figure(fig, "fig_anchor_residual_bars.png", dpi=220)

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(cad_km, hor_km, s=54, color="#00798c", label="nearest Horizons sample")
        ax.scatter(cad_km, ml_km, s=54, color="#d1495b", label="surrogate")
        mn = min(float(np.min(cad_km)), float(np.min(hor_km)), float(np.min(ml_km)))
        mx = max(float(np.max(cad_km)), float(np.max(hor_km)), float(np.max(ml_km)))
        ax.plot([mn, mx], [mn, mx], color="black", lw=1.0, label="perfect agreement")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("CAD anchor distance (km)")
        ax.set_ylabel("Predicted/sampled distance (km)")
        ax.set_title("Anchor parity plot")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best")
        _save_figure(fig, "fig_anchor_parity.png", dpi=220)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.errorbar(
            x,
            ml_km,
            yerr=np.vstack([np.maximum(ml_km - lo_km, 0.0), np.maximum(hi_km - ml_km, 0.0)]),
            fmt="o",
            color="#d1495b",
            ecolor="#d1495b",
            elinewidth=1.0,
            capsize=3,
            label="surrogate + conformal band",
        )
        ax.scatter(x, cad_km, color="#12355b", s=48, zorder=4, label="CAD anchor")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("Distance (km, log scale)")
        ax.set_title("CAD anchors against surrogate conformal uncertainty")
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.legend(loc="best")
        _save_figure(fig, "fig_anchor_conformal_intervals.png", dpi=220)

        # 3-D residual trajectory in diagnostic phase space. CAD close-approach
        # rows are scalar range anchors, not full state vectors; plotting them
        # as a physical 3-D orbit creates false geometry and poor scale. This
        # view instead makes the comparison explicit: epoch, CAD range, and
        # surrogate residual form the three axes, with stems to the zero-error
        # plane for immediate visual calibration.
        anchor_jd = np.asarray([float(row["cad_jd_tdb"]) for row in anchor_rows], dtype=float)
        anchor_year = (anchor_jd - jd[0]) / 365.25636
        cad_log_km = np.log10(np.maximum(cad_km, 1.0))
        ca_focus = int(np.argmin(cad_km))
        focus_label = str(anchor_rows[ca_focus]["cad_date_tdb"])
        focus_resid = float(ml_resid[ca_focus])
        focus_frac_ppm = 1.0e6 * focus_resid / max(float(cad_km[ca_focus]), 1.0)

        chrono = np.argsort(anchor_year)
        x3 = anchor_year[chrono]
        y3 = cad_log_km[chrono]
        z3 = ml_resid[chrono]
        max_abs_resid = max(float(np.nanmax(np.abs(ml_resid))), 1.0)
        labels_short = [str(row["cad_date_tdb"]).split()[0] for row in anchor_rows]

        fig = plt.figure(figsize=(14.8, 7.8), facecolor="white")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.78, 1.0], height_ratios=[1.0, 0.92], wspace=0.20, hspace=0.36)
        ax = fig.add_subplot(gs[:, 0], projection="3d")
        ax.plot(x3, y3, z3, color="#243b53", lw=1.7, alpha=0.88, label="chronological residual path")
        for i in chrono:
            stem_color = "#c55a3d" if ml_resid[i] >= 0 else "#287c71"
            ax.plot(
                [anchor_year[i], anchor_year[i]],
                [cad_log_km[i], cad_log_km[i]],
                [0.0, ml_resid[i]],
                color=stem_color,
                lw=1.4,
                alpha=0.72,
            )
        ax.scatter(
            anchor_year,
            cad_log_km,
            ml_resid,
            c=ml_resid,
            cmap="coolwarm",
            vmin=-max_abs_resid,
            vmax=max_abs_resid,
            s=80,
            edgecolor="black",
            linewidth=0.6,
            depthshade=False,
            label="CAD validation anchors",
        )
        ax.scatter(
            [anchor_year[ca_focus]],
            [cad_log_km[ca_focus]],
            [ml_resid[ca_focus]],
            s=210,
            facecolor="none",
            edgecolor="#f2c94c",
            linewidth=2.2,
            depthshade=False,
            label="closest CAD anchor",
        )
        ax.plot(
            [float(np.nanmin(anchor_year)) - 0.2, float(np.nanmax(anchor_year)) + 0.2],
            [float(cad_log_km[ca_focus]), float(cad_log_km[ca_focus])],
            [0.0, 0.0],
            color="#8d99ae",
            lw=1.0,
            ls="--",
            alpha=0.8,
        )
        ax.text(
            anchor_year[ca_focus],
            cad_log_km[ca_focus],
            ml_resid[ca_focus] + 0.08 * max_abs_resid,
            f"closest\n{focus_resid:,.0f} km",
            fontsize=8,
            ha="center",
        )
        ax.set_xlabel(f"Years from {meta['calendar'][0]}", labelpad=10)
        ax.set_ylabel("log10(CAD distance [km])", labelpad=10)
        ax.set_zlabel("ML - CAD residual (km)", labelpad=10)
        ax.set_zlim(-1.18 * max_abs_resid, 1.18 * max_abs_resid)
        ax.set_ylim(float(np.nanmin(cad_log_km)) - 0.18, float(np.nanmax(cad_log_km)) + 0.18)
        ax.set_title("3-D Residual Trajectory in CAD Anchor Space", pad=10)
        ax.grid(True, alpha=0.25)
        ax.view_init(elev=24, azim=-56)
        try:
            ax.set_box_aspect((1.35, 1.0, 0.72))
        except Exception:
            pass
        ax.legend(loc="upper left", fontsize=7.5, frameon=True)

        axr = fig.add_subplot(gs[0, 1])
        order = np.arange(len(anchor_rows))
        colors = np.where(ml_resid >= 0, "#c55a3d", "#287c71")
        axr.axhline(0.0, color="black", lw=0.9)
        axr.bar(order, ml_resid, color=colors, alpha=0.88)
        axr.scatter([ca_focus], [ml_resid[ca_focus]], s=120, facecolor="none", edgecolor="#f2c94c", linewidth=2.0, zorder=5)
        axr.set_xticks(order)
        axr.set_xticklabels(labels_short, rotation=45, ha="right", fontsize=8)
        axr.set_ylabel("ML - CAD (km)")
        axr.set_title("Signed Residuals at CAD Anchors", pad=8)
        axr.set_ylim(-1.18 * max_abs_resid, 1.18 * max_abs_resid)
        axr.grid(True, axis="y", alpha=0.25)

        axt = fig.add_subplot(gs[1, 1])
        axt.axis("off")
        summary_rows = [
            ("CAD epoch", focus_label),
            ("CAD distance", f"{cad_km[ca_focus]:,.0f} km"),
            ("Surrogate distance", f"{ml_km[ca_focus]:,.0f} km"),
            ("ML - CAD", f"{focus_resid:,.0f} km"),
            ("Fractional residual", f"{focus_frac_ppm:,.0f} ppm"),
            ("Nearest Horizons - CAD", f"{hor_resid[ca_focus]:,.0f} km"),
            ("Sample offset", f"{anchor_rows[ca_focus]['sample_time_offset_hours']:.2f} h"),
        ]
        table = axt.table(cellText=summary_rows, colLabels=["Quantity", "Value"], loc="center", cellLoc="left", colLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(8.0)
        table.scale(1.0, 1.18)
        for key, cell in table.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if key[0] == 0:
                cell.set_facecolor("#f1f3f5")
                cell.set_text_props(weight="bold")
        axt.set_title("Closest Anchor Details", pad=6)

        fig.suptitle("Surrogate Residual Against CAD Anchors", fontsize=13, y=0.955)
        fig.text(
            0.045,
            0.045,
            "Diagnostic phase-space view: each point is a JPL CAD close-approach anchor; the vertical coordinate is the no-CAD-trained surrogate residual.",
            fontsize=8.0,
            color="#444444",
        )
        fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.11)
        _save_figure(fig, "fig_3d_surrogate_residual_vs_cad.png", dpi=220, tight=False)

    # Close-approach zoom around the Horizons minimum.
    min_idx = int(np.argmin(dist))
    zoom_mask = np.abs(jd - jd[min_idx]) <= report_bits.get("zoom_days", 12.0)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t_year[zoom_mask], dist[zoom_mask] * AU_KM, lw=2.0, color="#12355b", label="Horizons vector distance")
    if global_pred is not None:
        ax.plot(
            t_year[zoom_mask],
            global_pred[zoom_mask] * AU_KM,
            lw=1.0,
            ls="--",
            color="#6c757d",
            label="global arc model",
        )
    ax.plot(t_year[zoom_mask], pred[zoom_mask] * AU_KM, lw=1.4, color="#d1495b", label="physics-informed ML surrogate")
    ax.fill_between(t_year[zoom_mask], lo[zoom_mask] * AU_KM, hi[zoom_mask] * AU_KM, color="#d1495b", alpha=0.16, label="90% conformal band")
    for ca in neo.close_approaches:
        ca_idx = int(np.argmin(np.abs(jd - ca.jd_tdb)))
        if zoom_mask[ca_idx]:
            ax.scatter(t_year[ca_idx], ca.distance_au * AU_KM, s=54, color="#edae49", edgecolor="black", zorder=5, label="CAD overlay")
    ax.set_yscale("log")
    ax.set_xlabel(f"Years from {meta['calendar'][0]}")
    ax.set_ylabel("Geocentric distance (km, log scale)")
    ax.set_title("Close-approach zoom: refined Horizons window vs surrogate")
    ax.grid(True, which="both", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="best")
    _save_figure(fig, "fig_ml_close_approach_zoom.png", dpi=180)

    if report_bits.get("model_scores"):
        names = list(report_bits["model_scores"].keys())
        rmses = [report_bits["model_scores"][name]["rmse_km"] for name in names]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(range(len(names)), rmses, color="#2e86ab")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_ylabel("Validation RMSE (km)")
        ax.set_title("Model family comparison on blocked validation")
        ax.grid(True, axis="y", alpha=0.25)
        _save_figure(fig, "fig_ml_model_comparison.png", dpi=180)

    if report_bits.get("selection_scores"):
        ranked = sorted(
            report_bits["selection_scores"].items(),
            key=lambda item: item[1]["cv_rmse_km_mean"],
        )
        names = [item[0] for item in ranked]
        means = [item[1]["cv_rmse_km_mean"] for item in ranked]
        stds = [item[1]["cv_rmse_km_std"] for item in ranked]
        selected = str(report_bits.get("selected_primary_model", ""))
        colors = ["#d1495b" if name == selected else "#7d8597" for name in names]
        fig, ax = plt.subplots(figsize=(11.5, 5.2))
        ax.bar(range(len(names)), means, color=colors, alpha=0.9)
        ax.errorbar(range(len(names)), means, yerr=stds, fmt="none", ecolor="black", elinewidth=1.0, capsize=4)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=28, ha="right")
        ax.set_ylabel("Purged CV RMSE (km)")
        ax.set_title("Primary TensorFlow Selection by Purged CV")
        ax.grid(True, axis="y", alpha=0.25)
        _save_figure(fig, "fig_ml_primary_selection_cv.png", dpi=180)

    if report_bits.get("coverage_by_regime"):
        ordered = []
        for regime in ("near", "mid", "far"):
            if regime in report_bits["coverage_by_regime"]:
                ordered.append((regime, report_bits["coverage_by_regime"][regime]))
        if ordered:
            labels = [name for name, _ in ordered]
            coverages = [item["coverage"] for _, item in ordered]
            maes = [item["mae_km"] / 1.0e3 for _, item in ordered]
            fig, ax1 = plt.subplots(figsize=(10.5, 5.0))
            bars = ax1.bar(labels, coverages, color=["#355070", "#6d597a", "#b56576"], alpha=0.88)
            ax1.axhline(0.90, color="black", lw=1.0, ls="--", label="nominal 90%")
            ax1.set_ylim(0.0, 1.05)
            ax1.set_ylabel("Empirical coverage")
            ax1.set_title("Conformal Coverage by Validation Distance Regime")
            ax1.grid(True, axis="y", alpha=0.25)
            ax2 = ax1.twinx()
            ax2.plot(labels, maes, color="#2a9d8f", marker="o", lw=1.3, label="MAE")
            ax2.set_ylabel("MAE (10^3 km)", color="#2a9d8f")
            ax2.tick_params(axis="y", labelcolor="#2a9d8f")
            lines = [bars[0], ax1.lines[0], ax2.lines[0]]
            ax1.legend(lines, ["coverage", "nominal 90%", "MAE"], loc="best")
            _save_figure(fig, "fig_ml_coverage_by_regime.png", dpi=180)

    if report_bits.get("top_features"):
        feats = report_bits["top_features"][:15]
        labels = [f[0] for f in feats][::-1]
        vals = [f[1] for f in feats][::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(labels, vals, color="#00798c")
        ax.set_xlabel("Relative importance")
        ax.set_title("TensorFlow first-layer feature salience")
        ax.grid(True, axis="x", alpha=0.25)
        _save_figure(fig, "fig_ml_feature_importance.png", dpi=180)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(residual_km[val_mask], bins=45, color="#6c757d", alpha=0.82)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_xlabel("Validation residual (km)")
    ax.set_ylabel("Count")
    ax.set_title(
        f"Residual distribution; conformal coverage={report_bits.get('coverage', float('nan')):.1%}"
    )
    ax.grid(True, axis="y", alpha=0.25)
    _save_figure(fig, "fig_ml_residual_distribution.png", dpi=180)

    publication_assets = _write_figure_captions(output_dir, figure_catalog)
    return figures, publication_assets


def run_ml_surrogate(
    neo: NEOObject,
    hypothesis: HypothesisTerms,
    target: str,
    date_min: str,
    date_max: str,
    horizons_step: str,
    output_dir: Path,
    refine_step: str = "1h",
    refine_window_days: float = 5.0,
    refine: bool = True,
    uncertainty_samples: int = 768,
) -> MLSurrogateReport:
    import numpy as np
    tf_version = _tensorflow_available_version()

    geo = fetch_horizons_vectors(target, "500@399", date_min, date_max, horizons_step)
    helio = fetch_horizons_vectors(target, "500@10", date_min, date_max, horizons_step)
    if refine:
        geo, helio = _refine_horizons_near_minima(
            target,
            geo,
            helio,
            refine_step=refine_step,
            window_days=refine_window_days,
            anchor_jds=[ca.jd_tdb for ca in neo.close_approaches],
        )
    X, y, feature_names, meta = _build_ml_feature_matrix(neo, hypothesis, geo, helio)

    n = len(y)
    if n < 80:
        raise SourceError(f"ML surrogate needs at least 80 Horizons samples; got {n}")
    train_mask, calib_mask, val_mask, numerical_diagnostics = _build_time_block_partitions(
        meta["jd"], neo, refine_step, refine_window_days
    )
    if int(train_mask.sum()) < 80 or int(calib_mask.sum()) < 40 or int(val_mask.sum()) < 20:
        raise SourceError("insufficient train/calibration/validation samples after purged blocked split")

    global_physics_baseline_log = np.log10(np.maximum(np.asarray(meta["dist_au"], dtype=float), 1e-300))
    fit_mask = train_mask | calib_mask
    y_train = y[train_mask]
    y_cal = y[calib_mask]
    y_val = y[val_mask]
    sample_weight = _numerical_training_weights(meta, train_mask)
    fit_sample_weight = _numerical_training_weights(meta, fit_mask)
    train_weight = sample_weight[train_mask]
    fit_weight = fit_sample_weight[fit_mask]
    numerical_diagnostics["training_weight_min"] = float(np.min(train_weight))
    numerical_diagnostics["training_weight_median"] = float(np.median(train_weight))
    numerical_diagnostics["training_weight_max"] = float(np.max(train_weight))
    numerical_diagnostics["fit_weight_min"] = float(np.min(fit_weight))
    numerical_diagnostics["fit_weight_median"] = float(np.median(fit_weight))
    numerical_diagnostics["fit_weight_max"] = float(np.max(fit_weight))
    numerical_diagnostics["train_points"] = float(np.count_nonzero(train_mask))
    numerical_diagnostics["calibration_points"] = float(np.count_nonzero(calib_mask))
    numerical_diagnostics["validation_points"] = float(np.count_nonzero(val_mask))

    primary_model_name, primary_model, selection_scores, selection_folds = _select_primary_tensorflow_model(
        X[train_mask],
        y_train,
        train_weight,
        np.asarray(meta["jd"], dtype=float)[train_mask],
        numerical_diagnostics["cad_embargo_days"],
        baseline_log_train=global_physics_baseline_log[train_mask],
    )
    X_train, X_fit, X_val = X[train_mask], X[fit_mask], X[val_mask]
    y_fit = y[fit_mask]
    numerical_diagnostics["primary_model"] = primary_model_name
    numerical_diagnostics["primary_feature_count"] = float(len(feature_names))
    numerical_diagnostics["ml_engine"] = "tensorflow"
    numerical_diagnostics["tensorflow_version"] = tf_version
    numerical_diagnostics["global_target_mode"] = "state_vector_range_residual"
    numerical_diagnostics["primary_selection_folds"] = float(selection_folds)
    numerical_diagnostics["primary_selection_scores"] = selection_scores
    if primary_model_name in selection_scores:
        numerical_diagnostics["selected_primary_cv_rmse_km"] = selection_scores[primary_model_name]["cv_rmse_km_mean"]
        numerical_diagnostics["selected_primary_cv_rmse_std_km"] = selection_scores[primary_model_name]["cv_rmse_km_std"]

    X_local, local_design, local_feature_names = _build_local_refinement_design(
        meta,
        neo,
        refine_window_days,
        base_X=X,
        base_feature_names=feature_names,
    )
    locality_score = np.asarray(local_design["locality_score"], dtype=float)
    local_proposal_taper = np.asarray(local_design["proposal_taper"], dtype=float)
    local_abs_dt_days = np.asarray(local_design["abs_dt_days"], dtype=float)
    local_objective_weight = np.asarray(local_design["objective_weight"], dtype=float)
    local_physics_baseline_log = np.asarray(local_design["physics_taylor_baseline_log"], dtype=float)
    local_encounter_center_jd = np.asarray(local_design["encounter_center_jd"], dtype=float)
    local_encounter_speed_km_s = np.asarray(local_design["encounter_speed_km_s"], dtype=float)
    numerical_diagnostics.update(local_design["diagnostics"])
    numerical_diagnostics["local_target_mode"] = "physics_taylor_correction"

    global_residual_proposal_log = np.asarray(primary_model.predict(X), dtype=float)
    global_residual_blend_strength = 0.0
    global_residual_rows: list[dict[str, float]] = []
    calibration_true_km_for_global = 10.0 ** y_cal * AU_KM
    for blend_strength in np.linspace(0.0, 1.0, 5):
        candidate_log = global_physics_baseline_log[calib_mask] + blend_strength * global_residual_proposal_log[calib_mask]
        candidate_km = 10.0 ** candidate_log * AU_KM
        err = candidate_km - calibration_true_km_for_global
        global_residual_rows.append(
            {
                "blend_strength": float(blend_strength),
                "rmse_km": float(np.sqrt(np.mean(err * err))),
                "mae_km": float(np.mean(np.abs(err))),
            }
        )
    global_no_correction_rmse = float(global_residual_rows[0]["rmse_km"])
    global_best_row = min(global_residual_rows, key=lambda row: (row["rmse_km"], row["mae_km"]))
    if global_best_row["blend_strength"] > 0.0 and global_best_row["rmse_km"] <= global_no_correction_rmse * 0.995:
        global_residual_blend_strength = float(global_best_row["blend_strength"])
    global_train_pred_log = global_physics_baseline_log + global_residual_blend_strength * global_residual_proposal_log
    numerical_diagnostics["global_residual_blend_strength"] = float(global_residual_blend_strength)
    numerical_diagnostics["global_residual_gate_accepted"] = bool(global_residual_blend_strength > 0.0)
    numerical_diagnostics["global_residual_gate_reference_rmse_km"] = float(global_no_correction_rmse)
    numerical_diagnostics["global_residual_gate_best_rmse_km"] = float(global_best_row["rmse_km"])
    numerical_diagnostics["global_residual_blend_selection"] = global_residual_rows
    objective_window_days = float(numerical_diagnostics.get("local_objective_window_days", refine_window_days))
    local_window_multiplier = 1.0
    local_train_mask = train_mask & np.asarray(local_design["encounter_window_mask"], dtype=bool)
    minimum_local_points = max(96, int(np.count_nonzero(train_mask) * 0.06))
    for multiplier in (1.0, 1.25, 1.5, 2.0):
        candidate_mask = train_mask & (local_abs_dt_days <= objective_window_days * multiplier)
        local_train_mask = candidate_mask
        local_window_multiplier = float(multiplier)
        if int(np.count_nonzero(candidate_mask)) >= minimum_local_points:
            break
    local_fit_mask = fit_mask & (local_abs_dt_days <= objective_window_days * local_window_multiplier)
    local_train_weight = sample_weight[local_train_mask] * local_objective_weight[local_train_mask]
    local_train_median = max(float(np.nanmedian(local_train_weight)), 1e-9) if np.any(local_train_mask) else 1.0
    local_train_weight = np.clip(local_train_weight / local_train_median, 0.2, 12.0)
    local_model_name = "NoLocalRefine"
    local_model: Any | None = None
    local_selection_scores: dict[str, dict[str, float]] = {}
    local_selection_folds = 0
    local_clip_scale = 0.0
    local_blend_strength = 0.0
    if int(np.count_nonzero(local_train_mask)) >= 80:
        local_model_name, local_model, local_selection_scores, local_selection_folds, local_clip_scale = _select_local_refinement_model(
            X_local[local_train_mask],
            y[local_train_mask],
            global_train_pred_log[local_train_mask],
            local_physics_baseline_log[local_train_mask],
            locality_score[local_train_mask],
            local_proposal_taper[local_train_mask],
            local_encounter_center_jd[local_train_mask],
            local_encounter_speed_km_s[local_train_mask],
            local_train_weight,
            np.asarray(meta["jd"], dtype=float)[local_train_mask],
            numerical_diagnostics["cad_embargo_days"],
            objective_window_days,
        )
        train_local_correction = np.asarray(local_model.predict(X_local), dtype=float)
        train_local_correction = np.clip(train_local_correction, -local_clip_scale, local_clip_scale)
        train_local_proposal_log = local_physics_baseline_log + train_local_correction
        calibration_candidates = np.linspace(0.0, 1.0, 5)
        calibration_true_km = 10.0 ** y_cal * AU_KM
        best_calibration_rmse = float("inf")
        calibration_rows: list[dict[str, float]] = []
        for blend_strength in calibration_candidates:
            calibration_pred_log = global_train_pred_log[calib_mask] + blend_strength * locality_score[calib_mask] * (
                local_proposal_taper[calib_mask] * (train_local_proposal_log[calib_mask] - global_train_pred_log[calib_mask])
            )
            calibration_pred_km = 10.0 ** calibration_pred_log * AU_KM
            err = calibration_pred_km - calibration_true_km
            rmse_metric = float(np.sqrt(np.mean(err * err)))
            center_stats = _encounter_center_objective(
                np.asarray(meta["jd"], dtype=float)[calib_mask],
                y[calib_mask],
                calibration_pred_log,
                local_encounter_center_jd[calib_mask],
                local_encounter_speed_km_s[calib_mask],
                objective_window_days,
            )
            calibration_rows.append(
                {
                    "blend_strength": float(blend_strength),
                    "rmse_km": float(rmse_metric),
                    "center_combined_km_mean": float(center_stats.get("combined_km_mean", float("nan"))),
                    "center_timing_hours_mean": float(center_stats.get("timing_hours_mean", float("nan"))),
                    "center_depth_error_km_mean": float(center_stats.get("depth_error_km_mean", float("nan"))),
                }
            )
            best_calibration_rmse = min(best_calibration_rmse, rmse_metric)
        blend_tolerance = max(best_calibration_rmse * 0.02, 5.0e3)
        eligible_rows = [
            row
            for row in calibration_rows
            if row["rmse_km"] <= best_calibration_rmse + blend_tolerance
        ]
        chosen_row = min(
            eligible_rows or calibration_rows,
            key=lambda row: (
                row["center_combined_km_mean"] if math.isfinite(row["center_combined_km_mean"]) else float("inf"),
                row["rmse_km"],
            ),
        )
        no_local_rmse = float(calibration_rows[0]["rmse_km"]) if calibration_rows else float("inf")
        if chosen_row["blend_strength"] > 0.0 and chosen_row["rmse_km"] <= no_local_rmse * 0.995:
            local_blend_strength = float(chosen_row["blend_strength"])
        else:
            local_blend_strength = 0.0
        numerical_diagnostics["local_gate_accepted"] = bool(local_blend_strength > 0.0)
        numerical_diagnostics["local_gate_reference_rmse_km"] = float(no_local_rmse)
        numerical_diagnostics["local_gate_best_rmse_km"] = float(chosen_row["rmse_km"])
        numerical_diagnostics["local_blend_selection"] = calibration_rows
        numerical_diagnostics["local_blend_selection_rmse_tolerance_km"] = float(blend_tolerance)
    numerical_diagnostics["local_refinement_model"] = local_model_name
    numerical_diagnostics["local_selection_folds"] = float(local_selection_folds)
    numerical_diagnostics["local_selection_scores"] = local_selection_scores
    numerical_diagnostics["local_objective_window_multiplier"] = float(local_window_multiplier)
    numerical_diagnostics["local_objective_window_days_effective"] = float(objective_window_days * local_window_multiplier)
    numerical_diagnostics["local_train_points"] = float(np.count_nonzero(local_train_mask))
    numerical_diagnostics["local_fit_points"] = float(np.count_nonzero(local_fit_mask))
    numerical_diagnostics["local_blend_strength"] = float(local_blend_strength)

    _fit_model_with_weights(primary_model, X_fit, y_fit - global_physics_baseline_log[fit_mask], fit_weight)
    global_residual_proposal_log = np.asarray(primary_model.predict(X), dtype=float)
    global_residual_full_log = global_physics_baseline_log + global_residual_proposal_log
    global_pred_log = global_physics_baseline_log + global_residual_blend_strength * global_residual_proposal_log
    local_proposal_log = np.asarray(local_physics_baseline_log, dtype=float)
    if local_model is not None and int(np.count_nonzero(local_fit_mask)) >= 80:
        local_fit_weight = fit_sample_weight[local_fit_mask] * local_objective_weight[local_fit_mask]
        local_fit_median = max(float(np.nanmedian(local_fit_weight)), 1e-9)
        local_fit_weight = np.clip(local_fit_weight / local_fit_median, 0.2, 12.0)
        local_fit_correction = y[local_fit_mask] - local_physics_baseline_log[local_fit_mask]
        _fit_model_with_weights(local_model, X_local[local_fit_mask], local_fit_correction, local_fit_weight)
        local_clip_scale = max(local_clip_scale, float(np.quantile(np.abs(local_fit_correction), 0.98)))
        local_correction_prediction = np.asarray(local_model.predict(X_local), dtype=float)
        local_correction_prediction = np.clip(local_correction_prediction, -local_clip_scale, local_clip_scale)
        local_proposal_log = local_physics_baseline_log + local_correction_prediction
    global_local_name = f"{primary_model_name}+{local_model_name}" if local_model is not None else primary_model_name
    pred_log = global_pred_log + local_blend_strength * locality_score * (
        local_proposal_taper * (local_proposal_log - global_pred_log)
    )
    numerical_diagnostics["primary_model"] = global_local_name
    numerical_diagnostics["global_model_name"] = primary_model_name
    numerical_diagnostics["local_feature_count"] = float(len(local_feature_names))
    numerical_diagnostics["local_clip_scale_log10_au"] = float(local_clip_scale)

    model_predictions: dict[str, Any] = {}
    model_scores: dict[str, dict[str, float]] = {}
    global_val_pred_log = global_pred_log[val_mask]
    global_true_km = 10.0 ** y_val * AU_KM
    global_pred_km = 10.0 ** global_val_pred_log * AU_KM
    global_err_km = global_pred_km - global_true_km
    model_scores["GlobalOnly"] = {
        "mae_km": float(np.mean(np.abs(global_err_km))),
        "median_ae_km": float(np.median(np.abs(global_err_km))),
        "rmse_km": float(np.sqrt(np.mean(global_err_km * global_err_km))),
        "r2_log": _r2_score_np(y_val, global_val_pred_log),
    }
    model_predictions[global_local_name] = np.asarray(pred_log, dtype=float)
    primary_pred_val = model_predictions[global_local_name][val_mask]
    primary_true_km = 10.0 ** y_val * AU_KM
    primary_pred_km = 10.0 ** primary_pred_val * AU_KM
    primary_err_km = primary_pred_km - primary_true_km
    model_scores[global_local_name] = {
        "mae_km": float(np.mean(np.abs(primary_err_km))),
        "median_ae_km": float(np.median(np.abs(primary_err_km))),
        "rmse_km": float(np.sqrt(np.mean(primary_err_km * primary_err_km))),
        "r2_log": _r2_score_np(y_val, primary_pred_val),
    }
    if primary_model_name in selection_scores:
        model_scores[global_local_name].update(selection_scores[primary_model_name])
    ensemble_weights = {name: (1.0 if name == global_local_name else 0.0) for name in model_scores}
    numerical_diagnostics["diagnostic_comparator_models"] = float(max(len(model_scores) - 2, 0))
    cal_scores = np.abs(pred_log[calib_mask] - y_cal)
    conformal_q90 = float(np.quantile(cal_scores, 0.90))
    local_q90 = _localized_conformal_widths(meta["jd"], 10.0 ** y, calib_mask, cal_scores)
    lo_log = pred_log - local_q90
    hi_log = pred_log + local_q90

    dist_true = 10.0 ** y
    dist_pred = 10.0 ** pred_log
    cal_true = dist_true[calib_mask]
    val_true = dist_true[val_mask]
    val_pred = dist_pred[val_mask]
    val_err_au = val_pred - val_true
    mae_km = float(np.mean(np.abs(val_err_au)) * AU_KM)
    median_ae_km = _median_absolute_error_np(val_true * AU_KM, val_pred * AU_KM)
    rmse_km = float(np.sqrt(np.mean(val_err_au * val_err_au)) * AU_KM)
    r2_log = _r2_score_np(y_val, pred_log[val_mask])
    cal_covered = (10.0 ** lo_log[calib_mask] <= cal_true) & (cal_true <= 10.0 ** hi_log[calib_mask])
    conformal_covered = (10.0 ** lo_log[val_mask] <= val_true) & (val_true <= 10.0 ** hi_log[val_mask])
    calibration_coverage = float(np.mean(cal_covered))
    conformal_coverage = float(np.mean(conformal_covered))
    conformal_width_km = float(np.median((10.0 ** hi_log - 10.0 ** lo_log) * AU_KM))
    mae_boot = _bootstrap_metric_band(val_true * AU_KM, val_pred * AU_KM, "mae")
    rmse_boot = _bootstrap_metric_band(val_true * AU_KM, val_pred * AU_KM, "rmse")
    regime_coverage = _coverage_by_distance_regime(
        val_true,
        conformal_covered,
        val_pred * AU_KM,
        val_true * AU_KM,
    )
    numerical_diagnostics["calibration_conformal_q90_log10_au"] = conformal_q90
    numerical_diagnostics["localized_conformal_q90_median_log10_au"] = float(np.median(local_q90))
    numerical_diagnostics["calibration_interval_coverage"] = calibration_coverage
    numerical_diagnostics["validation_median_ae_km"] = median_ae_km
    numerical_diagnostics["validation_r2_log"] = r2_log
    numerical_diagnostics["validation_mae_bootstrap_90pct_km"] = mae_boot
    numerical_diagnostics["validation_rmse_bootstrap_90pct_km"] = rmse_boot
    numerical_diagnostics["coverage_by_distance_regime"] = regime_coverage
    numerical_diagnostics["global_only_validation_mae_km"] = model_scores["GlobalOnly"]["mae_km"]
    numerical_diagnostics["global_only_validation_rmse_km"] = model_scores["GlobalOnly"]["rmse_km"]
    numerical_diagnostics["local_refinement_mae_gain_km"] = model_scores["GlobalOnly"]["mae_km"] - mae_km
    numerical_diagnostics["local_refinement_rmse_gain_km"] = model_scores["GlobalOnly"]["rmse_km"] - rmse_km
    validation_center_stats = _encounter_center_objective(
        np.asarray(meta["jd"], dtype=float)[val_mask],
        y[val_mask],
        pred_log[val_mask],
        local_encounter_center_jd[val_mask],
        local_encounter_speed_km_s[val_mask],
        objective_window_days,
    )
    if int(validation_center_stats.get("encounter_count", 0.0)) > 0:
        numerical_diagnostics["validation_center_timing_hours_mean"] = float(validation_center_stats["timing_hours_mean"])
        numerical_diagnostics["validation_center_depth_error_km_mean"] = float(validation_center_stats["depth_error_km_mean"])
        numerical_diagnostics["validation_center_combined_km_mean"] = float(validation_center_stats["combined_km_mean"])
    local_val_mask = val_mask & (local_abs_dt_days <= objective_window_days * local_window_multiplier)
    if int(np.count_nonzero(local_val_mask)) >= 12:
        local_true_km = 10.0 ** y[local_val_mask] * AU_KM
        local_baseline_km = 10.0 ** local_physics_baseline_log[local_val_mask] * AU_KM
        local_global_km = 10.0 ** global_pred_log[local_val_mask] * AU_KM
        local_tapered_proposal_log = global_pred_log[local_val_mask] + local_proposal_taper[local_val_mask] * (
            local_proposal_log[local_val_mask] - global_pred_log[local_val_mask]
        )
        local_proposal_km = 10.0 ** local_tapered_proposal_log * AU_KM
        numerical_diagnostics["local_window_validation_points"] = float(np.count_nonzero(local_val_mask))
        numerical_diagnostics["local_window_baseline_mae_km"] = float(np.mean(np.abs(local_baseline_km - local_true_km)))
        numerical_diagnostics["local_window_global_mae_km"] = float(np.mean(np.abs(local_global_km - local_true_km)))
        numerical_diagnostics["local_window_proposal_mae_km"] = float(np.mean(np.abs(local_proposal_km - local_true_km)))

    anchor_rows = _build_anchor_validation_rows(neo, meta, pred_log, lo_log, hi_log, global_pred_log=global_pred_log)
    if anchor_rows:
        sample_anchor_resid = np.asarray([row["ml_minus_cad_km"] for row in anchor_rows], dtype=float)
        interp_anchor_resid = np.asarray([row["ml_interpolated_minus_cad_km"] for row in anchor_rows], dtype=float)
        tf_cont_anchor_resid = np.asarray([row["tensorflow_continuous_minus_cad_km"] for row in anchor_rows], dtype=float)
        numerical_diagnostics["cad_anchor_sample_rmse_km"] = float(np.sqrt(np.mean(sample_anchor_resid * sample_anchor_resid)))
        numerical_diagnostics["cad_anchor_interpolated_rmse_km"] = float(np.sqrt(np.mean(interp_anchor_resid * interp_anchor_resid)))
        numerical_diagnostics["cad_anchor_tensorflow_continuous_rmse_km"] = float(np.sqrt(np.mean(tf_cont_anchor_resid * tf_cont_anchor_resid)))
        numerical_diagnostics["cad_anchor_sample_mae_km"] = float(np.mean(np.abs(sample_anchor_resid)))
        numerical_diagnostics["cad_anchor_interpolated_mae_km"] = float(np.mean(np.abs(interp_anchor_resid)))
        numerical_diagnostics["cad_anchor_tensorflow_continuous_mae_km"] = float(np.mean(np.abs(tf_cont_anchor_resid)))
        nearest_anchor = min(anchor_rows, key=lambda row: row["cad_distance_km"])
        numerical_diagnostics["nearest_cad_tensorflow_continuous_error_km"] = float(nearest_anchor["tensorflow_continuous_minus_cad_km"])
        numerical_diagnostics["nearest_cad_sample_error_km"] = float(nearest_anchor["ml_minus_cad_km"])
        numerical_diagnostics["nearest_cad_interpolated_error_km"] = float(nearest_anchor["ml_interpolated_minus_cad_km"])
        numerical_diagnostics["tensorflow_continuous_anchor_gate_accepted"] = bool(
            numerical_diagnostics["cad_anchor_tensorflow_continuous_rmse_km"]
            < min(
                numerical_diagnostics["cad_anchor_sample_rmse_km"],
                numerical_diagnostics["cad_anchor_interpolated_rmse_km"],
            )
        )

    true_min_idx = int(np.argmin(dist_true))
    pred_min_idx = int(np.argmin(dist_pred))
    nearest_error_km = float((dist_pred[pred_min_idx] - dist_true[pred_min_idx]) * AU_KM)

    cad_error: float | None = None
    nearest_cad = _nearest_approach(neo.close_approaches)
    if nearest_cad is not None:
        cad_idx = int(np.argmin(np.abs(meta["jd"] - nearest_cad.jd_tdb)))
        cad_error = float((dist_pred[cad_idx] - nearest_cad.distance_au) * AU_KM)

    top_features: list[tuple[str, float]] = []
    if getattr(primary_model, "feature_importances_", None) is not None:
        importances = getattr(primary_model, "feature_importances_")
        total = float(np.sum(importances)) or 1.0
        order = np.argsort(importances)[::-1]
        top_features = [(feature_names[int(i)], float(importances[int(i)] / total)) for i in order[:20]]
    if local_model is not None and getattr(local_model, "feature_importances_", None) is not None:
        local_importances = getattr(local_model, "feature_importances_")
        local_total = float(np.sum(local_importances)) or 1.0
        local_order = np.argsort(local_importances)[::-1]
        numerical_diagnostics["local_top_features"] = [
            (local_feature_names[int(i)], float(local_importances[int(i)] / local_total))
            for i in local_order[:10]
        ]

    table_paths = _write_anchor_tables(output_dir, anchor_rows)
    table_paths.extend(_write_publication_tables(output_dir, meta, pred_log, lo_log, hi_log, global_pred_log, locality_score, calib_mask, val_mask))
    table_paths.extend(_write_tensorflow_gate_tables(output_dir, numerical_diagnostics, anchor_rows, meta, global_residual_full_log))
    uncertainty_table_paths, uncertainty_figures, uncertainty_publication_assets = _write_uncertainty_propagation(
        output_dir,
        neo,
        hypothesis,
        geo,
        helio,
        anchor_rows,
        uncertainty_samples,
        numerical_diagnostics,
    )
    table_paths.extend(uncertainty_table_paths)
    bits = {
        "mae_km": mae_km,
        "rmse_km": rmse_km,
        "model_scores": model_scores,
        "selection_scores": selection_scores,
        "selected_primary_model": primary_model_name,
        "global_pred_log": global_pred_log,
        "global_physics_baseline_log": global_physics_baseline_log,
        "global_residual_proposal_log": global_residual_proposal_log,
        "global_residual_full_log": global_residual_full_log,
        "local_proposal_log": local_proposal_log,
        "locality_score": locality_score,
        "coverage_by_regime": regime_coverage,
        "top_features": top_features,
        "coverage": conformal_coverage,
        "zoom_days": max(refine_window_days * 1.6, 8.0),
        "anchor_rows": anchor_rows,
        "numerical_diagnostics": numerical_diagnostics,
    }
    figures, publication_assets = _write_ml_plots(output_dir, neo, meta, pred_log, lo_log, hi_log, val_mask, bits)
    figures.extend(uncertainty_figures)
    publication_assets.extend(uncertainty_publication_assets)

    return MLSurrogateReport(
        enabled=True,
        method="Physics-informed no-CAD-anchor surrogate: a global TensorFlow/Keras tabular neural model selected on purged training folds to learn residual correction to the state-vector range baseline, plus an encounter-centered TensorFlow local specialist that learns correction to a state-vector Taylor baseline within refined windows, and a TensorFlow kernel-ridge continuous-time encounter reconstructor for CAD-epoch diagnostics; residual branches are blended only when the unchanged calibration gate proves value on untouched chronology",
        training_label_source="JPL Horizons VECTORS geocentric range samples only; CAD close approaches are validation overlays, not training labels.",
        feature_names=feature_names,
        n_samples=n,
        n_train=int(train_mask.sum()),
        n_calibration=int(calib_mask.sum()),
        n_validation=int(val_mask.sum()),
        horizons_step=f"{horizons_step} + refinement {refine_step} within +/-{refine_window_days:g}d of coarse minima" if refine else horizons_step,
        validation_mae_km=mae_km,
        validation_rmse_km=rmse_km,
        nearest_horizons_date=meta["calendar"][true_min_idx],
        nearest_horizons_distance_au=float(dist_true[true_min_idx]),
        nearest_ml_date=meta["calendar"][pred_min_idx],
        nearest_ml_distance_au=float(dist_pred[pred_min_idx]),
        nearest_ml_error_km=nearest_error_km,
        cad_validation_error_km=cad_error,
        model_scores=model_scores,
        ensemble_weights=ensemble_weights,
        numerical_diagnostics=numerical_diagnostics,
        conformal_90_width_km_median=conformal_width_km,
        conformal_90_coverage=conformal_coverage,
        top_features=top_features,
        anchor_validation=anchor_rows,
        figures=figures,
        tables=table_paths,
        publication_assets=publication_assets,
        caveats=[
            "The model is a surrogate trained from Horizons state-vector-derived samples, not an independent orbit determination from raw astrometry.",
            "TensorFlow/Keras neural regressors are the sole point-prediction engines in this build; scikit-learn model families are not used.",
            "Neural residual branches are calibration-gated against the state-vector physics baseline; a zero accepted blend is a documented rejection of the TensorFlow proposal, not a hidden failure or an independent ML victory.",
            "The TensorFlow continuous-time encounter reconstructor uses Horizons state-vector samples around the CAD epoch and does not use CAD distance as a training label; its CAD residual is therefore a reconstruction diagnostic, not an orbit-determination replacement.",
            "The covariance propagation layer uses SBDB covariance clones and a two-body element propagation centered on CAD anchors; the GI_N/OI_N cascade adjustment is an adaptive uncertainty diagnostic, not a replacement for JPL covariance transport or force modeling.",
            "CAD close approaches are not used as training labels, but they come from the same JPL ecosystem and are only a validation overlay.",
            "Close-approach accuracy is limited by Horizons sampling and refinement cadence; anchor tables now include local polynomial interpolation at the CAD epoch, but use --refine-step 15m or finer for publication-grade close-approach analysis.",
            "ML/DL residuals must be reported with the plots; do not replace Horizons/CAD operational products with this surrogate.",
        ],
    )


def build_standard_assessment(neo: NEOObject) -> StandardAssessment:
    nearest = _nearest_approach(neo.close_approaches)
    cad_unavailable = any("Close Approach Data API (unavailable)" in source.name for source in neo.sources)
    h = neo.physical.absolute_magnitude_h
    moid = neo.elements.moid_au
    pha_by_rule = None
    if h is not None and moid is not None:
        pha_by_rule = moid <= 0.05 and h <= 22.0

    notes = [
        "Standard close approaches are reported directly from JPL CAD; this script does not fit or overwrite them.",
        "Sentry status is reported directly from JPL Sentry; absence/removal is not converted into a numeric impact probability.",
    ]
    if neo.sentry.raw_status == "removed":
        notes.append(f"Sentry reports this object was removed on {neo.sentry.removed_date}.")
    if cad_unavailable:
        notes.append("CAD close-approach API was unavailable for this run; CAD overlays and CAD-anchor gates are marked unavailable.")
    elif nearest:
        notes.append(
            f"Nearest listed Earth approach in requested window: {nearest.calendar_date_tdb}, "
            f"{nearest.distance_au:.15g} au, v_rel={nearest.v_rel_km_s} km/s."
        )
    else:
        notes.append("No CAD Earth close approaches matched the requested date/distance filters.")

    return StandardAssessment(
        source="NASA/JPL SBDB, CAD, and Sentry APIs",
        nearest_approach=nearest,
        sentry_status=neo.sentry,
        pha_by_cneos_rule=pha_by_rule,
        notes=notes,
    )


def analyze(target: str, date_min: str, date_max: str, dist_max: str) -> AnalysisReport:
    neo = load_neo(target, date_min, date_max, dist_max)
    return AnalysisReport(
        generated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        target=target,
        standard=build_standard_assessment(neo),
        hypothesis=evaluate_hypothesis(neo),
        object=neo,
    )


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"{type(obj)!r} is not JSON serializable")


def _json_sanitize(obj: Any) -> Any:
    """Convert generated artifacts to strict-JSON-safe primitive values."""
    if hasattr(obj, "__dataclass_fields__"):
        return _json_sanitize(asdict(obj))
    if isinstance(obj, dict):
        return {str(key): _json_sanitize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return _json_sanitize(item())
        except (TypeError, ValueError):
            pass
    return obj


def write_json_artifact(path: Path, payload: Any) -> None:
    """Write and immediately validate a strict generated JSON artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_sanitize(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    validate_json_artifact(path)


def print_report(report: AnalysisReport) -> None:
    obj = report.object
    elems = obj.elements
    hyp = report.hypothesis
    std = report.standard
    nearest = std.nearest_approach

    print("=" * 88)
    print(f"CLEAN NEO HYPOTHESIS ANALYSIS - {obj.fullname}")
    print("=" * 88)
    print(f"Generated UTC: {report.generated_utc}")
    print()
    print("[ONLINE SOURCE SUMMARY]")
    for source in obj.sources:
        version = f" v{source.version}" if source.version else ""
        print(f"  - {source.name}{version}: {source.url}")
    print()
    print("[STANDARD NASA/JPL FACTS]")
    print(f"  Object class from SBDB: {obj.orbit_class_code} ({obj.orbit_class_name})")
    print(f"  Computed CNEOS group:   {hyp.inputs.neo_group_from_orbit}")
    print(f"  NEO / PHA flags:        neo={obj.neo}, pha={obj.pha}, pha_by_rule={std.pha_by_cneos_rule}")
    print(f"  Orbit ID / condition:   {elems.orbit_id} / {elems.condition_code}")
    print(f"  a, e, q, Q, i:          {elems.semi_major_axis_au:.15g} au, {elems.eccentricity:.15g}, "
          f"{elems.perihelion_au:.15g} au, {elems.aphelion_au:.15g} au, {elems.inclination_deg:.12g} deg")
    print(f"  MOID / H / diameter:    {elems.moid_au} au, H={obj.physical.absolute_magnitude_h}, "
          f"D={obj.physical.diameter_km} km")
    if nearest:
        print(f"  Nearest CAD approach:   {nearest.calendar_date_tdb} TDB")
        print(f"                         dist={nearest.distance_au:.15g} au "
              f"({nearest.distance_au * AU_KM:,.0f} km), v_rel={nearest.v_rel_km_s} km/s")
    print(f"  Sentry:                 {obj.sentry.raw_status}"
          + (f" ({obj.sentry.removed_date})" if obj.sentry.removed_date else ""))
    for note in std.notes:
        print(f"  note: {note}")
    print()
    print("[PDF HYPOTHESIS DIAGNOSTIC]")
    print(f"  Gamma rule:             {hyp.inputs.gamma_rule}")
    print(f"  gamma:                  {hyp.inputs.gamma_ratio:.12g}")
    print(f"  U speed source/value:   {hyp.inputs.selected_approach_date or 'SBDB period-derived mean'}; "
          f"{hyp.inputs.orbital_speed_m_s:.9g} m/s")
    print(f"  orbital tilt parameter: {hyp.inputs.orbital_tilt_rad:.9e} rad "
          f"({hyp.inputs.orbital_tilt_deg:.9g} deg)")
    print(f"  Seqcr / TrajLoss:       {hyp.seqcr:.9e} / {hyp.trajectory_loss:.9e}")
    print(f"  raw ecc/SMA output:     e={hyp.new_eccentricity_raw:.9e}, "
          f"a={hyp.new_semi_major_axis_m / AU_M:.9e} au")
    print(f"  likelihood proxy:       raw={hyp.likelihood_proxy_raw:.9e}, "
          f"unit={hyp.likelihood_unit_interval:.6f}, band={hyp.likelihood_band}")
    print(f"  GI_N / OI_N diagnostic: GI_N={hyp.gi_n_raw:.9e}, OI_N={hyp.oi_n_raw:.9e}")
    print()
    print("  Scaled PDF terms:")
    for key, value in hyp.scaled_terms.items():
        print(f"    {key:32s} {value:.9e}")
    print()
    print("  Range-preserved PDF terms:")
    for key, stats in hyp.range_terms.items():
        print(f"    {key:32s} low={stats.low:.9e} median={stats.median:.9e} high={stats.high:.9e}")
    print()
    print("[CAVEATS]")
    for caveat in hyp.caveats:
        wrapped = textwrap.wrap(caveat, width=82)
        print(f"  - {wrapped[0]}")
        for line in wrapped[1:]:
            print(f"    {line}")
    if report.dynamics is not None:
        dyn = report.dynamics
        print()
        print("[DYNAMICS-FIRST CASCADE PROPAGATION]")
        print(f"  Method:                 {dyn.method}")
        print(f"  Force model:            {dyn.force_model}")
        print(f"  Integrator:             {dyn.integrator}")
        print(f"  Prediction mode:        {dyn.numerical_diagnostics.get('prediction_mode', 'unknown')}")
        print(f"  Forecast tier:          {dyn.numerical_diagnostics.get('forecast_tier_label', 'unknown')}")
        print(f"  Trust claim:            {dyn.numerical_diagnostics.get('trust_claim', 'unknown')}")
        print(f"  Samples:                {dyn.n_samples}  (step={dyn.horizons_step})")
        print(f"  Horizons validation:    MAE={dyn.validation_mae_km:,.0f} km, RMSE={dyn.validation_rmse_km:,.0f} km")
        if dyn.numerical_diagnostics:
            print("  Forecast protocol:      "
                  f"{dyn.numerical_diagnostics.get('forecast_protocol', 'unknown')}; "
                  f"validation from {dyn.numerical_diagnostics.get('validation_start_date_tdb', 'arc start')} "
                  f"({dyn.numerical_diagnostics.get('validation_sample_count', dyn.n_samples)} samples)")
            print("  Cascade controls:       "
                  f"weights=({dyn.numerical_diagnostics.get('cascade_vector_weight_velocity', float('nan')):.3g}, "
                  f"{dyn.numerical_diagnostics.get('cascade_vector_weight_radial', float('nan')):.3g}, "
                  f"{dyn.numerical_diagnostics.get('cascade_vector_weight_normal', float('nan')):.3g}), "
                  f"source={dyn.numerical_diagnostics.get('cascade_acceleration_source', 'unknown')}")
            print("  N-body perturbations:   "
                  f"frame={dyn.numerical_diagnostics.get('dynamics_frame', 'unknown')}, "
                  f"{dyn.numerical_diagnostics.get('nbody_perturber_count', 0.0):.0f} bodies "
                  f"({dyn.numerical_diagnostics.get('nbody_perturbers', 'none')})")
            print("  Integration control:    "
                  f"method={dyn.numerical_diagnostics.get('integrator_method', 'unknown')}, "
                  f"rtol={dyn.numerical_diagnostics.get('integrator_rtol', float('nan')):.1e}, "
                  f"atol={dyn.numerical_diagnostics.get('integrator_atol', float('nan')):.1e}, "
                  f"refreshes={dyn.numerical_diagnostics.get('state_refresh_count', 0.0):.0f}")
            print("  Fidelity terms:         "
                  f"solar_GR={dyn.numerical_diagnostics.get('solar_relativity_enabled', False)}, "
                  f"standard_A1A2A3={dyn.numerical_diagnostics.get('standard_nongrav_enabled', False)}, "
                  f"phase={dyn.numerical_diagnostics.get('phase_warp_application', 'unknown')}")
            print("  Cascade strength:       "
                  f"median={dyn.numerical_diagnostics.get('cascade_acceleration_au_d2_median', float('nan')):.3e} au/d^2, "
                  f"max={dyn.numerical_diagnostics.get('cascade_acceleration_au_d2_max', float('nan')):.3e} au/d^2")
            print("  Phase warp:             "
                  f"gain={dyn.numerical_diagnostics.get('phase_warp_gain', float('nan')):.3g}, "
                  f"median_acc={dyn.numerical_diagnostics.get('phase_acceleration_au_d2_median', float('nan')):.3e} au/d^2, "
                  f"max_acc={dyn.numerical_diagnostics.get('phase_acceleration_au_d2_max', float('nan')):.3e} au/d^2")
            if dyn.numerical_diagnostics.get("cad_anchor_integrated_rmse_km") is not None:
                print("  CAD anchor residuals:   "
                      f"MAE={dyn.numerical_diagnostics.get('cad_anchor_integrated_mae_km', float('nan')):,.0f} km, "
                      f"RMSE={dyn.numerical_diagnostics.get('cad_anchor_integrated_rmse_km', float('nan')):,.0f} km")
            if dyn.numerical_diagnostics.get("covariance_uncertainty_status") == "ok":
                print("  Covariance cascade:     "
                      f"median cov90={dyn.numerical_diagnostics.get('covariance_width90_km_median', float('nan')):,.1f} km, "
                      f"GI/OI cov90={dyn.numerical_diagnostics.get('gi_oi_cascade_width90_km_median', float('nan')):,.1f} km")
        print(f"  Horizons nearest:       {dyn.nearest_horizons_date}, {dyn.nearest_horizons_distance_au:.9e} au")
        print(f"  Integrated nearest:     {dyn.nearest_integrated_date}, {dyn.nearest_integrated_distance_au:.9e} au")
        print(f"  Integrated min error:   {dyn.nearest_integrated_error_km:,.0f} km")
        if dyn.cad_validation_error_km is not None:
            print(f"  Nearest CAD error:      {dyn.cad_validation_error_km:,.0f} km")
        if dyn.anchor_validation:
            print("  Anchor validation table:")
            print("    CAD epoch              CAD km     Integrated-CAD km  Horizons interp-CAD km")
            for row in dyn.anchor_validation:
                print(
                    f"    {row['cad_date_tdb']:<20s} "
                    f"{row['cad_distance_km']:>10,.0f} "
                    f"{row['integrated_minus_cad_km']:>21,.0f} "
                    f"{row['horizons_interpolated_minus_cad_km']:>24,.0f}"
                )
        print("  Figures:")
        for fig in dyn.figures:
            print(f"    {fig}")
        if dyn.tables:
            print("  Tables:")
            for table in dyn.tables:
                print(f"    {table}")
        if dyn.publication_assets:
            print("  Publication assets:")
            for asset in dyn.publication_assets:
                print(f"    {asset}")
        print("  Caveats:")
        for caveat in dyn.caveats:
            wrapped = textwrap.wrap(caveat, width=82)
            print(f"    - {wrapped[0]}")
            for line in wrapped[1:]:
                print(f"      {line}")
    print("=" * 88)


def default_date_max(years: int = 100) -> str:
    return (dt.date.today() + dt.timedelta(days=365 * years)).isoformat()


def run_self_tests() -> None:
    assert classify_neo_group(0.922, 0.746, 1.099) == "ATE"
    gamma, rule = gamma_from_pdf("ATE", 3.34)
    expected = (
        PDF_SURFACE_GRAVITY["mercury"]
        + PDF_SURFACE_GRAVITY["venus"]
        + PDF_SURFACE_GRAVITY["earth"]
        + PDF_SURFACE_GRAVITY["moon"]
    ) / PDF_SURFACE_GRAVITY["sun"]
    assert abs(gamma - expected) < 1e-15, (gamma, expected, rule)
    assert classify_neo_group(1.1, 0.9, 1.3) == "APO"
    assert classify_neo_group(1.1, 1.1, 1.3) == "AMO"
    assert classify_neo_group(0.8, 0.6, 0.9) == "IEO"
    cascade = _oi_cascade(2.0, 3.0, gamma, terms=3)
    assert abs(cascade[0] - 4.0 * (3.0 * 3.0) * (gamma * gamma) * (2.0**3)) < 1e-12
    assert _likelihood_band(0.25) == "Fly-Bys"
    assert classify_neo_group(1.0, 1.017, 1.5) == "APO"
    assert classify_neo_group(1.0, 1.016, 1.5) == "APO"
    assert classify_neo_group(1.1, 1.3, 1.8) == "AMO"
    assert classify_neo_group(0.9, 0.7, 0.983) == "NEO_UNCLASSIFIED_BOUNDARY"
    print("self-tests passed")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch NASA/JPL NEO data and optionally run the dynamics-first NEO hypothesis predictor as a separated experimental layer.",
    )
    parser.add_argument("--target", default="99942", help="Small-body designation/name understood by JPL SBDB, e.g. 99942 or Apophis.")
    parser.add_argument("--date-min", default="now", help="CAD start date: YYYY-MM-DD or 'now'.")
    parser.add_argument("--date-max", default=default_date_max(), help="CAD end date: YYYY-MM-DD.")
    parser.add_argument("--dist-max", default="0.5", help="CAD maximum Earth approach distance in au, or e.g. 10LD.")
    parser.add_argument("--json", dest="json_path", help="Optional path to write full machine-readable report.")
    parser.add_argument("--dynamics", action="store_true", help="Run the numerical cascade-force propagation branch and generate validation plots.")
    parser.add_argument("--horizons-step", default="1d", help="Horizons vector cadence for --dynamics, e.g. 1d, 12h, 6h.")
    parser.add_argument("--refine-step", default="1h", help="Automatic close-minimum refinement cadence for --dynamics, e.g. 1h, 30m, 15m.")
    parser.add_argument("--refine-window-days", type=float, default=5.0, help="Half-width of each automatic refinement window in days.")
    parser.add_argument("--no-refine", action="store_true", help="Disable automatic Horizons refinement around coarse distance minima.")
    parser.add_argument("--uncertainty-samples", type=int, default=768, help="SBDB covariance clone count for CAD-anchor dynamical uncertainty propagation.")
    parser.add_argument("--cascade-vector-weights", default="1,0,1", help="Velocity,radial,normal weights for the cascade acceleration direction.")
    parser.add_argument("--nbody-bodies", default="mercury,venus,earth,moon,mars,jupiter,saturn,uranus,neptune,ceres,pallas,vesta", help="Comma-separated Horizons perturbers for the dynamics branch, or 'none'.")
    parser.add_argument("--dynamics-frame", default="barycentric", choices=["barycentric", "heliocentric"], help="Integration frame for the dynamics branch.")
    parser.add_argument("--integrator-method", default="DOP853", choices=["DOP853", "RK4"], help="Numerical integrator for dynamics propagation.")
    parser.add_argument("--integrator-max-step-days", type=float, default=0.125, help="Maximum integrator step in days for numerical propagation.")
    parser.add_argument("--integrator-rtol", type=float, default=1e-11, help="Relative tolerance for adaptive DOP853 integration.")
    parser.add_argument("--integrator-atol", type=float, default=1e-13, help="Absolute tolerance for adaptive DOP853 integration in AU/AU-day units.")
    parser.add_argument("--state-refresh-days", type=float, default=0.0, help="Maximum days between Horizons osculating-state refreshes; 0 keeps a single-arc predictor.")
    parser.add_argument("--post-encounter-reset-days", type=float, default=0.0, help="Days after each Horizons range minimum to refresh the osculating state; 0 disables encounter resets for predictor mode.")
    parser.add_argument("--validation-start-date", default=None, help="First date scored as forecast validation; earlier samples define forecast lead-in only.")
    parser.add_argument("--forecast-tier", default="auto", choices=["auto", "A", "B", "C"], help="Forecast protocol tier: A=reconstruction, B=pre-cutoff Horizons forecast, C=pre-cutoff astrometry fit forecast.")
    parser.add_argument("--astrometry-csv", type=Path, default=None, help="Tier C CSV with pre-cutoff jd_tdb/date_tdb, ra_deg, dec_deg, and observer XYZ columns in the selected dynamics frame.")
    parser.add_argument("--astrometry-min-observations", type=int, default=6, help="Minimum pre-cutoff angular observations required for Tier C fitting.")
    parser.add_argument("--astrometry-max-fit-observations", type=int, default=0, help="Optional cap on quality-balanced pre-cutoff astrometry rows used by the Tier C OD fit; 0 uses all rows.")
    parser.add_argument("--astrometry-seed-candidates", type=int, default=16, help="Maximum observation-only range-grid seed candidates used for Tier C multistart OD.")
    parser.add_argument("--astrometry-fit-max-nfev", type=int, default=300, help="Maximum function evaluations per Tier C least-squares seed.")
    parser.add_argument("--astrometry-holdout-observations", type=int, default=0, help="Optional fixed count of pre-cutoff astrometry rows held out for Tier C covariance calibration; 0 uses the default cadence-based holdout.")
    parser.add_argument("--astrometry-max-arc-days", type=float, default=0.0, help="Reject Tier C OD when fewer than the minimum rows fall within this many days of the latest pre-cutoff astrometry row; 0 disables the recent-arc guard.")
    parser.add_argument("--astrometry-start-date", default=None, help="Optional earliest astrometry date admitted to the Tier C pre-cutoff fit.")
    parser.add_argument("--radar-csv", type=Path, default=None, help="Optional Tier C+ pre-cutoff range/range-rate CSV; optical-only Tier C remains reported separately.")
    parser.add_argument("--no-solar-relativity", action="store_true", help="Disable solar 1PN relativistic acceleration in the dynamics branch.")
    parser.add_argument("--no-standard-nongrav", action="store_true", help="Disable standard SBDB A1/A2/A3 radial-transverse-normal non-gravitational acceleration.")
    parser.add_argument("--no-dynamics-plots", action="store_true", help="Skip dynamics figure generation for faster OD/benchmark tuning runs while still writing report JSON and CSV tables.")
    parser.add_argument("--phase-warp-gain", type=float, default=1.0, help="Multiplier for Neo/gravity phasing: RK4 applies a bounded position warp; DOP853 applies continuous acceleration modulation.")
    parser.add_argument("--cascade-accel-au-d2", type=float, default=None, help="Optional cascade acceleration magnitude in au/day^2; defaults to SBDB A1/A2/A3 norm.")
    parser.add_argument("--synthetic-od-truth-test", action="store_true", help="Run the deterministic Tier C synthetic OD recovery harness and exit without network calls.")
    parser.add_argument("--synthetic-od-output-dir", type=Path, default=Path("outputs/synthetic_od_truth_test"), help="Output directory for --synthetic-od-truth-test artifacts.")
    parser.add_argument(
        "--plot-dir",
        default="/Users/sebastianp/Asteroid-NEO/outputs",
        help="Directory for numerical dynamics validation plots.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run internal non-network formula/classification checks and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        run_self_tests()
        return 0
    if args.synthetic_od_truth_test:
        summary = run_synthetic_od_recovery_truth_test(args.synthetic_od_output_dir)
        print(
            "synthetic OD recovery "
            f"{'passed' if summary['passed'] else 'failed'}: "
            f"position_error={summary['position_error_km']:.3f} km, "
            f"velocity_error={summary['velocity_error_m_s']:.6f} m/s, "
            f"fit_rms={summary['fit_rms_arcsec']:.6f} arcsec, "
            f"holdout_rms={summary['holdout_rms_arcsec']:.6f} arcsec"
        )
        return 0 if bool(summary["passed"]) else 2

    try:
        report = analyze(args.target, args.date_min, args.date_max, args.dist_max)
        if args.dynamics:
            dynamics = run_dynamical_propagation(
                report.object,
                report.hypothesis,
                args.target,
                args.date_min,
                args.date_max,
                args.horizons_step,
                Path(args.plot_dir).expanduser(),
                refine_step=args.refine_step,
                refine_window_days=args.refine_window_days,
                refine=not args.no_refine,
                uncertainty_samples=args.uncertainty_samples,
                cascade_vector_weights=args.cascade_vector_weights,
                integrator_max_step_days=args.integrator_max_step_days,
                phase_warp_gain=args.phase_warp_gain,
                cascade_accel_au_d2=args.cascade_accel_au_d2,
                nbody_bodies=args.nbody_bodies,
                dynamics_frame=args.dynamics_frame,
                integrator_method=args.integrator_method,
                integrator_rtol=args.integrator_rtol,
                integrator_atol=args.integrator_atol,
                state_refresh_days=args.state_refresh_days,
                post_encounter_reset_days=args.post_encounter_reset_days,
                validation_start_date=args.validation_start_date,
                forecast_tier=args.forecast_tier,
                astrometry_csv=args.astrometry_csv,
                astrometry_min_observations=args.astrometry_min_observations,
                astrometry_max_fit_observations=args.astrometry_max_fit_observations,
                astrometry_seed_candidates=args.astrometry_seed_candidates,
                astrometry_fit_max_nfev=args.astrometry_fit_max_nfev,
                astrometry_holdout_observations=args.astrometry_holdout_observations,
                astrometry_max_arc_days=args.astrometry_max_arc_days,
                astrometry_start_date=args.astrometry_start_date,
                radar_csv=args.radar_csv,
                include_relativity=not args.no_solar_relativity,
                include_standard_nongrav=not args.no_standard_nongrav,
                generate_plots=not args.no_dynamics_plots,
            )
            report = replace(report, dynamics=dynamics)
    except SourceError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: analysis failed: {exc}", file=sys.stderr)
        return 1

    json_path: Path | None = None
    if args.json_path:
        json_path = Path(args.json_path).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            write_json_artifact(json_path, report)
        except SchemaValidationError as exc:
            print(f"ERROR: output schema validation failed: {exc}", file=sys.stderr)
            return 3

    try:
        validate_output_artifacts(report, json_path)
    except SchemaValidationError as exc:
        print(f"ERROR: output schema validation failed: {exc}", file=sys.stderr)
        return 3
    print_report(report)
    if json_path is not None:
        print(f"\nWrote JSON report: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
