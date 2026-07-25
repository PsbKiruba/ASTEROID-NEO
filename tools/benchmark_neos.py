#!/usr/bin/env python3
"""Plan, run, and gate the Apophis prediction benchmark."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier_c_trust import TierCTrustThresholds, evaluate_tier_c_trust  # noqa: E402
import asteroid_neo as neo  # noqa: E402


@dataclass(frozen=True)
class BenchmarkTarget:
    label: str
    target: str
    date_min: str
    date_max: str
    dist_max: str = "0.5"
    require_cad_anchor: bool = False


@dataclass(frozen=True)
class BenchmarkProfile:
    label: str
    horizons_step: str
    refine_step: str
    refine_window_days: float
    integrator_max_step_days: float
    integrator_rtol: float
    integrator_atol: float
    uncertainty_samples: int
    state_refresh_days: float = 0.0
    validation_holdout_days: float = 0.0
    prediction_mode: str = "single_arc_predictor"
    forecast_tier: str = "auto"
    astrometry_required: bool = False
    astrometry_min_observations: int = 30
    astrometry_max_fit_observations: int = 0
    astrometry_seed_candidates: int = 16
    astrometry_fit_max_nfev: int = 300
    astrometry_holdout_observations: int = 2
    astrometry_max_arc_days: float = 0.0
    radar_required: bool = False
    runtime_timeout_seconds: int = 900
    cascade_vector_weights: str = "1,0,1"
    phase_warp_gain: float = 1.0
    force_model_role: str = "hypothesis_diagnostic"


@dataclass(frozen=True)
class BenchmarkThresholds:
    min_completed_targets: int = 1
    single_arc_validation_rmse_km_max: float = 500_000.0
    single_arc_nearest_cad_error_km_max: float = 5_000.0
    single_arc_cad_anchor_rmse_km_max: float = 25_000.0
    reconstruction_validation_rmse_km_max: float = 100.0
    reconstruction_nearest_cad_error_km_max: float = 5_000.0
    reconstruction_cad_anchor_rmse_km_max: float = 2_000.0
    independent_holdout_validation_rmse_km_max: float = 500_000.0
    independent_holdout_nearest_cad_error_km_max: float = 5_000.0
    independent_holdout_cad_anchor_rmse_km_max: float = 25_000.0
    independent_holdout_min_validation_samples: int = 365
    independent_holdout_min_lead_days: float = 365.0
    independent_holdout_max_state_refresh_count: float = 0.0
    tier_c_min_astrometry_observations: int = 30
    tier_c_min_astrometry_arc_days: float = 7.0
    tier_c_min_astrometry_stations: int = 2
    tier_c_astrometry_fit_rms_arcsec_max: float = 2.0
    tier_c_min_holdout_observations: int = 2
    tier_c_required_seed_source: str = "observation_only_range_grid_multistart"
    tier_c_required_covariance_calibration_status: str = "heldout_residual_inflated"
    tier_c_required_observer_geometry_model: str = "spice_itrf93_to_j2000_ecliptic"
    tier_c_required_preforecast_gate_status: str = "accepted"
    tier_c_required_trust_status: str = "accepted"
    tier_c_od_covariance_width90_km_max: float = 1.0e9
    tier_c_clone_bplane_width90_km_max: float = 250_000.0
    tier_c_plus_radar_normalized_rms_max: float = 3.0
    tier_c_min_astrometry_apparitions: int = 3
    tier_c_min_astrometry_apparition_coverage: float = 0.80
    tier_c_required_branch_ambiguity_status: str = "accepted"
    tier_c_branch_position_spread_km_max: float = 250_000.0
    tier_c_branch_velocity_spread_m_s_max: float = 2.0
    tier_c_require_cad_anchor: bool = True
    tier_c_require_sensitivity_drift: bool = True
    sensitivity_rmse_relative_drift_max: float = 0.15
    sensitivity_cad_anchor_rmse_relative_drift_max: float = 0.10


DEFAULT_TARGETS = [
    BenchmarkTarget("apophis", "99942", "2026-04-27", "2030-12-31", require_cad_anchor=True),
]

CAD_ANCHOR_REQUIRED_TARGETS = {target.target for target in DEFAULT_TARGETS if target.require_cad_anchor}
MISSING_SENSITIVITY_DRIFT = 1.0e99


DEFAULT_PROFILES = [
    BenchmarkProfile(
        label="tier_a_reconstruct_30d",
        horizons_step="1d",
        refine_step="1h",
        refine_window_days=5.0,
        integrator_max_step_days=0.125,
        integrator_rtol=1e-11,
        integrator_atol=1e-13,
        uncertainty_samples=128,
        state_refresh_days=30.0,
        prediction_mode="tier_a_reconstruction",
        forecast_tier="A",
    ),
    BenchmarkProfile(
        label="tier_b_horizons_holdout_730d",
        horizons_step="1d",
        refine_step="1h",
        refine_window_days=5.0,
        integrator_max_step_days=0.125,
        integrator_rtol=1e-11,
        integrator_atol=1e-13,
        uncertainty_samples=128,
        validation_holdout_days=730.0,
        prediction_mode="tier_b_horizons_pre_cutoff_forecast",
        forecast_tier="B",
        cascade_vector_weights="0,0,0",
        phase_warp_gain=0.0,
        force_model_role="standard_nbody_baseline_no_hypothesis_cascade",
    ),
]


TIER_C_PROFILE = BenchmarkProfile(
    label="tier_c_astrometry_holdout_730d",
    horizons_step="1d",
    refine_step="1h",
    refine_window_days=5.0,
    integrator_max_step_days=0.125,
    integrator_rtol=1e-11,
    integrator_atol=1e-13,
    uncertainty_samples=128,
    validation_holdout_days=730.0,
    prediction_mode="tier_c_astrometry_pre_cutoff_forecast",
    forecast_tier="C",
    astrometry_required=True,
    astrometry_max_fit_observations=192,
    astrometry_seed_candidates=8,
    astrometry_fit_max_nfev=180,
    astrometry_holdout_observations=6,
    astrometry_max_arc_days=0.0,
    runtime_timeout_seconds=2400,
    cascade_vector_weights="0,0,0",
    phase_warp_gain=0.0,
    force_model_role="standard_nbody_baseline_no_hypothesis_cascade",
)

TIER_C_SENSITIVITY_PROFILES = [
    BenchmarkProfile(
        label="tier_c_astrometry_dense_cadence_730d",
        horizons_step="12h",
        refine_step="30m",
        refine_window_days=7.0,
        integrator_max_step_days=0.0625,
        integrator_rtol=5e-12,
        integrator_atol=5e-14,
        uncertainty_samples=192,
        validation_holdout_days=730.0,
        prediction_mode="tier_c_astrometry_pre_cutoff_forecast",
        forecast_tier="C",
        astrometry_required=True,
        astrometry_max_fit_observations=160,
        astrometry_seed_candidates=6,
        astrometry_fit_max_nfev=140,
        astrometry_holdout_observations=6,
        astrometry_max_arc_days=0.0,
        runtime_timeout_seconds=2400,
        cascade_vector_weights="0,0,0",
        phase_warp_gain=0.0,
        force_model_role="standard_nbody_baseline_no_hypothesis_cascade",
    ),
    BenchmarkProfile(
        label="tier_c_astrometry_tight_tolerance_730d",
        horizons_step="1d",
        refine_step="30m",
        refine_window_days=5.0,
        integrator_max_step_days=0.0625,
        integrator_rtol=2e-12,
        integrator_atol=2e-14,
        uncertainty_samples=192,
        validation_holdout_days=730.0,
        prediction_mode="tier_c_astrometry_pre_cutoff_forecast",
        forecast_tier="C",
        astrometry_required=True,
        astrometry_max_fit_observations=192,
        astrometry_seed_candidates=6,
        astrometry_fit_max_nfev=140,
        astrometry_holdout_observations=6,
        astrometry_max_arc_days=0.0,
        runtime_timeout_seconds=2400,
        cascade_vector_weights="0,0,0",
        phase_warp_gain=0.0,
        force_model_role="standard_nbody_baseline_no_hypothesis_cascade",
    ),
]

TIER_C_PLUS_RADAR_PROFILE = BenchmarkProfile(
    label="tier_c_plus_radar_holdout_730d",
    horizons_step="1d",
    refine_step="1h",
    refine_window_days=7.0,
    integrator_max_step_days=0.0625,
    integrator_rtol=5e-12,
    integrator_atol=5e-14,
    uncertainty_samples=192,
    validation_holdout_days=730.0,
    prediction_mode="tier_c_plus_radar_pre_cutoff_forecast",
    forecast_tier="C",
    astrometry_required=True,
    astrometry_max_fit_observations=192,
    astrometry_seed_candidates=8,
    astrometry_fit_max_nfev=220,
    astrometry_holdout_observations=6,
    astrometry_max_arc_days=0.0,
    radar_required=True,
    runtime_timeout_seconds=3000,
    cascade_vector_weights="0,0,0",
    phase_warp_gain=0.0,
    force_model_role="standard_nbody_radar_assisted_tier_c_plus",
)

TIER_C_PLUS_RADAR_SENSITIVITY_PROFILE = BenchmarkProfile(
    label="tier_c_plus_radar_dense_cadence_730d",
    horizons_step="12h",
    refine_step="30m",
    refine_window_days=7.0,
    integrator_max_step_days=0.0625,
    integrator_rtol=2e-12,
    integrator_atol=2e-14,
    uncertainty_samples=192,
    validation_holdout_days=730.0,
    prediction_mode="tier_c_plus_radar_pre_cutoff_forecast",
    forecast_tier="C",
    astrometry_required=True,
    astrometry_max_fit_observations=160,
    astrometry_seed_candidates=6,
    astrometry_fit_max_nfev=180,
    astrometry_holdout_observations=6,
    astrometry_max_arc_days=0.0,
    radar_required=True,
    runtime_timeout_seconds=3000,
    cascade_vector_weights="0,0,0",
    phase_warp_gain=0.0,
    force_model_role="standard_nbody_radar_assisted_tier_c_plus_sensitivity",
)


def _slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _int_or_zero(value: Any) -> int:
    try:
        if value is None or not math.isfinite(float(value)):
            return 0
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def _date_plus_days(date_text: str, days: float) -> str:
    value = str(date_text).strip()
    if value.lower() in {"now", "today"}:
        base = dt.datetime.now(dt.timezone.utc).date()
    else:
        base = dt.date.fromisoformat(value[:10])
    return (base + dt.timedelta(days=float(days))).isoformat()


def _jd_to_date(jd_value: float) -> str:
    jd = float(jd_value) + 0.5
    z = int(jd)
    f = jd - z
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
    return dt.date(int(year), int(month), int(day)).isoformat()


def _astrometry_start_date(path: Path) -> str | None:
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            dates: list[str] = []
            for row in reader:
                if row.get("date_tdb"):
                    dates.append(str(row["date_tdb"])[:10])
                elif row.get("jd_tdb"):
                    dates.append(_jd_to_date(float(row["jd_tdb"])))
            return min(dates) if dates else None
    except (OSError, ValueError):
        return None


def _astrometry_window_start_date(
    path: Path,
    requested_start: str,
    cutoff_date: str | None,
    min_observations: int,
    max_fit_observations: int,
    max_arc_days: float = 0.0,
) -> str:
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            dates: list[str] = []
            for row in reader:
                if row.get("date_tdb"):
                    date_text = str(row["date_tdb"])[:10]
                elif row.get("jd_tdb"):
                    date_text = _jd_to_date(float(row["jd_tdb"]))
                else:
                    continue
                if cutoff_date and date_text > cutoff_date:
                    continue
                dates.append(date_text)
    except (OSError, ValueError):
        return requested_start
    dates = sorted(dates)
    if not dates:
        return requested_start
    if int(max_fit_observations) <= 0 and float(max_arc_days or 0.0) <= 0.0:
        return dates[0]
    if float(max_arc_days or 0.0) > 0.0:
        latest = dt.date.fromisoformat(dates[-1])
        window_start = latest - dt.timedelta(days=float(max_arc_days))
        recent_count = sum(1 for date_text in dates if dt.date.fromisoformat(date_text) >= window_start)
        if recent_count >= int(min_observations):
            requested_date = dt.date.fromisoformat(str(requested_start)[:10])
            if requested_date <= latest:
                return max(requested_start, window_start.isoformat())
            return window_start.isoformat()
        return window_start.isoformat()
    requested_count = sum(1 for date_text in dates if date_text >= requested_start)
    if requested_count >= int(min_observations):
        return requested_start
    if float(max_arc_days or 0.0) <= 0.0 and int(max_fit_observations) >= int(min_observations):
        return dates[0]
    target_count = int(max_fit_observations) if int(max_fit_observations) > 0 else int(min_observations)
    target_count = max(int(min_observations), target_count)
    return dates[max(0, len(dates) - target_count)]


def _find_astrometry_csv(astrometry_root: Path | None, target: BenchmarkTarget) -> Path | None:
    if astrometry_root is None:
        return None
    root = astrometry_root.expanduser()
    candidates = [
        root / f"{target.label}.csv",
        root / f"{target.target}.csv",
        root / target.label / "astrometry.csv",
        root / target.target / "astrometry.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _find_radar_csv(radar_root: Path | None, target: BenchmarkTarget) -> Path | None:
    if radar_root is None:
        return None
    root = radar_root.expanduser()
    for candidate in (
        root / f"{target.label}.csv",
        root / f"{target.target}.csv",
        root / target.label / "radar.csv",
        root / target.target / "radar.csv",
    ):
        if candidate.exists():
            return candidate
    return None


def _pass_metric(value: float, limit: float) -> bool | str:
    if not _finite(value):
        return "n/a"
    return bool(value <= limit)


def _profile_command(
    target: BenchmarkTarget,
    profile: BenchmarkProfile,
    output_root: Path,
    astrometry_csv: Path | None = None,
    radar_csv: Path | None = None,
) -> tuple[Path, list[str]]:
    output_dir = output_root / _slug(target.label) / profile.label
    validation_start_date = (
        _date_plus_days(target.date_min, profile.validation_holdout_days)
        if profile.validation_holdout_days > 0.0
        else None
    )
    command_date_min = target.date_min
    astrometry_start_date = command_date_min
    if astrometry_csv is not None and profile.forecast_tier == "C":
        astrometry_start_date = _astrometry_window_start_date(
            astrometry_csv,
            target.date_min,
            validation_start_date,
            profile.astrometry_min_observations,
            profile.astrometry_max_fit_observations,
            profile.astrometry_max_arc_days,
        )
        command_date_min = min(target.date_min, _date_plus_days(astrometry_start_date, -3.0))
    command = [
        sys.executable,
        str(ROOT / "astro.py"),
        "--target",
        target.target,
        "--date-min",
        command_date_min,
        "--date-max",
        target.date_max,
        "--dist-max",
        target.dist_max,
        "--dynamics",
        "--horizons-step",
        profile.horizons_step,
        "--refine-step",
        profile.refine_step,
        "--refine-window-days",
        f"{profile.refine_window_days:g}",
        "--uncertainty-samples",
        str(profile.uncertainty_samples),
        "--cascade-vector-weights",
        profile.cascade_vector_weights,
        "--dynamics-frame",
        "barycentric",
        "--integrator-method",
        "DOP853",
        "--integrator-max-step-days",
        f"{profile.integrator_max_step_days:g}",
        "--integrator-rtol",
        f"{profile.integrator_rtol:.3g}",
        "--integrator-atol",
        f"{profile.integrator_atol:.3g}",
        "--phase-warp-gain",
        f"{profile.phase_warp_gain:g}",
        "--forecast-tier",
        profile.forecast_tier,
        "--plot-dir",
        str(output_dir),
        "--json",
        str(output_dir / "report.json"),
    ]
    if profile.state_refresh_days > 0.0:
        command.extend(["--state-refresh-days", f"{profile.state_refresh_days:g}"])
    if validation_start_date:
        command.extend(["--validation-start-date", validation_start_date])
    if astrometry_csv is not None:
        command.extend(
            [
                "--astrometry-csv",
                str(astrometry_csv),
                "--astrometry-min-observations",
                str(profile.astrometry_min_observations),
                "--astrometry-max-fit-observations",
                str(profile.astrometry_max_fit_observations),
                "--astrometry-seed-candidates",
                str(profile.astrometry_seed_candidates),
                "--astrometry-fit-max-nfev",
                str(profile.astrometry_fit_max_nfev),
                "--astrometry-holdout-observations",
                str(profile.astrometry_holdout_observations),
                "--astrometry-max-arc-days",
                f"{profile.astrometry_max_arc_days:g}",
                "--astrometry-start-date",
                astrometry_start_date,
            ]
        )
    if radar_csv is not None:
        command.extend(["--radar-csv", str(radar_csv)])
    return output_dir, command


def build_manifest(
    output_root: Path,
    astrometry_root: Path | None = None,
    include_tier_c: bool = False,
    radar_root: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    profiles = list(DEFAULT_PROFILES)
    if include_tier_c or astrometry_root is not None:
        profiles.append(TIER_C_PROFILE)
        profiles.extend(TIER_C_SENSITIVITY_PROFILES)
    if radar_root is not None:
        profiles.extend(
            [
                TIER_C_PLUS_RADAR_PROFILE,
                TIER_C_PLUS_RADAR_SENSITIVITY_PROFILE,
            ]
        )
    for target in DEFAULT_TARGETS:
        for profile in profiles:
            astrometry_csv = _find_astrometry_csv(astrometry_root, target) if profile.astrometry_required else None
            radar_csv = _find_radar_csv(radar_root, target) if profile.radar_required else None
            if profile.astrometry_required and astrometry_csv is None:
                continue
            if profile.radar_required and radar_csv is None:
                continue
            output_dir, command = _profile_command(
                target,
                profile,
                output_root,
                astrometry_csv,
                radar_csv,
            )
            validation_start_date = (
                _date_plus_days(target.date_min, profile.validation_holdout_days)
                if profile.validation_holdout_days > 0.0
                else ""
            )
            rows.append(
                {
                    "target_label": target.label,
                    "target": target.target,
                    "cad_anchor_required": bool(target.require_cad_anchor),
                    "date_min": command[command.index("--date-min") + 1],
                    "date_max": target.date_max,
                    "dist_max": target.dist_max,
                    "profile": profile.label,
                    "prediction_mode": profile.prediction_mode,
                    "forecast_tier": profile.forecast_tier,
                    "state_refresh_days": profile.state_refresh_days,
                    "validation_holdout_days": profile.validation_holdout_days,
                    "validation_start_date": validation_start_date,
                    "astrometry_csv": str(astrometry_csv or ""),
                    "radar_csv": str(radar_csv or ""),
                    "astrometry_max_arc_days": float(profile.astrometry_max_arc_days),
                    "runtime_timeout_seconds": int(profile.runtime_timeout_seconds),
                    "cascade_vector_weights": profile.cascade_vector_weights,
                    "phase_warp_gain": float(profile.phase_warp_gain),
                    "force_model_role": profile.force_model_role,
                    "output_dir": str(output_dir),
                    "command": command,
                }
            )
    return rows


def write_manifest(output_root: Path, rows: list[dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    neo.write_json_artifact(output_root / "benchmark_manifest.json", rows)
    with (output_root / "benchmark_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "target_label",
            "target",
            "cad_anchor_required",
            "date_min",
            "date_max",
            "dist_max",
            "profile",
            "prediction_mode",
            "forecast_tier",
            "state_refresh_days",
            "validation_holdout_days",
            "validation_start_date",
            "astrometry_csv",
            "radar_csv",
            "astrometry_max_arc_days",
            "runtime_timeout_seconds",
            "cascade_vector_weights",
            "phase_warp_gain",
            "force_model_role",
            "output_dir",
            "command",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_runtime_failure_report(
    row: dict[str, Any],
    *,
    failure_kind: str,
    message: str,
    returncode: int | None,
    elapsed_seconds: float,
    timeout_seconds: int,
) -> Path:
    output_dir = Path(str(row["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    forecast_tier = str(row.get("forecast_tier", ""))
    prediction_mode = str(row.get("prediction_mode", "benchmark_runtime_failure"))
    diagnostics = {
        "prediction_mode": prediction_mode,
        "forecast_tier": forecast_tier,
        "forecast_protocol": str(row.get("prediction_mode", "")),
        "trust_claim": "not forecast evidence; benchmark job failed before producing a scientific report",
        "benchmark_runtime_status": "failed",
        "benchmark_failure_kind": failure_kind,
        "benchmark_failure_message": message,
        "benchmark_returncode": returncode,
        "benchmark_elapsed_seconds": float(elapsed_seconds),
        "benchmark_timeout_seconds": int(timeout_seconds),
        "state_refresh_count": float(row.get("state_refresh_days", 0.0) or 0.0),
        "future_object_state_use": "unknown",
        "object_state_reference_rows_available_to_integrator": 0,
        "forecast_origin_leq_cutoff": False,
        "validation_sample_count": 0,
        "forecast_lead_time_days": float(row.get("validation_holdout_days", 0.0) or 0.0),
        "pre_cutoff_arc_days": float(row.get("validation_holdout_days", 0.0) or 0.0),
    }
    if forecast_tier == "C":
        diagnostics.update(
            {
                "initial_state_source": "failed_before_initial_state",
                "astrometry_preforecast_gate_status": "rejected",
                "tier_c_forecast_trust_status": "rejected-before-forecast-trust",
                "astrometry_covariance_calibration_status": "failed-before-covariance-calibration",
                "od_covariance_forecast_status": "failed-before-covariance-forecast",
                "astrometry_uses_horizons_seed": False,
            }
        )
    report = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "target": str(row.get("target", "")),
        "standard": {"source": "benchmark runtime guard"},
        "hypothesis": {},
        "object": {"fullname": str(row.get("target_label", ""))},
        "dynamics": {
            "enabled": True,
            "method": "Benchmark runtime guard failure report",
            "n_samples": 0,
            "horizons_step": "",
            "integrator": "",
            "validation_mae_km": None,
            "validation_rmse_km": None,
            "cad_validation_error_km": None,
            "numerical_diagnostics": diagnostics,
            "anchor_validation": [],
            "figures": [],
            "tables": [],
            "publication_assets": [],
            "caveats": ["This is a benchmark failure sentinel, not a scientific propagation result."],
        },
    }
    neo.write_json_artifact(report_path, report)
    return report_path


def load_thresholds(path: Path | None) -> BenchmarkThresholds:
    if path is None:
        return BenchmarkThresholds()
    data = json.loads(path.expanduser().read_text(encoding="utf-8"))
    valid = {field.name for field in BenchmarkThresholds.__dataclass_fields__.values()}
    unknown = sorted(set(data).difference(valid))
    if unknown:
        raise ValueError(f"unknown threshold key(s): {', '.join(unknown)}")
    return BenchmarkThresholds(**data)


def _report_row(bundle: Path) -> dict[str, Any]:
    report_path = bundle / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    dynamics = report.get("dynamics", {})
    diagnostics = dynamics.get("numerical_diagnostics", {})
    geometry_models = diagnostics.get("astrometry_observer_geometry_models", "")
    if isinstance(geometry_models, list):
        geometry_models_text = ",".join(str(value) for value in geometry_models)
    else:
        geometry_models_text = str(geometry_models)
    state_refresh_count = _float_or_nan(diagnostics.get("state_refresh_count", 0.0))
    mode = str(diagnostics.get("prediction_mode") or "")
    if not mode:
        mode = "osculating_reconstruction" if state_refresh_count > 0.0 else "single_arc_predictor"
    radar_status = str(diagnostics.get("tier_c_plus_radar_status", ""))
    if radar_status and radar_status != "not_configured_no_radar_range_doppler_input":
        mode = "tier_c_plus_radar_pre_cutoff_forecast"
    target = str(report.get("target", ""))
    cad_anchor_required = bool(target in CAD_ANCHOR_REQUIRED_TARGETS)
    return {
        "bundle": str(bundle),
        "target": target,
        "object": str(report.get("object", {}).get("fullname", "")),
        "prediction_mode": mode,
        "n_samples": int(dynamics.get("n_samples", 0) or 0),
        "horizons_step": dynamics.get("horizons_step", ""),
        "state_refresh_count": state_refresh_count,
        "state_refresh_segment_days": _float_or_nan(diagnostics.get("state_refresh_segment_days")),
        "forecast_tier": str(diagnostics.get("forecast_tier", "")),
        "forecast_tier_label": str(diagnostics.get("forecast_tier_label", "")),
        "initial_state_source": str(diagnostics.get("initial_state_source", "")),
        "state_estimation_method": str(diagnostics.get("state_estimation_method", "")),
        "forecast_protocol": str(diagnostics.get("forecast_protocol", "")),
        "validation_sample_count": _int_or_zero(diagnostics.get("validation_sample_count", dynamics.get("n_samples", 0))),
        "validation_start_jd_tdb": _float_or_nan(diagnostics.get("validation_start_jd_tdb")),
        "forecast_cutoff_jd_tdb": _float_or_nan(diagnostics.get("forecast_cutoff_jd_tdb")),
        "initial_state_epoch_jd_tdb": _float_or_nan(diagnostics.get("initial_state_epoch_jd_tdb")),
        "forecast_origin_leq_cutoff": str(diagnostics.get("forecast_origin_leq_cutoff", "")),
        "forecast_origin_to_cutoff_days": _float_or_nan(diagnostics.get("forecast_origin_to_cutoff_days")),
        "forecast_lead_time_days": _float_or_nan(diagnostics.get("forecast_lead_time_days")),
        "pre_cutoff_arc_days": _float_or_nan(diagnostics.get("pre_cutoff_arc_days")),
        "forecast_span_days": _float_or_nan(diagnostics.get("forecast_span_days")),
        "future_object_state_use": str(diagnostics.get("future_object_state_use", "")),
        "object_state_reference_rows_available_to_integrator": _int_or_zero(diagnostics.get("object_state_reference_rows_available_to_integrator", 0)),
        "trust_claim": str(diagnostics.get("trust_claim", "")),
        "astrometry_observation_count": _int_or_zero(diagnostics.get("astrometry_observation_count", 0)),
        "astrometry_fit_retained_count": _int_or_zero(diagnostics.get("astrometry_fit_retained_count", 0)),
        "astrometry_fit_holdout_count": _int_or_zero(diagnostics.get("astrometry_fit_holdout_count", 0)),
        "astrometry_station_count": _int_or_zero(diagnostics.get("astrometry_station_count", 0)),
        "astrometry_fit_initial_guess_source": str(diagnostics.get("astrometry_fit_initial_guess_source", "")),
        "astrometry_fit_force_model": str(diagnostics.get("astrometry_fit_force_model", "")),
        "astrometry_fit_success": diagnostics.get("astrometry_fit_success") is True,
        "astrometry_fit_exact_polish_status": str(diagnostics.get("astrometry_fit_exact_polish_status", "")),
        "astrometry_fit_variational_equations_status": str(diagnostics.get("astrometry_fit_variational_equations_status", "")),
        "astrometry_fit_integrator_consistency_status": str(diagnostics.get("astrometry_fit_integrator_consistency_status", "")),
        "astrometry_uses_horizons_seed": str(diagnostics.get("astrometry_uses_horizons_seed", "")),
        "astrometry_observer_geometry_models": geometry_models_text,
        "astrometry_observer_kernel_provenance_status": str(diagnostics.get("astrometry_observer_kernel_provenance_status", "")),
        "astrometry_geometry_validation_status": str(diagnostics.get("astrometry_geometry_validation_status", "")),
        "astrometry_holdout_strategy": str(diagnostics.get("astrometry_holdout_strategy", "")),
        "astrometry_covariance_calibration_status": str(diagnostics.get("astrometry_covariance_calibration_status", "")),
        "astrometry_covariance_inflation_factor": _float_or_nan(diagnostics.get("astrometry_covariance_inflation_factor")),
        "astrometry_arc_days": _float_or_nan(diagnostics.get("astrometry_arc_days")),
        "astrometry_fit_rms_arcsec": _float_or_nan(diagnostics.get("astrometry_fit_rms_arcsec")),
        "astrometry_fit_holdout_rms_arcsec": _float_or_nan(diagnostics.get("astrometry_fit_holdout_rms_arcsec")),
        "astrometry_fit_raw_rms_arcsec": _float_or_nan(diagnostics.get("astrometry_fit_raw_rms_arcsec")),
        "astrometry_fit_raw_holdout_rms_arcsec": _float_or_nan(diagnostics.get("astrometry_fit_raw_holdout_rms_arcsec")),
        "astrometry_fit_debiased_rms_arcsec": _float_or_nan(diagnostics.get("astrometry_fit_debiased_rms_arcsec")),
        "astrometry_fit_debiased_holdout_rms_arcsec": _float_or_nan(diagnostics.get("astrometry_fit_debiased_holdout_rms_arcsec")),
        "astrometry_debias_status": str(diagnostics.get("astrometry_debias_status", "")),
        "astrometry_debias_parameter_count": _int_or_zero(diagnostics.get("astrometry_debias_parameter_count", 0)),
        "astrometry_debias_max_abs_arcsec": _float_or_nan(diagnostics.get("astrometry_debias_max_abs_arcsec")),
        "astrometry_force_parameter_fit_status": str(diagnostics.get("astrometry_force_parameter_fit_status", "")),
        "astrometry_force_parameter_gate_status": str(diagnostics.get("astrometry_force_parameter_gate_status", "")),
        "astrometry_force_parameters_applied_to_forecast": str(diagnostics.get("astrometry_force_parameters_applied_to_forecast", "")),
        "tier_c_plus_radar_status": radar_status,
        "astrometry_state_covariance_transition_status": str(diagnostics.get("astrometry_state_covariance_transition_status", "")),
        "astrometry_ephemeris_consistency_status": str(diagnostics.get("astrometry_ephemeris_consistency_status", "")),
        "astrometry_selection_gate_status": str(diagnostics.get("astrometry_selection_gate_status", "")),
        "astrometry_selection_selected_station_count": _int_or_zero(diagnostics.get("astrometry_selection_selected_station_count", 0)),
        "astrometry_selection_selected_catalog_count": _int_or_zero(diagnostics.get("astrometry_selection_selected_catalog_count", 0)),
        "astrometry_selection_source_apparition_count": _int_or_zero(diagnostics.get("astrometry_selection_source_apparition_count", 0)),
        "astrometry_selection_selected_apparition_count": _int_or_zero(diagnostics.get("astrometry_selection_selected_apparition_count", 0)),
        "astrometry_selection_apparition_coverage_fraction": _float_or_nan(diagnostics.get("astrometry_selection_apparition_coverage_fraction")),
        "astrometry_state_convention_status": str(diagnostics.get("astrometry_state_convention_status", "")),
        "astrometry_state_convention_metadata_status": str(diagnostics.get("astrometry_state_convention_metadata_status", "")),
        "state_convention_status": str(diagnostics.get("state_convention_status", "")),
        "astrometry_square_root_information_status": str(diagnostics.get("astrometry_square_root_information_status", "")),
        "astrometry_square_root_information_rank": _int_or_zero(diagnostics.get("astrometry_square_root_information_rank", 0)),
        "astrometry_preforecast_gate_status": str(diagnostics.get("astrometry_preforecast_gate_status", "")),
        "astrometry_branch_ambiguity_status": str(diagnostics.get("astrometry_branch_ambiguity_status", "")),
        "astrometry_branch_accepted_count": _int_or_zero(diagnostics.get("astrometry_branch_accepted_count", 0)),
        "astrometry_branch_cutoff_position_spread_km": _float_or_nan(diagnostics.get("astrometry_branch_cutoff_position_spread_km")),
        "astrometry_branch_cutoff_velocity_spread_m_s": _float_or_nan(diagnostics.get("astrometry_branch_cutoff_velocity_spread_m_s")),
        "tier_c_forecast_trust_status": str(diagnostics.get("tier_c_forecast_trust_status", "")),
        "tier_c_forecast_rmse_gate_status": str(diagnostics.get("tier_c_forecast_rmse_gate_status", "")),
        "tier_c_cad_anchor_gate_status": str(diagnostics.get("tier_c_cad_anchor_gate_status", "")),
        "tier_c_nearest_cad_gate_status": str(diagnostics.get("tier_c_nearest_cad_gate_status", "")),
        "tier_c_sensitivity_rmse_gate_status": str(diagnostics.get("tier_c_sensitivity_rmse_gate_status", "")),
        "tier_c_sensitivity_cad_anchor_gate_status": str(diagnostics.get("tier_c_sensitivity_cad_anchor_gate_status", "")),
        "tier_c_branch_ambiguity_gate_status": str(diagnostics.get("tier_c_branch_ambiguity_gate_status", "")),
        "tier_c_forecast_gate_failures": ", ".join(diagnostics.get("tier_c_forecast_gate_failures", []))
        if isinstance(diagnostics.get("tier_c_forecast_gate_failures"), list)
        else str(diagnostics.get("tier_c_forecast_gate_failures", "")),
        "od_covariance_forecast_status": str(diagnostics.get("od_covariance_forecast_status", "")),
        "od_covariance_width90_km_median_validation": _float_or_nan(diagnostics.get("od_covariance_width90_km_median_validation")),
        "tier_c_state_substitution_status": str(diagnostics.get("tier_c_state_substitution_status", "")),
        "tier_c_state_substitution_horizons_seed_position_error_km": _float_or_nan(diagnostics.get("tier_c_state_substitution_horizons_seed_position_error_km")),
        "tier_c_clone_bplane_status": str(diagnostics.get("tier_c_clone_bplane_status", "")),
        "tier_c_clone_bplane_count": _int_or_zero(diagnostics.get("tier_c_clone_bplane_count", 0)),
        "tier_c_clone_bplane_xi_width90_km": _float_or_nan(diagnostics.get("tier_c_clone_bplane_xi_width90_km")),
        "tier_c_clone_bplane_zeta_width90_km": _float_or_nan(diagnostics.get("tier_c_clone_bplane_zeta_width90_km")),
        "tier_c_encounter_validation_status": str(diagnostics.get("tier_c_encounter_validation_status", "")),
        "tier_c_plus_radar_observation_count": _int_or_zero(diagnostics.get("tier_c_plus_radar_observation_count", 0)),
        "tier_c_plus_radar_normalized_rms": _float_or_nan(diagnostics.get("tier_c_plus_radar_normalized_rms")),
        "cad_anchor_required": cad_anchor_required,
        "cad_anchor_count": _int_or_zero(diagnostics.get("cad_anchor_count", len(dynamics.get("anchor_validation", []) or []))),
        "cad_anchor_scored_count": _int_or_zero(diagnostics.get("cad_anchor_scored_count", 0)),
        "cad_anchor_gate_applicability": str(diagnostics.get("cad_anchor_gate_applicability", "")),
        "sensitivity_sweep_count": _int_or_zero(diagnostics.get("sensitivity_sweep_count", 0)),
        "sensitivity_rmse_drift_status": str(diagnostics.get("sensitivity_rmse_drift_status", "")),
        "sensitivity_cad_anchor_drift_status": str(diagnostics.get("sensitivity_cad_anchor_drift_status", "")),
        "sensitivity_rmse_relative_drift": _float_or_nan(diagnostics.get("sensitivity_rmse_relative_drift")),
        "sensitivity_cad_anchor_rmse_relative_drift": _float_or_nan(diagnostics.get("sensitivity_cad_anchor_rmse_relative_drift")),
        "benchmark_runtime_status": str(diagnostics.get("benchmark_runtime_status", "completed")),
        "benchmark_failure_kind": str(diagnostics.get("benchmark_failure_kind", "")),
        "validation_mae_km": _float_or_nan(dynamics.get("validation_mae_km")),
        "validation_rmse_km": _float_or_nan(dynamics.get("validation_rmse_km")),
        "nearest_cad_error_km": _float_or_nan(dynamics.get("cad_validation_error_km")),
        "cad_anchor_rmse_km": _float_or_nan(diagnostics.get("cad_anchor_integrated_rmse_km")),
    }


def collect_report_rows(output_root: Path, bundles: list[Path]) -> list[dict[str, Any]]:
    seen: set[Path] = set()
    paths: list[Path] = []
    for report_path in sorted(output_root.expanduser().glob("**/report.json")):
        bundle = report_path.parent.resolve()
        if bundle not in seen:
            seen.add(bundle)
            paths.append(bundle)
    for bundle in bundles:
        resolved = bundle.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)
    return [_report_row(path) for path in paths if (path / "report.json").exists()]


def _check(scope: str, target: str, mode: str, name: str, value: Any, limit: Any, passed: bool | str) -> dict[str, Any]:
    return {
        "scope": scope,
        "target": target,
        "mode": mode,
        "check": name,
        "value": value,
        "limit": limit,
        "passed": passed,
    }


def _pass_minimum(value: float, limit: float) -> bool | str:
    if not _finite(value):
        return "n/a"
    return bool(value >= limit)


def _row_thresholds(row: dict[str, Any], thresholds: BenchmarkThresholds) -> list[dict[str, Any]]:
    mode = str(row["prediction_mode"])
    tier = str(row.get("forecast_tier", ""))
    scope = str(row["bundle"])
    target = str(row["target"])
    checks = [
        _check(
            scope,
            target,
            mode,
            "benchmark_runtime_status",
            row.get("benchmark_runtime_status", ""),
            "completed",
            bool(row.get("benchmark_runtime_status", "") == "completed"),
        )
    ]
    if tier in {"B", "C"} or mode == "independent_holdout_forecast":
        future_state_use = str(row.get("future_object_state_use", ""))
        prefix = "tier_b" if tier == "B" else "tier_c" if tier == "C" else "independent"
        checks.extend([
            _check(
                scope,
                target,
                mode,
                f"{prefix}_no_future_refresh",
                row["state_refresh_count"],
                thresholds.independent_holdout_max_state_refresh_count,
                _pass_metric(row["state_refresh_count"], thresholds.independent_holdout_max_state_refresh_count),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_future_state_use",
                future_state_use,
                "validation_only",
                bool(future_state_use == "validation_only"),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_single_object_state_reference",
                row.get("object_state_reference_rows_available_to_integrator", 0),
                1,
                bool(row.get("object_state_reference_rows_available_to_integrator", 0) == 1),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_origin_not_after_cutoff",
                row.get("forecast_origin_leq_cutoff", ""),
                True,
                bool(str(row.get("forecast_origin_leq_cutoff", "")).lower() == "true"),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_holdout_sample_count",
                row["validation_sample_count"],
                thresholds.independent_holdout_min_validation_samples,
                _pass_minimum(float(row["validation_sample_count"]), float(thresholds.independent_holdout_min_validation_samples)),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_pre_cutoff_arc_days",
                row["forecast_lead_time_days"],
                thresholds.independent_holdout_min_lead_days,
                _pass_minimum(row["forecast_lead_time_days"], thresholds.independent_holdout_min_lead_days),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_forecast_error",
                row["validation_rmse_km"],
                thresholds.independent_holdout_validation_rmse_km_max,
                _pass_metric(row["validation_rmse_km"], thresholds.independent_holdout_validation_rmse_km_max),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_cad_anchor_residual",
                row["cad_anchor_rmse_km"],
                thresholds.independent_holdout_cad_anchor_rmse_km_max,
                _pass_metric(row["cad_anchor_rmse_km"], thresholds.independent_holdout_cad_anchor_rmse_km_max),
            ),
            _check(
                scope,
                target,
                mode,
                f"{prefix}_nearest_cad_error",
                abs(row["nearest_cad_error_km"]),
                thresholds.independent_holdout_nearest_cad_error_km_max,
                _pass_metric(abs(row["nearest_cad_error_km"]), thresholds.independent_holdout_nearest_cad_error_km_max),
            ),
        ])
        if tier == "B":
            checks.append(
                _check(
                    scope,
                    target,
                    mode,
                    "tier_b_initial_state_source",
                    row.get("initial_state_source", ""),
                    "pre_cutoff_horizons_state",
                    bool(row.get("initial_state_source") == "pre_cutoff_horizons_state"),
                )
            )
        if tier == "C":
            checks.extend(
                [
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_initial_state_source",
                        row.get("initial_state_source", ""),
                        "pre_cutoff_astrometry_fit",
                        bool(row.get("initial_state_source") == "pre_cutoff_astrometry_fit"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_total_observation_count",
                        row.get("astrometry_observation_count", 0),
                        thresholds.tier_c_min_astrometry_observations,
                        _pass_minimum(float(row.get("astrometry_observation_count", 0)), float(thresholds.tier_c_min_astrometry_observations)),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_retained_observation_count",
                        row.get("astrometry_fit_retained_count", row.get("astrometry_observation_count", 0)),
                        thresholds.tier_c_min_astrometry_observations,
                        _pass_minimum(float(row.get("astrometry_fit_retained_count", row.get("astrometry_observation_count", 0))), float(thresholds.tier_c_min_astrometry_observations)),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_arc_days",
                        row.get("astrometry_arc_days", float("nan")),
                        thresholds.tier_c_min_astrometry_arc_days,
                        _pass_minimum(float(row.get("astrometry_arc_days", float("nan"))), thresholds.tier_c_min_astrometry_arc_days),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_station_count",
                        row.get("astrometry_station_count", 0),
                        thresholds.tier_c_min_astrometry_stations,
                        _pass_minimum(float(row.get("astrometry_station_count", 0)), float(thresholds.tier_c_min_astrometry_stations)),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_selection_gate_status",
                        row.get("astrometry_selection_gate_status", ""),
                        "accepted",
                        bool(row.get("astrometry_selection_gate_status", "") == "accepted"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_selected_station_count",
                        row.get("astrometry_selection_selected_station_count", row.get("astrometry_station_count", 0)),
                        thresholds.tier_c_min_astrometry_stations,
                        _pass_minimum(
                            float(row.get("astrometry_selection_selected_station_count", row.get("astrometry_station_count", 0))),
                            float(thresholds.tier_c_min_astrometry_stations),
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_selected_apparition_count",
                        row.get("astrometry_selection_selected_apparition_count", 0),
                        thresholds.tier_c_min_astrometry_apparitions,
                        _pass_minimum(
                            float(row.get("astrometry_selection_selected_apparition_count", 0)),
                            float(thresholds.tier_c_min_astrometry_apparitions),
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_apparition_coverage",
                        row.get("astrometry_selection_apparition_coverage_fraction", float("nan")),
                        thresholds.tier_c_min_astrometry_apparition_coverage,
                        _pass_minimum(
                            float(row.get("astrometry_selection_apparition_coverage_fraction", float("nan"))),
                            thresholds.tier_c_min_astrometry_apparition_coverage,
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_fit_rms_arcsec",
                        row.get("astrometry_fit_rms_arcsec", float("nan")),
                        thresholds.tier_c_astrometry_fit_rms_arcsec_max,
                        _pass_metric(float(row.get("astrometry_fit_rms_arcsec", float("nan"))), thresholds.tier_c_astrometry_fit_rms_arcsec_max),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_holdout_rms_arcsec",
                        row.get("astrometry_fit_holdout_rms_arcsec", float("nan")),
                        thresholds.tier_c_astrometry_fit_rms_arcsec_max,
                        _pass_metric(float(row.get("astrometry_fit_holdout_rms_arcsec", float("nan"))), thresholds.tier_c_astrometry_fit_rms_arcsec_max),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_astrometry_debias_status",
                        row.get("astrometry_debias_status", ""),
                        "accepted or not-needed-no-supported-groups",
                        str(row.get("astrometry_debias_status", ""))
                        in {"accepted", "not-needed-no-supported-groups"},
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_force_parameter_gate_status",
                        row.get("astrometry_force_parameter_gate_status", ""),
                        "accepted or not_applicable-fixed_model",
                        str(row.get("astrometry_force_parameter_gate_status", ""))
                        in {"accepted", "not_applicable-fixed_model"},
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_force_parameter_application",
                        row.get("astrometry_force_parameters_applied_to_forecast", ""),
                        "true when force gate is accepted",
                        (
                            str(row.get("astrometry_force_parameter_gate_status", "")) != "accepted"
                            or str(row.get("astrometry_force_parameters_applied_to_forecast", "")).lower() == "true"
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_preforecast_gate_status",
                        row.get("astrometry_preforecast_gate_status", ""),
                        thresholds.tier_c_required_preforecast_gate_status,
                        bool(row.get("astrometry_preforecast_gate_status", "") == thresholds.tier_c_required_preforecast_gate_status),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_branch_ambiguity_status",
                        row.get("astrometry_branch_ambiguity_status", ""),
                        thresholds.tier_c_required_branch_ambiguity_status,
                        bool(row.get("astrometry_branch_ambiguity_status", "") == thresholds.tier_c_required_branch_ambiguity_status),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_branch_position_spread",
                        row.get("astrometry_branch_cutoff_position_spread_km", float("nan")),
                        thresholds.tier_c_branch_position_spread_km_max,
                        _pass_metric(
                            float(row.get("astrometry_branch_cutoff_position_spread_km", float("nan"))),
                            thresholds.tier_c_branch_position_spread_km_max,
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_branch_velocity_spread",
                        row.get("astrometry_branch_cutoff_velocity_spread_m_s", float("nan")),
                        thresholds.tier_c_branch_velocity_spread_m_s_max,
                        _pass_metric(
                            float(row.get("astrometry_branch_cutoff_velocity_spread_m_s", float("nan"))),
                            thresholds.tier_c_branch_velocity_spread_m_s_max,
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_forecast_trust_status",
                        row.get("tier_c_forecast_trust_status", ""),
                        thresholds.tier_c_required_trust_status,
                        bool(row.get("tier_c_forecast_trust_status", "") == thresholds.tier_c_required_trust_status),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_forecast_rmse_gate_status",
                        row.get("tier_c_forecast_rmse_gate_status", ""),
                        "accepted",
                        bool(row.get("tier_c_forecast_rmse_gate_status", "") == "accepted"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_no_horizons_seed",
                        row.get("astrometry_uses_horizons_seed", ""),
                        False,
                        bool(str(row.get("astrometry_uses_horizons_seed", "")).lower() == "false"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_observation_only_seed_source",
                        row.get("astrometry_fit_initial_guess_source", ""),
                        thresholds.tier_c_required_seed_source,
                        bool(row.get("astrometry_fit_initial_guess_source", "") == thresholds.tier_c_required_seed_source),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_fit_forecast_force_model_consistency",
                        row.get("astrometry_fit_force_model", ""),
                        "same_nbody_force_model_as_forecast",
                        bool(row.get("astrometry_fit_force_model", "") == "same_nbody_force_model_as_forecast"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_exact_forecast_model_polish",
                        row.get("astrometry_fit_exact_polish_status", ""),
                        "accepted",
                        bool(row.get("astrometry_fit_exact_polish_status", "") == "accepted"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_fit_integrator_consistency",
                        row.get("astrometry_fit_integrator_consistency_status", ""),
                        "accepted",
                        bool(row.get("astrometry_fit_integrator_consistency_status", "") == "accepted"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_spice_grade_observer_geometry",
                        row.get("astrometry_observer_geometry_models", ""),
                        thresholds.tier_c_required_observer_geometry_model,
                        bool(thresholds.tier_c_required_observer_geometry_model in str(row.get("astrometry_observer_geometry_models", ""))),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_spice_kernel_provenance",
                        row.get(
                            "astrometry_observer_kernel_provenance_status",
                            "",
                        ),
                        "accepted",
                        row.get(
                            "astrometry_observer_kernel_provenance_status",
                            "",
                        )
                        == "accepted",
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_state_convention_audit",
                        (
                            row.get("astrometry_state_convention_status", ""),
                            row.get("astrometry_state_convention_metadata_status", ""),
                            row.get("state_convention_status", ""),
                        ),
                        ("accepted", "accepted-explicit", "accepted"),
                        bool(
                            row.get("astrometry_state_convention_status") == "accepted"
                            and row.get("astrometry_state_convention_metadata_status")
                            == "accepted-explicit"
                            and row.get("state_convention_status") == "accepted"
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_holdout_observation_count",
                        row.get("astrometry_fit_holdout_count", 0),
                        thresholds.tier_c_min_holdout_observations,
                        _pass_minimum(float(row.get("astrometry_fit_holdout_count", 0)), float(thresholds.tier_c_min_holdout_observations)),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_covariance_calibration_status",
                        row.get("astrometry_covariance_calibration_status", ""),
                        thresholds.tier_c_required_covariance_calibration_status,
                        bool(row.get("astrometry_covariance_calibration_status", "") == thresholds.tier_c_required_covariance_calibration_status),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_covariance_transition_status",
                        row.get("astrometry_state_covariance_transition_status", ""),
                        "stm_variational_state_transition_to_cutoff",
                        str(row.get("astrometry_state_covariance_transition_status", "")).startswith(
                            "stm_variational_state_transition_to_cutoff"
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_od_covariance_forecast_status",
                        row.get("od_covariance_forecast_status", ""),
                        "ok",
                        bool(row.get("od_covariance_forecast_status") == "ok"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_od_covariance_width90",
                        row.get("od_covariance_width90_km_median_validation", float("nan")),
                        thresholds.tier_c_od_covariance_width90_km_max,
                        _pass_metric(float(row.get("od_covariance_width90_km_median_validation", float("nan"))), thresholds.tier_c_od_covariance_width90_km_max),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_square_root_information",
                        row.get("astrometry_square_root_information_status", ""),
                        "accepted*",
                        str(row.get("astrometry_square_root_information_status", "")).startswith("accepted"),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_state_substitution_parity",
                        row.get("tier_c_state_substitution_status", ""),
                        "accepted-propagator-parity",
                        row.get("tier_c_state_substitution_status") == "accepted-propagator-parity",
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_clone_bplane_width",
                        max(
                            float(row.get("tier_c_clone_bplane_xi_width90_km", float("nan"))),
                            float(row.get("tier_c_clone_bplane_zeta_width90_km", float("nan"))),
                        ),
                        thresholds.tier_c_clone_bplane_width90_km_max,
                        bool(
                            row.get("tier_c_clone_bplane_status") == "accepted"
                            and _pass_metric(
                                float(row.get("tier_c_clone_bplane_xi_width90_km", float("nan"))),
                                thresholds.tier_c_clone_bplane_width90_km_max,
                            )
                            and _pass_metric(
                                float(row.get("tier_c_clone_bplane_zeta_width90_km", float("nan"))),
                                thresholds.tier_c_clone_bplane_width90_km_max,
                            )
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_encounter_window_validation",
                        row.get("tier_c_encounter_validation_status", ""),
                        "accepted",
                        row.get("tier_c_encounter_validation_status") == "accepted",
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_cad_anchor_requirement",
                        "required" if bool(row.get("cad_anchor_required", False)) else "not_required",
                        "available_when_required",
                        bool(
                            (not thresholds.tier_c_require_cad_anchor)
                            or (not row.get("cad_anchor_required", False))
                            or math.isfinite(float(row.get("cad_anchor_rmse_km", float("nan"))))
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_cad_anchor_available_when_required",
                        math.isfinite(float(row.get("cad_anchor_rmse_km", float("nan")))),
                        True if bool(row.get("cad_anchor_required", False)) else "not_required",
                        bool(
                            (not thresholds.tier_c_require_cad_anchor)
                            or (not row.get("cad_anchor_required", False))
                            or math.isfinite(float(row.get("cad_anchor_rmse_km", float("nan"))))
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_sensitivity_sweep_count",
                        row.get("sensitivity_sweep_count", 0),
                        2 if thresholds.tier_c_require_sensitivity_drift else 1,
                        True
                        if not thresholds.tier_c_require_sensitivity_drift
                        else _pass_minimum(float(row.get("sensitivity_sweep_count", 0)), 2.0),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_sensitivity_rmse_relative_drift",
                        row.get("sensitivity_rmse_relative_drift", float("nan")),
                        thresholds.sensitivity_rmse_relative_drift_max,
                        (
                            _pass_metric(float(row.get("sensitivity_rmse_relative_drift", float("nan"))), thresholds.sensitivity_rmse_relative_drift_max)
                            if not thresholds.tier_c_require_sensitivity_drift
                            else bool(
                                math.isfinite(float(row.get("sensitivity_rmse_relative_drift", float("nan"))))
                                and float(row.get("sensitivity_rmse_relative_drift", float("nan"))) <= thresholds.sensitivity_rmse_relative_drift_max
                            )
                        ),
                    ),
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_sensitivity_cad_anchor_rmse_relative_drift",
                        row.get("sensitivity_cad_anchor_rmse_relative_drift", float("nan")),
                        thresholds.sensitivity_cad_anchor_rmse_relative_drift_max,
                        (
                            _pass_metric(float(row.get("sensitivity_cad_anchor_rmse_relative_drift", float("nan"))), thresholds.sensitivity_cad_anchor_rmse_relative_drift_max)
                            if not thresholds.tier_c_require_sensitivity_drift
                            else bool(
                                math.isfinite(float(row.get("sensitivity_cad_anchor_rmse_relative_drift", float("nan"))))
                                and float(row.get("sensitivity_cad_anchor_rmse_relative_drift", float("nan"))) <= thresholds.sensitivity_cad_anchor_rmse_relative_drift_max
                            )
                        ),
                    ),
                ]
            )
            if mode == "tier_c_plus_radar_pre_cutoff_forecast":
                checks.append(
                    _check(
                        scope,
                        target,
                        mode,
                        "tier_c_plus_radar_residual_gate",
                        {
                            "status": row.get("tier_c_plus_radar_status", ""),
                            "count": row.get("tier_c_plus_radar_observation_count", 0),
                            "normalized_rms": row.get(
                                "tier_c_plus_radar_normalized_rms",
                                float("nan"),
                            ),
                        },
                        {
                            "status": "accepted_radar_assisted_tier_c_plus",
                            "min_count": 1,
                            "normalized_rms_max": thresholds.tier_c_plus_radar_normalized_rms_max,
                        },
                        bool(
                            row.get("tier_c_plus_radar_status")
                            == "accepted_radar_assisted_tier_c_plus"
                            and int(row.get("tier_c_plus_radar_observation_count", 0) or 0)
                            >= 1
                            and _pass_metric(
                                float(
                                    row.get(
                                        "tier_c_plus_radar_normalized_rms",
                                        float("nan"),
                                    )
                                ),
                                thresholds.tier_c_plus_radar_normalized_rms_max,
                            )
                        ),
                    )
                )
        return checks
    if tier == "A" or mode in {"osculating_reconstruction", "tier_a_reconstruction"}:
        metric_checks = [
            ("reconstruction_error", row["validation_rmse_km"], thresholds.reconstruction_validation_rmse_km_max),
            ("reconstruction_cad_anchor_residual", row["cad_anchor_rmse_km"], thresholds.reconstruction_cad_anchor_rmse_km_max),
            ("reconstruction_nearest_cad_error", abs(row["nearest_cad_error_km"]), thresholds.reconstruction_nearest_cad_error_km_max),
        ]
    else:
        metric_checks = [
            ("single_arc_forecast_error", row["validation_rmse_km"], thresholds.single_arc_validation_rmse_km_max),
            ("single_arc_cad_anchor_residual", row["cad_anchor_rmse_km"], thresholds.single_arc_cad_anchor_rmse_km_max),
            ("single_arc_nearest_cad_error", abs(row["nearest_cad_error_km"]), thresholds.single_arc_nearest_cad_error_km_max),
        ]
    out: list[dict[str, Any]] = []
    out.extend(checks)
    for name, value, limit in metric_checks:
        out.append(_check(scope, target, mode, name, value, limit, _pass_metric(value, limit)))
    return out


def _relative_spread(values: list[float]) -> float:
    finite = [abs(float(value)) for value in values if _finite(float(value))]
    if len(finite) < 2:
        return MISSING_SENSITIVITY_DRIFT
    center = max(float(sorted(finite)[len(finite) // 2]), 1e-12)
    return (max(finite) - min(finite)) / center


def _annotate_sensitivity_metrics(rows: list[dict[str, Any]], thresholds: BenchmarkThresholds) -> list[dict[str, Any]]:
    annotated = [dict(row) for row in rows]
    index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in annotated:
        index.setdefault((str(row.get("target", "")), str(row.get("prediction_mode", ""))), []).append(row)

    for key, group in index.items():
        target, mode = key
        sweep_count = len(group)
        rmse_values = [float(row.get("validation_rmse_km", float("nan"))) for row in group]
        finite_rmse_count = sum(_finite(value) for value in rmse_values)
        rmse_drift = _relative_spread(rmse_values)
        finite_anchor_values = [float(row.get("cad_anchor_rmse_km", float("nan"))) for row in group if _finite(float(row.get("cad_anchor_rmse_km", float("nan"))))]
        cad_required = bool(target in CAD_ANCHOR_REQUIRED_TARGETS)
        if len(finite_anchor_values) >= 2:
            anchor_drift = _relative_spread(finite_anchor_values)
            anchor_status = "computed"
        elif not cad_required and not finite_anchor_values:
            anchor_drift = 0.0
            anchor_status = "not_applicable_no_required_cad_anchors"
        else:
            anchor_drift = MISSING_SENSITIVITY_DRIFT
            anchor_status = "missing_required_cad_sensitivity_sweep"
        rmse_status = (
            "computed"
            if finite_rmse_count >= 2
            else "missing_required_sensitivity_sweep"
        )
        for row in group:
            row["sensitivity_rmse_relative_drift"] = rmse_drift
            row["sensitivity_rmse_drift_status"] = rmse_status
            row["sensitivity_cad_anchor_rmse_relative_drift"] = anchor_drift
            row["sensitivity_cad_anchor_drift_status"] = anchor_status
            row["sensitivity_sweep_count"] = int(finite_rmse_count)
    return annotated


def _annotate_derived_tier_c_gates(rows: list[dict[str, Any]], thresholds: BenchmarkThresholds) -> list[dict[str, Any]]:
    annotated = [dict(row) for row in rows]
    shared_thresholds = TierCTrustThresholds(
        validation_rmse_km_max=thresholds.independent_holdout_validation_rmse_km_max,
        nearest_cad_error_km_max=thresholds.independent_holdout_nearest_cad_error_km_max,
        cad_anchor_rmse_km_max=thresholds.independent_holdout_cad_anchor_rmse_km_max,
        min_validation_samples=thresholds.independent_holdout_min_validation_samples,
        min_forecast_lead_days=thresholds.independent_holdout_min_lead_days,
        min_astrometry_observations=thresholds.tier_c_min_astrometry_observations,
        min_astrometry_arc_days=thresholds.tier_c_min_astrometry_arc_days,
        min_astrometry_stations=thresholds.tier_c_min_astrometry_stations,
        min_astrometry_apparitions=thresholds.tier_c_min_astrometry_apparitions,
        min_astrometry_apparition_coverage=thresholds.tier_c_min_astrometry_apparition_coverage,
        astrometry_fit_rms_arcsec_max=thresholds.tier_c_astrometry_fit_rms_arcsec_max,
        min_holdout_observations=thresholds.tier_c_min_holdout_observations,
        branch_position_spread_km_max=thresholds.tier_c_branch_position_spread_km_max,
        branch_velocity_spread_m_s_max=thresholds.tier_c_branch_velocity_spread_m_s_max,
        od_covariance_width90_km_max=thresholds.tier_c_od_covariance_width90_km_max,
        clone_bplane_width90_km_max=thresholds.tier_c_clone_bplane_width90_km_max,
        radar_normalized_rms_max=thresholds.tier_c_plus_radar_normalized_rms_max,
        sensitivity_rmse_relative_drift_max=thresholds.sensitivity_rmse_relative_drift_max,
        sensitivity_cad_anchor_rmse_relative_drift_max=thresholds.sensitivity_cad_anchor_rmse_relative_drift_max,
        min_sensitivity_sweeps=2 if thresholds.tier_c_require_sensitivity_drift else 0,
        required_observer_geometry_model=thresholds.tier_c_required_observer_geometry_model,
    )
    for row in annotated:
        if str(row.get("forecast_tier", "")) != "C":
            continue
        metrics = dict(row)
        metrics["tier_c_plus_radar_required"] = (
            str(row.get("prediction_mode", ""))
            == "tier_c_plus_radar_pre_cutoff_forecast"
        )
        metrics["cad_anchor_required"] = bool(row.get("cad_anchor_required", False)) and bool(
            thresholds.tier_c_require_cad_anchor
        )
        if not thresholds.tier_c_require_sensitivity_drift:
            metrics["sensitivity_sweep_count"] = 0
            metrics["sensitivity_rmse_relative_drift"] = 0.0
            metrics["sensitivity_cad_anchor_rmse_relative_drift"] = 0.0
        result = evaluate_tier_c_trust(metrics, shared_thresholds)
        status = result["gate_statuses"]
        row["tier_c_trust_contract_version"] = "shared-v1"
        row["tier_c_trust_gate_statuses"] = status
        row["tier_c_forecast_rmse_gate_status"] = "accepted" if status["global_forecast_rmse"] else "rejected"
        row["tier_c_branch_ambiguity_gate_status"] = "accepted" if status["branch_ambiguity"] else "rejected"
        row["tier_c_cad_anchor_gate_status"] = "accepted" if status["cad_anchor_rmse"] else "rejected"
        row["tier_c_nearest_cad_gate_status"] = "accepted" if status["nearest_cad_error"] else "rejected"
        row["tier_c_sensitivity_rmse_gate_status"] = "accepted" if status["sensitivity_rmse_drift"] else "missing-or-rejected"
        row["tier_c_sensitivity_cad_anchor_gate_status"] = "accepted" if status["sensitivity_cad_drift"] else "missing-or-rejected"
        row["tier_c_forecast_gate_failures"] = ", ".join(result["gate_failures"])
        row["tier_c_forecast_trust_status"] = result["trust_status"]
        row["trust_claim"] = result["trust_claim"]
    return annotated


def _drift_thresholds(rows: list[dict[str, Any]], thresholds: BenchmarkThresholds) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["target"]), str(row["prediction_mode"])), []).append(row)

    checks: list[dict[str, Any]] = []
    for (target, mode), group in sorted(grouped.items()):
        if len(group) < 2:
            continue
        rmse_drift = _relative_spread([row["validation_rmse_km"] for row in group])
        anchor_drift = _relative_spread([row["cad_anchor_rmse_km"] for row in group])
        checks.extend(
            [
                {
                    "scope": f"{target}:{mode}",
                    "target": target,
                    "mode": mode,
                    "check": "sensitivity_rmse_relative_drift",
                    "value": rmse_drift,
                    "limit": thresholds.sensitivity_rmse_relative_drift_max,
                    "passed": bool(rmse_drift <= thresholds.sensitivity_rmse_relative_drift_max),
                },
                {
                    "scope": f"{target}:{mode}",
                    "target": target,
                    "mode": mode,
                    "check": "sensitivity_cad_anchor_rmse_relative_drift",
                    "value": anchor_drift,
                    "limit": thresholds.sensitivity_cad_anchor_rmse_relative_drift_max,
                    "passed": bool(anchor_drift <= thresholds.sensitivity_cad_anchor_rmse_relative_drift_max),
                },
            ]
        )
    return checks


def evaluate_thresholds(
    rows: list[dict[str, Any]],
    thresholds: BenchmarkThresholds,
    allow_partial: bool,
) -> tuple[list[dict[str, Any]], bool]:
    rows[:] = _annotate_sensitivity_metrics(rows, thresholds)
    rows[:] = _annotate_derived_tier_c_gates(rows, thresholds)
    checks: list[dict[str, Any]] = []
    targets = sorted({str(row["target"]) for row in rows if row.get("target")})
    if not allow_partial:
        passed = len(targets) >= thresholds.min_completed_targets
        checks.append(
            {
                "scope": "benchmark_suite",
                "target": ",".join(targets),
                "mode": "all",
                "check": "completed_target_count",
                "value": len(targets),
                "limit": thresholds.min_completed_targets,
                "passed": bool(passed),
            }
        )
    for row in rows:
        checks.extend(_row_thresholds(row, thresholds))
    checks.extend(_drift_thresholds(rows, thresholds))
    failed = [check for check in checks if check["passed"] is False]
    return checks, not failed


def write_evaluation(output_root: Path, rows: list[dict[str, Any]], checks: list[dict[str, Any]], thresholds: BenchmarkThresholds) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "benchmark_summary.csv"
    checks_path = output_root / "threshold_report.csv"
    json_path = output_root / "threshold_report.json"
    md_path = output_root / "threshold_report.md"
    if rows:
        with summary_path.open("w", newline="", encoding="utf-8") as fh:
            fieldnames = list(rows[0].keys())
            for row in rows[1:]:
                fieldnames.extend(key for key in row if key not in fieldnames)
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if checks:
        with checks_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(checks[0].keys()))
            writer.writeheader()
            writer.writerows(checks)
    neo.write_json_artifact(
        json_path,
        {
            "thresholds": asdict(thresholds),
            "rows": rows,
            "checks": checks,
            "passed": all(check["passed"] is not False for check in checks),
        },
    )
    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("# NEO Benchmark Threshold Report\n\n")
        fh.write(f"Overall: {'PASS' if all(check['passed'] is not False for check in checks) else 'FAIL'}\n\n")
        fh.write("| target | mode | check | value | limit | passed |\n")
        fh.write("| --- | --- | --- | --- | --- | --- |\n")
        for check in checks:
            fh.write(
                f"| {check['target']} | {check['mode']} | {check['check']} | "
                f"{check['value']} | {check['limit']} | {check['passed']} |\n"
            )
    print(f"wrote {summary_path}")
    print(f"wrote {checks_path}")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ASTEROID-NEO for Apophis with hard forecast thresholds.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "neo_benchmarks")
    parser.add_argument("--thresholds", type=Path, help="Optional JSON file overriding benchmark thresholds.")
    parser.add_argument("--execute", action="store_true", help="Run the planned benchmark commands.")
    parser.add_argument("--resume", action="store_true", help="Skip planned runs whose report.json already exists.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue executing later benchmark runs after a command failure.")
    parser.add_argument("--dry-run", action="store_true", help="Write and print the benchmark manifest only.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate completed benchmark report.json files.")
    parser.add_argument("--bundle", action="append", type=Path, default=[], help="Additional output bundle to evaluate.")
    parser.add_argument("--include-local-outputs", action="store_true", help="Evaluate the existing local Apophis output bundles.")
    parser.add_argument("--allow-partial", action="store_true", help="Do not fail when fewer than the configured target count is complete.")
    parser.add_argument("--no-fail", action="store_true", help="Always exit 0 after writing threshold reports.")
    parser.add_argument("--max-runs", type=int, default=0, help="Limit planned/executed benchmark runs; 0 means all.")
    parser.add_argument("--astrometry-root", type=Path, default=None, help="Optional directory containing Tier C astrometry CSV files by target label or id.")
    parser.add_argument("--include-tier-c", action="store_true", help="Include Tier C profiles when matching astrometry CSV files are available.")
    parser.add_argument("--radar-root", type=Path, default=None, help="Optional directory containing pre-cutoff radar range/range-rate CSVs; enables a separate Tier C+ profile.")
    parser.add_argument("--job-timeout-seconds", type=int, default=0, help="Override per-profile benchmark runtime guard; 0 uses the profile default.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    thresholds = load_thresholds(args.thresholds)
    manifest = build_manifest(
        args.output_root,
        astrometry_root=args.astrometry_root,
        include_tier_c=args.include_tier_c,
        radar_root=args.radar_root,
    )
    if args.max_runs > 0:
        manifest = manifest[: args.max_runs]

    if args.evaluate:
        bundles = list(args.bundle)
        if args.include_local_outputs:
            bundles.extend(
                [
                    ROOT / "outputs" / "predictor_full",
                    ROOT / "outputs" / "predictor_high_samples",
                    ROOT / "outputs" / "predictor_3x_samples",
                    ROOT / "outputs" / "predictor_refresh30",
                ]
            )
        rows = collect_report_rows(args.output_root, bundles)
        checks, passed = evaluate_thresholds(rows, thresholds, allow_partial=args.allow_partial)
        write_evaluation(args.output_root, rows, checks, thresholds)
        if not rows:
            print("no completed benchmark reports found", file=sys.stderr)
            return 2 if not args.no_fail else 0
        return 0 if (passed or args.no_fail) else 2

    write_manifest(args.output_root, manifest)
    print(f"planned {len(manifest)} benchmark runs under {args.output_root}")
    for row in manifest:
        print(" ".join(row["command"]))
    if args.dry_run or not args.execute:
        return 0
    failures: list[dict[str, Any]] = []
    for row in manifest:
        print(f"\n=== running {row['target_label']} / {row['profile']} ===")
        report_path = Path(str(row["output_dir"])) / "report.json"
        if args.resume and report_path.exists():
            print(f"skipping existing report: {report_path}")
            continue
        timeout_seconds = int(args.job_timeout_seconds or row.get("runtime_timeout_seconds", 0) or 0)
        started = time.monotonic()
        try:
            result = subprocess.run(
                row["command"],
                cwd=ROOT,
                check=False,
                timeout=timeout_seconds if timeout_seconds > 0 else None,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            report_path = write_runtime_failure_report(
                row,
                failure_kind="timeout",
                message=f"benchmark job exceeded {timeout_seconds} seconds",
                returncode=None,
                elapsed_seconds=elapsed,
                timeout_seconds=timeout_seconds,
            )
            failure = {
                "target_label": row["target_label"],
                "target": row["target"],
                "profile": row["profile"],
                "returncode": None,
                "failure_kind": "timeout",
                "elapsed_seconds": elapsed,
                "timeout_seconds": timeout_seconds,
                "output_dir": row["output_dir"],
                "report": str(report_path),
                "command": row["command"],
            }
            failures.append(failure)
            print(
                f"FAILED {row['target_label']} / {row['profile']} with timeout after {elapsed:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            if not args.continue_on_error:
                raise subprocess.CalledProcessError(124, row["command"]) from exc
            continue
        elapsed = time.monotonic() - started
        if result.returncode != 0:
            report_path = write_runtime_failure_report(
                row,
                failure_kind="nonzero-exit",
                message=f"benchmark command exited with return code {result.returncode}",
                returncode=int(result.returncode),
                elapsed_seconds=elapsed,
                timeout_seconds=timeout_seconds,
            )
            failure = {
                "target_label": row["target_label"],
                "target": row["target"],
                "profile": row["profile"],
                "returncode": int(result.returncode),
                "failure_kind": "nonzero-exit",
                "elapsed_seconds": elapsed,
                "timeout_seconds": timeout_seconds,
                "output_dir": row["output_dir"],
                "report": str(report_path),
                "command": row["command"],
            }
            failures.append(failure)
            print(
                f"FAILED {row['target_label']} / {row['profile']} "
                f"with return code {result.returncode}",
                file=sys.stderr,
                flush=True,
            )
            if not args.continue_on_error:
                raise subprocess.CalledProcessError(result.returncode, row["command"])
    if failures:
        failure_path = args.output_root / "benchmark_failures.json"
        neo.write_json_artifact(failure_path, failures)
        print(f"wrote {failure_path}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
