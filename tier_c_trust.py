"""Shared fail-closed Tier C independent-forecast trust evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TierCTrustThresholds:
    validation_rmse_km_max: float = 500_000.0
    nearest_cad_error_km_max: float = 5_000.0
    cad_anchor_rmse_km_max: float = 25_000.0
    min_validation_samples: int = 365
    min_forecast_lead_days: float = 365.0
    min_astrometry_observations: int = 30
    min_astrometry_arc_days: float = 7.0
    min_astrometry_stations: int = 2
    astrometry_fit_rms_arcsec_max: float = 2.0
    min_holdout_observations: int = 2
    branch_position_spread_km_max: float = 250_000.0
    branch_velocity_spread_m_s_max: float = 2.0
    od_covariance_width90_km_max: float = 1.0e9
    sensitivity_rmse_relative_drift_max: float = 0.15
    sensitivity_cad_anchor_rmse_relative_drift_max: float = 0.10
    min_sensitivity_sweeps: int = 2
    required_observer_geometry_model: str = "spice_itrf93_to_j2000_ecliptic"


def _number(metrics: Mapping[str, Any], key: str) -> float:
    try:
        value = float(metrics.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")
    return value


def _integer(metrics: Mapping[str, Any], key: str) -> int:
    try:
        return int(metrics.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0


def _finite_at_most(value: float, limit: float) -> bool:
    return math.isfinite(value) and value <= limit


def _finite_at_least(value: float, limit: float) -> bool:
    return math.isfinite(value) and value >= limit


def evaluate_tier_c_trust(
    metrics: Mapping[str, Any],
    thresholds: TierCTrustThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate every Tier C trust gate from raw metrics.

    Missing, malformed, or non-finite evidence always rejects the trust claim.
    The same function is used by direct predictor reports and benchmark summaries.
    """

    limits = thresholds or TierCTrustThresholds()
    statuses: dict[str, bool] = {}

    statuses["astrometry_preforecast"] = str(metrics.get("astrometry_preforecast_gate_status", "")) == "accepted"
    statuses["optimizer_convergence"] = metrics.get("astrometry_fit_success") is True
    statuses["exact_forecast_polish"] = str(metrics.get("astrometry_fit_exact_polish_status", "")) == "accepted"
    statuses["integrator_consistency"] = str(metrics.get("astrometry_fit_integrator_consistency_status", "")) == "accepted"
    statuses["variational_jacobian"] = str(metrics.get("astrometry_fit_variational_equations_status", "")).startswith(
        "accepted_analytic"
    )
    statuses["observer_geometry"] = (
        str(metrics.get("astrometry_geometry_validation_status", "")) == "accepted"
        and limits.required_observer_geometry_model
        in str(metrics.get("astrometry_observer_geometry_models", ""))
    )
    statuses["ephemeris_provenance"] = str(metrics.get("astrometry_ephemeris_consistency_status", "")) == "accepted"

    statuses["astrometry_observation_count"] = _integer(metrics, "astrometry_observation_count") >= limits.min_astrometry_observations
    statuses["astrometry_arc"] = _finite_at_least(
        _number(metrics, "astrometry_arc_days"), limits.min_astrometry_arc_days
    )
    statuses["astrometry_station_count"] = _integer(metrics, "astrometry_station_count") >= limits.min_astrometry_stations
    statuses["astrometry_fit_rms"] = _finite_at_most(
        _number(metrics, "astrometry_fit_rms_arcsec"), limits.astrometry_fit_rms_arcsec_max
    )
    statuses["astrometry_holdout_count"] = _integer(metrics, "astrometry_fit_holdout_count") >= limits.min_holdout_observations
    statuses["astrometry_holdout_rms"] = _finite_at_most(
        _number(metrics, "astrometry_fit_holdout_rms_arcsec"), limits.astrometry_fit_rms_arcsec_max
    )
    statuses["grouped_holdout"] = str(metrics.get("astrometry_holdout_strategy", "")) == "grouped_night_station_block"

    branch_count = _integer(metrics, "astrometry_branch_accepted_count")
    statuses["admissible_branch"] = branch_count >= 1
    statuses["branch_ambiguity"] = (
        branch_count >= 1
        and str(metrics.get("astrometry_branch_ambiguity_status", "")) == "accepted"
        and _finite_at_most(
            _number(metrics, "astrometry_branch_cutoff_position_spread_km"),
            limits.branch_position_spread_km_max,
        )
        and _finite_at_most(
            _number(metrics, "astrometry_branch_cutoff_velocity_spread_m_s"),
            limits.branch_velocity_spread_m_s_max,
        )
    )

    statuses["force_parameter_model"] = str(metrics.get("astrometry_force_parameter_gate_status", "")) in {
        "accepted",
        "not_applicable-fixed_model",
    }
    statuses["covariance_calibration"] = str(metrics.get("astrometry_covariance_calibration_status", "")) == "heldout_residual_inflated"
    statuses["stm_covariance_transition"] = str(metrics.get("astrometry_state_covariance_transition_status", "")).startswith(
        "stm_variational_state_transition_to_cutoff"
    )
    statuses["od_covariance_forecast"] = (
        str(metrics.get("od_covariance_forecast_status", "")) == "ok"
        and _finite_at_most(
            _number(metrics, "od_covariance_width90_km_median_validation"),
            limits.od_covariance_width90_km_max,
        )
    )

    statuses["forecast_validation_coverage"] = (
        _integer(metrics, "validation_sample_count") >= limits.min_validation_samples
        and _finite_at_least(_number(metrics, "forecast_lead_time_days"), limits.min_forecast_lead_days)
    )
    statuses["global_forecast_rmse"] = _finite_at_most(
        _number(metrics, "validation_rmse_km"), limits.validation_rmse_km_max
    )

    cad_required = bool(metrics.get("cad_anchor_required", True))
    cad_available = _integer(metrics, "cad_anchor_scored_count") >= 1
    statuses["cad_anchor_available"] = (not cad_required) or cad_available
    statuses["cad_anchor_rmse"] = (not cad_required) or (
        cad_available
        and _finite_at_most(_number(metrics, "cad_anchor_rmse_km"), limits.cad_anchor_rmse_km_max)
    )
    statuses["nearest_cad_error"] = (not cad_required) or (
        cad_available
        and _finite_at_most(abs(_number(metrics, "nearest_cad_error_km")), limits.nearest_cad_error_km_max)
    )

    sweep_count = _integer(metrics, "sensitivity_sweep_count")
    statuses["sensitivity_rmse_drift"] = (
        sweep_count >= limits.min_sensitivity_sweeps
        and _finite_at_most(
            _number(metrics, "sensitivity_rmse_relative_drift"),
            limits.sensitivity_rmse_relative_drift_max,
        )
    )
    statuses["sensitivity_cad_drift"] = (
        sweep_count >= limits.min_sensitivity_sweeps
        and (
            not cad_required
            or _finite_at_most(
                _number(metrics, "sensitivity_cad_anchor_rmse_relative_drift"),
                limits.sensitivity_cad_anchor_rmse_relative_drift_max,
            )
        )
    )

    labels = {
        "astrometry_preforecast": "astrometry preforecast",
        "optimizer_convergence": "OD optimizer convergence",
        "exact_forecast_polish": "exact forecast-model polish",
        "integrator_consistency": "fit/forecast integrator consistency",
        "variational_jacobian": "analytic variational Jacobian",
        "observer_geometry": "SPICE observer geometry",
        "ephemeris_provenance": "ephemeris provenance",
        "astrometry_observation_count": "astrometry observation count",
        "astrometry_arc": "astrometry arc length",
        "astrometry_station_count": "astrometry station diversity",
        "astrometry_fit_rms": "astrometry fit RMS",
        "astrometry_holdout_count": "astrometry holdout count",
        "astrometry_holdout_rms": "astrometry holdout RMS",
        "grouped_holdout": "grouped night/station holdout",
        "admissible_branch": "no admissible OD branch",
        "branch_ambiguity": "range-branch ambiguity",
        "force_parameter_model": "force-model drift",
        "covariance_calibration": "covariance calibration",
        "stm_covariance_transition": "STM covariance transition",
        "od_covariance_forecast": "OD covariance forecast",
        "forecast_validation_coverage": "forecast validation coverage",
        "global_forecast_rmse": "global forecast RMSE",
        "cad_anchor_available": "required CAD anchor unavailable",
        "cad_anchor_rmse": "CAD-anchor RMSE",
        "nearest_cad_error": "nearest-CAD error",
        "sensitivity_rmse_drift": "sensitivity RMSE drift",
        "sensitivity_cad_drift": "sensitivity CAD-anchor drift",
    }
    failures = [labels[name] for name, passed in statuses.items() if not passed]
    accepted = not failures
    claim = (
        "independent-style forecast after all Tier C astrometry, geometry, covariance, forecast, CAD, and sensitivity gates"
        if accepted
        else "not forecast evidence; Tier C gate rejected: " + ", ".join(failures)
    )
    return {
        "accepted": accepted,
        "gate_statuses": statuses,
        "gate_failures": failures,
        "trust_status": "accepted" if accepted else "rejected-forecast-gates",
        "trust_claim": claim,
    }
