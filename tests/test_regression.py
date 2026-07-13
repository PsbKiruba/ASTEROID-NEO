from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import asteroid_neo as neo
import neo_infographic_viewer as viewer
from tools import benchmark_neos as bench


FIXTURE_BUNDLE = Path(__file__).parent / "fixtures" / "dense_bundle"


def test_classifier_boundaries() -> None:
    assert neo.classify_neo_group(0.922, 0.746, 1.099) == "ATE"
    assert neo.classify_neo_group(1.0, 1.017, 1.5) == "APO"
    assert neo.classify_neo_group(1.1, 1.3, 1.8) == "AMO"
    assert neo.classify_neo_group(0.8, 0.6, 0.9) == "IEO"
    assert neo.classify_neo_group(0.9, 0.7, 0.983) == "NEO_UNCLASSIFIED_BOUNDARY"
    assert neo.classify_neo_group(1.4, 1.31, 2.0) == "NON_NEO"


def test_hypothesis_v_parameter_is_orbital_tilt_not_speed_ratio() -> None:
    elements = neo.OrbitElements(
        eccentricity=0.19,
        semi_major_axis_au=0.922,
        perihelion_au=0.746,
        inclination_deg=3.0,
        node_deg=None,
        peri_arg_deg=None,
        mean_anomaly_deg=None,
        period_days=323.6,
        aphelion_au=1.098,
        moid_au=0.00036,
        epoch_jd=None,
        orbit_id="fixture",
        condition_code="0",
    )
    close = neo.CloseApproach(
        calendar_date_tdb="A.D. 2029-Apr-13 21:46",
        jd_tdb=2462240.4,
        distance_au=0.000254,
        distance_min_au=None,
        distance_max_au=None,
        v_rel_km_s=30.0,
        v_inf_km_s=None,
        t_sigma=None,
        orbit_id=None,
    )
    obj = neo.NEOObject(
        designation="fixture",
        fullname="fixture",
        spkid=None,
        orbit_class_code="ATE",
        orbit_class_name=None,
        neo=True,
        pha=True,
        elements=elements,
        physical=neo.PhysicalParameters(),
        close_approaches=[close],
        sentry=neo.SentryStatus(active=False),
        sources=[],
    )

    hyp = neo.evaluate_hypothesis(obj)

    assert hyp.inputs.orbital_tilt_rad == pytest.approx(math.radians(elements.inclination_deg))
    assert hyp.inputs.orbital_tilt_deg == pytest.approx(elements.inclination_deg)
    assert hyp.inputs.orbital_tilt_rad != pytest.approx(close.v_rel_km_s * 1000.0 / neo.C_M_S)
    assert not hasattr(hyp.inputs, "upsilon_v_over_c")


def test_horizons_vector_csv_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "signature": {"version": "fixture", "source": "JPL"},
        "result": """
Header
$$SOE
2462240.500000, A.D. 2029-Apr-14 00:00:00.0000, 1.0, 2.0, 3.0, 0.1, 0.2, 0.3,
bad,row
2462241.500000, A.D. 2029-Apr-15 00:00:00.0000, 1.5, 2.5, 3.5, 0.4, 0.5, 0.6,
$$EOE
Footer
""",
    }

    def fake_http_json(url: str, params: dict[str, object], timeout: float = 30.0) -> tuple[dict[str, object], str]:
        return payload, "https://fixture.invalid/horizons"

    monkeypatch.setattr(neo, "_http_json", fake_http_json)
    vectors = neo.fetch_horizons_vectors("99942", "500@399", "2029-04-13", "2029-04-16", "1d")
    assert vectors.center == "500@399"
    assert vectors.jd_tdb == [2462240.5, 2462241.5]
    assert vectors.calendar_tdb[0].startswith("A.D. 2029-Apr-14")
    assert vectors.state_au_d[1] == [1.5, 2.5, 3.5, 0.4, 0.5, 0.6]


def test_dense_bundle_loading_and_cad_anchor_matching() -> None:
    run = viewer.load_run(FIXTURE_BUNDLE)
    assert len(run.jd) == 5
    assert run.close_index == 2
    assert run.calendar[run.close_index].startswith("A.D. 2029-Apr-13 21:45")
    assert run.anchors[0].nearest_index == 2
    assert run.anchors[0].integrated_minus_cad_km == pytest.approx(42.0)
    assert run.earth_fixed_au.tolist() == pytest.approx(run.pos_au[2].tolist())


def test_output_schema_validation_accepts_fixture_bundle() -> None:
    report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
    neo.validate_report_dict(report)
    neo.validate_csv_table(FIXTURE_BUNDLE / "table_dynamical_integrator_timeseries.csv")
    neo.validate_csv_table(FIXTURE_BUNDLE / "table_dynamical_integrator_anchor_validation.csv")


def test_output_schema_validation_rejects_missing_required_column(tmp_path: Path) -> None:
    table = tmp_path / "table_dynamical_integrator_timeseries.csv"
    table.write_text("jd_tdb,calendar_tdb\n2462240.5,A.D. 2029-Apr-14\n", encoding="utf-8")
    with pytest.raises(neo.SchemaValidationError):
        neo.validate_csv_table(table)


def test_output_schema_validation_rejects_tier_b_origin_leak() -> None:
    report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
    report["dynamics"]["numerical_diagnostics"].update(
        {
            "forecast_tier": "B",
            "forecast_protocol": "pre_cutoff_horizons_state_forecast",
            "future_object_state_use": "validation_only",
            "initial_state_source": "pre_cutoff_horizons_state",
            "trust_claim": "independent-style forecast",
            "object_state_reference_rows_available_to_integrator": 1,
            "forecast_origin_leq_cutoff": False,
        }
    )
    with pytest.raises(neo.SchemaValidationError):
        neo.validate_report_dict(report)


def test_forecast_origin_index_uses_last_pre_cutoff_sample() -> None:
    jd = [10.0, 11.0, 12.0, 13.0]
    assert neo._forecast_origin_index(jd, 12.0) == 2
    assert neo._forecast_origin_index(jd, 12.4) == 2
    assert neo._forecast_origin_index(jd, 13.0) == 3
    with pytest.raises(neo.SourceError):
        neo._forecast_origin_index(jd, 9.9)


def test_tier_c_astrometry_selector_balances_dense_cluster() -> None:
    import numpy as np

    count = 80
    obs = {
        "jd": np.asarray([2459000.0 + i * 0.1 for i in range(count)], dtype=float),
        "sigma_arcsec": np.ones(count, dtype=float),
        "station": np.asarray([f"S{i % 12:02d}" for i in range(count)], dtype=object),
        "astcat": np.asarray(["Gaia2" if i % 3 else "USNOB1" for i in range(count)], dtype=object),
        "obsid": np.asarray([f"obs-{i}" for i in range(count)], dtype=object),
        "observer": np.zeros((count, 3), dtype=float),
    }
    thinned, indices, diagnostics = neo._thin_pre_cutoff_astrometry(obs, 24)

    assert len(indices) == 24
    assert indices[0] == 0
    assert indices[-1] == count - 1
    assert len(set(thinned["station"])) >= 8
    assert "Gaia2" in set(thinned["astcat"])
    assert diagnostics["astrometry_selection_method"] == "quality_balanced_temporal_station_catalog_cap"
    assert diagnostics["astrometry_selection_selected_station_count"] >= 8


def test_tier_c_astrometry_fit_uses_nbody_od_model(tmp_path: Path) -> None:
    cutoff_jd = 2460000.5
    state = [1.0, 0.2, 0.1, 8.0e-4, -3.0e-4, 1.0e-4]

    def ra_dec_from_ecliptic_unit(ecl: list[float]) -> tuple[float, float]:
        ce = math.cos(neo.J2000_OBLIQUITY_RAD)
        se = math.sin(neo.J2000_OBLIQUITY_RAD)
        equatorial = [ecl[0], ce * ecl[1] - se * ecl[2], se * ecl[1] + ce * ecl[2]]
        return math.degrees(math.atan2(equatorial[1], equatorial[0])) % 360.0, math.degrees(math.asin(equatorial[2]))

    csv_path = tmp_path / "astrometry.csv"
    rows = [
        "jd_tdb,ra_deg,dec_deg,observer_x_au,observer_y_au,observer_z_au,observer_vx_au_d,observer_vy_au_d,observer_vz_au_d,sigma_arcsec,stn,astcat,obsid,observer_geometry",
    ]
    for i in range(10):
        jd = cutoff_jd - 9 + i
        dt = jd - cutoff_jd
        obj = [state[k] + state[k + 3] * dt for k in range(3)]
        observer = [0.06 * math.cos(0.25 * i), 0.05 * math.sin(0.31 * i), 0.02 * math.sin(0.17 * i)]
        rel = [obj[k] - observer[k] for k in range(3)]
        norm = math.sqrt(sum(value * value for value in rel))
        ra, dec = ra_dec_from_ecliptic_unit([value / norm for value in rel])
        rows.append(
            f"{jd:.6f},{ra:.10f},{dec:.10f},{observer[0]:.12e},{observer[1]:.12e},{observer[2]:.12e},0,0,0,0.2,{500 + (i % 2)},GaiaDR3,obs{i},fixture_topocentric"
        )
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    dummy_neo = SimpleNamespace(physical=neo.PhysicalParameters())
    fitted, diagnostics = neo._fit_pre_cutoff_astrometric_state(
        csv_path,
        cutoff_jd,
        6,
        dummy_neo,
        None,
        {},
        "barycentric",
        (1.0, 0.0, 0.0),
        1.0,
        0.0,
        0.0,
        "RK4",
        1.0e-10,
        1.0e-12,
        False,
        False,
    )
    assert fitted[:3].tolist() == pytest.approx(state[:3], abs=5e-3)
    assert diagnostics["astrometry_fit_model"] == "staged_robust_nbody_topocentric_angular_od_with_light_time_aberration_exact_forecast_polish_and_holdout_covariance_calibration"
    assert diagnostics["astrometry_fit_initial_guess_source"] == "observation_only_range_grid_multistart"
    assert diagnostics["astrometry_uses_horizons_seed"] is False
    assert diagnostics["astrometry_fit_force_model"] == "same_nbody_force_model_as_forecast"
    assert diagnostics["astrometry_fit_solver"] == "staged_scipy_least_squares_differential_correction_with_exact_forecast_model_polish"
    assert diagnostics["astrometry_fit_exact_polish_status"] == "accepted"
    assert diagnostics["astrometry_fit_integrator_consistency_status"] == "accepted"
    assert diagnostics["astrometry_fit_stage_count"] >= 4
    assert diagnostics["astrometry_light_time_model"] == "iterative_first_order_retarded_position"
    assert diagnostics["astrometry_aberration_model"] == "first_order_observer_velocity_transverse_aberration"
    assert diagnostics["astrometry_fit_rms_arcsec"] < 2.0e-2
    assert len(diagnostics["astrometry_state_covariance_matrix"]) == 6


def test_tier_c_astrometry_fit_keeps_far_range_branch(tmp_path: Path) -> None:
    cutoff_jd = 2460000.5
    state = [2.8, -0.7, 0.35, -1.2e-3, 8.0e-4, -2.0e-4]
    c_au_d = neo.C_M_S * neo.SECONDS_PER_DAY / neo.AU_M

    def ra_dec_from_ecliptic_unit(ecl: list[float]) -> tuple[float, float]:
        ce = math.cos(neo.J2000_OBLIQUITY_RAD)
        se = math.sin(neo.J2000_OBLIQUITY_RAD)
        equatorial = [ecl[0], ce * ecl[1] - se * ecl[2], se * ecl[1] + ce * ecl[2]]
        return math.degrees(math.atan2(equatorial[1], equatorial[0])) % 360.0, math.degrees(math.asin(equatorial[2]))

    csv_path = tmp_path / "far_astrometry.csv"
    rows = [
        "jd_tdb,ra_deg,dec_deg,observer_x_au,observer_y_au,observer_z_au,observer_vx_au_d,observer_vy_au_d,observer_vz_au_d,sigma_arcsec,stn,astcat,obsid,observer_geometry",
    ]
    for i in range(14):
        jd = cutoff_jd - 65 + 5 * i
        dt = jd - cutoff_jd
        observer = [
            0.18 * math.cos(0.19 * i),
            0.16 * math.sin(0.23 * i),
            0.04 * math.sin(0.11 * i),
        ]
        receive_pos = [state[k] + state[k + 3] * dt for k in range(3)]
        emit_pos = receive_pos[:]
        for _ in range(3):
            rel_iter = [emit_pos[k] - observer[k] for k in range(3)]
            light_time_days = math.sqrt(sum(value * value for value in rel_iter)) / c_au_d
            emit_pos = [receive_pos[k] - state[k + 3] * light_time_days for k in range(3)]
        rel = [emit_pos[k] - observer[k] for k in range(3)]
        norm = math.sqrt(sum(value * value for value in rel))
        ra, dec = ra_dec_from_ecliptic_unit([value / norm for value in rel])
        rows.append(
            f"{jd:.6f},{ra:.10f},{dec:.10f},{observer[0]:.12e},{observer[1]:.12e},{observer[2]:.12e},0,0,0,0.2,{600 + (i % 3)},GaiaDR3,far{i},fixture_topocentric"
        )
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    dummy_neo = SimpleNamespace(physical=neo.PhysicalParameters())
    fitted, diagnostics = neo._fit_pre_cutoff_astrometric_state(
        csv_path,
        cutoff_jd,
        8,
        dummy_neo,
        None,
        {},
        "barycentric",
        (1.0, 0.0, 0.0),
        4.0,
        0.0,
        0.0,
        "RK4",
        1.0e-9,
        1.0e-11,
        False,
        False,
        max_seed_candidates=16,
        fit_max_nfev=300,
        holdout_observations=2,
    )
    assert fitted[:3].tolist() == pytest.approx(state[:3], abs=8e-3)
    assert diagnostics["astrometry_fit_rms_arcsec"] < 3.0e-2
    selected_ranges = diagnostics["astrometry_shooting_seed_selected_ranges_au"]
    assert any(max(pair) >= 2.5 for pair in selected_ranges)


def test_tier_c_od_covariance_forecast_table_validates(tmp_path: Path) -> None:
    dummy_neo = SimpleNamespace(physical=neo.PhysicalParameters())
    jd = [100.0, 101.0, 102.0, 103.0]
    earth = [[0.0, 0.0, 0.0] for _ in jd]
    state = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    covariance = [[0.0 for _ in range(6)] for _ in range(6)]
    covariance[0][0] = 1.0e-12
    covariance[1][1] = 1.0e-12
    covariance[2][2] = 1.0e-12
    diagnostics: dict[str, object] = {}
    paths = neo._write_od_covariance_forecast(
        tmp_path,
        dummy_neo,
        None,
        jd,
        state,
        covariance,
        earth,
        [1.0 for _ in jd],
        {
            "calendar": [f"A.D. 2000-Jan-{i + 1:02d} 00:00:00.0000" for i in range(len(jd))],
            "forecast_validation_mask": [False, True, True, True],
        },
        {},
        "barycentric",
        (1.0, 0.0, 0.0),
        1.0,
        0.0,
        0.0,
        "DOP853",
        1.0e-10,
        1.0e-12,
        False,
        False,
        [],
        13,
        diagnostics,
    )
    assert diagnostics["od_covariance_forecast_status"] == "ok"
    assert len(paths) == 1
    neo.validate_csv_table(Path(paths[0]))


def test_synthetic_od_truth_harness_recovers_known_state(tmp_path: Path) -> None:
    summary = neo.run_synthetic_od_recovery_truth_test(
        tmp_path / "synthetic_truth",
        observation_count=36,
        arc_days=120.0,
        station_count=5,
    )
    assert summary["passed"] is True
    assert summary["position_error_km"] < 1000.0
    assert summary["fit_rms_arcsec"] < 0.05
    residual_table = tmp_path / "synthetic_truth" / "table_tier_c_astrometry_residuals.csv"
    assert residual_table.exists()
    neo.validate_csv_table(residual_table)


def test_sensitivity_summary_writes_existing_bundle_report(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "sensitivity_sweep.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--summarize-existing",
            "--existing-bundle",
            str(FIXTURE_BUNDLE),
            "--output-root",
            str(tmp_path),
        ],
        check=True,
    )
    summary = json.loads((tmp_path / "existing_bundle_sensitivity_summary.json").read_text(encoding="utf-8"))
    assert summary[0]["n_samples"] == 5
    assert summary[0]["nearest_cad_error_km"] == pytest.approx(42.0)
    assert (tmp_path / "existing_bundle_sensitivity_summary.csv").exists()


def test_benchmark_thresholds_pass_fixture_bundle(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--bundle",
            str(FIXTURE_BUNDLE),
            "--output-root",
            str(tmp_path),
            "--allow-partial",
        ],
        check=True,
    )
    report = json.loads((tmp_path / "threshold_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert (tmp_path / "benchmark_summary.csv").exists()


def test_benchmark_thresholds_fail_hard_limit(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text('{"single_arc_validation_rmse_km_max": 1.0}', encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--bundle",
            str(FIXTURE_BUNDLE),
            "--output-root",
            str(tmp_path),
            "--thresholds",
            str(thresholds),
            "--allow-partial",
        ],
        check=False,
    )
    assert result.returncode == 2
    report = json.loads((tmp_path / "threshold_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False


def test_benchmark_independent_holdout_gates_accept_fixture(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    bundle = tmp_path / "independent_bundle"
    bundle.mkdir()
    report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
    diagnostics = report["dynamics"]["numerical_diagnostics"]
    diagnostics.update(
        {
            "prediction_mode": "independent_holdout_forecast",
            "forecast_protocol": "future_holdout_single_arc",
            "state_refresh_count": 0,
            "validation_sample_count": 4,
            "forecast_lead_time_days": 10.0,
            "future_object_state_use": "validation_only",
            "object_state_reference_rows_available_to_integrator": 1,
            "forecast_origin_leq_cutoff": True,
        }
    )
    (bundle / "report.json").write_text(json.dumps(report), encoding="utf-8")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(
        '{"independent_holdout_min_validation_samples": 4, "independent_holdout_min_lead_days": 10.0}',
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--bundle",
            str(bundle),
            "--output-root",
            str(tmp_path / "eval"),
            "--thresholds",
            str(thresholds),
            "--allow-partial",
        ],
        check=True,
    )
    threshold_report = json.loads((tmp_path / "eval" / "threshold_report.json").read_text(encoding="utf-8"))
    assert threshold_report["passed"] is True


def test_benchmark_independent_holdout_gates_reject_future_refresh(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    bundle = tmp_path / "leaky_bundle"
    bundle.mkdir()
    report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
    diagnostics = report["dynamics"]["numerical_diagnostics"]
    diagnostics.update(
        {
            "prediction_mode": "independent_holdout_forecast",
            "forecast_protocol": "future_holdout_single_arc",
            "state_refresh_count": 1,
            "validation_sample_count": 4,
            "forecast_lead_time_days": 10.0,
            "future_object_state_use": "state_refresh_and_validation",
            "object_state_reference_rows_available_to_integrator": 4,
            "forecast_origin_leq_cutoff": False,
        }
    )
    (bundle / "report.json").write_text(json.dumps(report), encoding="utf-8")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(
        '{"independent_holdout_min_validation_samples": 4, "independent_holdout_min_lead_days": 10.0}',
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--bundle",
            str(bundle),
            "--output-root",
            str(tmp_path / "eval"),
            "--thresholds",
            str(thresholds),
            "--allow-partial",
        ],
        check=False,
    )
    assert result.returncode == 2
    threshold_report = json.loads((tmp_path / "eval" / "threshold_report.json").read_text(encoding="utf-8"))
    failed = [check["check"] for check in threshold_report["checks"] if check["passed"] is False]
    assert "independent_no_future_refresh" in failed
    assert "independent_future_state_use" in failed


def test_benchmark_tier_b_and_tier_c_gates_accept_fixture(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(
        json.dumps(
            {
                "independent_holdout_min_validation_samples": 4,
                "independent_holdout_min_lead_days": 10.0,
                "tier_c_min_astrometry_observations": 6,
                "tier_c_min_astrometry_arc_days": 1.0,
                "tier_c_min_astrometry_stations": 2,
                "tier_c_astrometry_fit_rms_arcsec_max": 2.0,
                "tier_c_min_holdout_observations": 2,
                "tier_c_required_observer_geometry_model": "fixture_topocentric",
                "tier_c_od_covariance_width90_km_max": 1000.0,
            }
        ),
        encoding="utf-8",
    )
    bundles: list[Path] = []
    for name, diagnostics_patch in {
        "tier_b": {
            "prediction_mode": "tier_b_horizons_pre_cutoff_forecast",
            "forecast_tier": "B",
            "forecast_protocol": "pre_cutoff_horizons_state_forecast",
            "initial_state_source": "pre_cutoff_horizons_state",
            "state_refresh_count": 0,
            "validation_sample_count": 4,
            "forecast_lead_time_days": 10.0,
            "future_object_state_use": "validation_only",
            "object_state_reference_rows_available_to_integrator": 1,
            "forecast_origin_leq_cutoff": True,
        },
        "tier_c": {
            "prediction_mode": "tier_c_astrometry_pre_cutoff_forecast",
            "forecast_tier": "C",
            "forecast_protocol": "pre_cutoff_astrometry_fit_forecast",
            "initial_state_source": "pre_cutoff_astrometry_fit",
            "state_refresh_count": 0,
            "validation_sample_count": 4,
            "forecast_lead_time_days": 10.0,
            "future_object_state_use": "validation_only",
            "object_state_reference_rows_available_to_integrator": 1,
            "forecast_origin_leq_cutoff": True,
            "astrometry_observation_count": 8,
            "astrometry_fit_retained_count": 8,
            "astrometry_fit_holdout_count": 2,
            "astrometry_station_count": 2,
            "astrometry_selection_gate_status": "accepted",
            "astrometry_selection_selected_station_count": 2,
            "astrometry_selection_selected_catalog_count": 1,
            "astrometry_arc_days": 2.0,
            "astrometry_fit_rms_arcsec": 0.5,
            "astrometry_fit_holdout_rms_arcsec": 0.5,
            "astrometry_fit_raw_rms_arcsec": 0.5,
            "astrometry_fit_raw_holdout_rms_arcsec": 0.5,
            "astrometry_fit_debiased_rms_arcsec": 0.5,
            "astrometry_fit_debiased_holdout_rms_arcsec": 0.5,
            "astrometry_debias_status": "not-needed-no-supported-groups",
            "astrometry_force_parameter_gate_status": "not_applicable-fixed_model",
            "astrometry_preforecast_gate_status": "accepted",
            "tier_c_forecast_trust_status": "accepted",
            "tier_c_forecast_rmse_gate_status": "accepted",
            "astrometry_fit_initial_guess_source": "observation_only_range_grid_multistart",
            "astrometry_fit_force_model": "same_nbody_force_model_as_forecast",
            "astrometry_fit_exact_polish_status": "accepted",
            "astrometry_fit_integrator_consistency_status": "accepted",
            "astrometry_uses_horizons_seed": False,
            "astrometry_observer_geometry_models": ["fixture_topocentric"],
            "astrometry_covariance_calibration_status": "heldout_residual_inflated",
            "astrometry_state_covariance_transition_status": "stm_variational_state_transition_to_cutoff",
            "astrometry_branch_ambiguity_status": "accepted",
            "astrometry_branch_accepted_count": 2,
            "astrometry_branch_cutoff_position_spread_km": 100.0,
            "astrometry_branch_cutoff_velocity_spread_m_s": 0.01,
            "od_covariance_forecast_status": "ok",
            "od_covariance_width90_km_median_validation": 10.0,
            "sensitivity_sweep_count": 2,
            "sensitivity_rmse_relative_drift": 0.01,
            "sensitivity_cad_anchor_rmse_relative_drift": 0.01,
        },
    }.items():
        bundle = tmp_path / name
        bundle.mkdir()
        report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
        report["dynamics"]["numerical_diagnostics"].update(diagnostics_patch)
        (bundle / "report.json").write_text(json.dumps(report), encoding="utf-8")
        bundles.append(bundle)

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--output-root",
            str(tmp_path / "eval"),
            "--thresholds",
            str(thresholds),
            "--allow-partial",
            *sum((["--bundle", str(bundle)] for bundle in bundles), []),
        ],
        check=True,
    )
    threshold_report = json.loads((tmp_path / "eval" / "threshold_report.json").read_text(encoding="utf-8"))
    assert threshold_report["passed"] is True
    checks = {check["check"] for check in threshold_report["checks"]}
    assert "tier_b_initial_state_source" in checks
    assert "tier_c_astrometry_fit_rms_arcsec" in checks
    assert "tier_c_branch_ambiguity_status" in checks


def test_benchmark_tier_c_rejects_branch_ambiguity(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    bundle = tmp_path / "tier_c_branch_ambiguous"
    bundle.mkdir()
    report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
    report["dynamics"]["numerical_diagnostics"].update(
        {
            "prediction_mode": "tier_c_astrometry_pre_cutoff_forecast",
            "forecast_tier": "C",
            "forecast_protocol": "pre_cutoff_astrometry_fit_forecast",
            "initial_state_source": "pre_cutoff_astrometry_fit",
            "state_refresh_count": 0,
            "validation_sample_count": 4,
            "forecast_lead_time_days": 10.0,
            "future_object_state_use": "validation_only",
            "object_state_reference_rows_available_to_integrator": 1,
            "forecast_origin_leq_cutoff": True,
            "astrometry_observation_count": 8,
            "astrometry_fit_retained_count": 8,
            "astrometry_fit_holdout_count": 2,
            "astrometry_station_count": 2,
            "astrometry_arc_days": 2.0,
            "astrometry_fit_rms_arcsec": 0.5,
            "astrometry_fit_holdout_rms_arcsec": 0.5,
            "astrometry_preforecast_gate_status": "rejected",
            "tier_c_forecast_trust_status": "accepted",
            "tier_c_forecast_rmse_gate_status": "accepted",
            "astrometry_fit_initial_guess_source": "observation_only_range_grid_multistart",
            "astrometry_uses_horizons_seed": False,
            "astrometry_observer_geometry_models": ["spice_itrf93_to_j2000_ecliptic"],
            "astrometry_covariance_calibration_status": "heldout_residual_inflated",
            "astrometry_branch_ambiguity_status": "rejected",
            "astrometry_branch_accepted_count": 2,
            "astrometry_branch_cutoff_position_spread_km": 900_000.0,
            "astrometry_branch_cutoff_velocity_spread_m_s": 9.0,
            "od_covariance_forecast_status": "ok",
            "od_covariance_width90_km_median_validation": 10.0,
            "sensitivity_sweep_count": 2,
            "sensitivity_rmse_relative_drift": 0.01,
            "sensitivity_cad_anchor_rmse_relative_drift": 0.01,
        }
    )
    (bundle / "report.json").write_text(json.dumps(report), encoding="utf-8")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(
        json.dumps(
            {
                "independent_holdout_min_validation_samples": 4,
                "independent_holdout_min_lead_days": 10.0,
                "tier_c_min_astrometry_observations": 6,
                "tier_c_min_astrometry_arc_days": 1.0,
                "tier_c_required_observer_geometry_model": "spice_itrf93_to_j2000_ecliptic",
                "tier_c_od_covariance_width90_km_max": 1000.0,
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--bundle",
            str(bundle),
            "--output-root",
            str(tmp_path / "eval"),
            "--thresholds",
            str(thresholds),
            "--allow-partial",
        ],
        check=False,
    )
    assert result.returncode == 2
    threshold_report = json.loads((tmp_path / "eval" / "threshold_report.json").read_text(encoding="utf-8"))
    failed = {check["check"] for check in threshold_report["checks"] if check["passed"] is False}
    assert "tier_c_branch_ambiguity_status" in failed
    assert "tier_c_branch_position_spread" in failed
    assert "tier_c_branch_velocity_spread" in failed
    assert "range-branch ambiguity" in threshold_report["rows"][0]["trust_claim"]


def test_benchmark_runtime_guard_writes_failure_report(tmp_path: Path) -> None:
    row = {
        "target_label": "apophis",
        "target": "99942",
        "profile": "tier_c_astrometry_holdout_730d",
        "prediction_mode": "tier_c_astrometry_pre_cutoff_forecast",
        "forecast_tier": "C",
        "state_refresh_days": 0.0,
        "validation_holdout_days": 730.0,
        "output_dir": str(tmp_path / "apophis" / "tier_c_astrometry_holdout_730d"),
        "command": [sys.executable, "-c", "import time; time.sleep(99)"],
    }
    report_path = bench.write_runtime_failure_report(
        row,
        failure_kind="timeout",
        message="fixture timeout",
        returncode=None,
        elapsed_seconds=1.25,
        timeout_seconds=1,
    )
    assert report_path.exists()
    rows = bench.collect_report_rows(tmp_path, [report_path.parent])
    checks, passed = bench.evaluate_thresholds(rows, bench.BenchmarkThresholds(), allow_partial=True)
    failed = {check["check"] for check in checks if check["passed"] is False}
    assert passed is False
    assert "benchmark_runtime_status" in failed
    assert "tier_c_preforecast_gate_status" in failed


def test_benchmark_tier_b_rejects_future_origin_leak(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    bundle = tmp_path / "tier_b_leak"
    bundle.mkdir()
    report = json.loads((FIXTURE_BUNDLE / "report.json").read_text(encoding="utf-8"))
    report["dynamics"]["numerical_diagnostics"].update(
        {
            "prediction_mode": "tier_b_horizons_pre_cutoff_forecast",
            "forecast_tier": "B",
            "forecast_protocol": "pre_cutoff_horizons_state_forecast",
            "initial_state_source": "pre_cutoff_horizons_state",
            "state_refresh_count": 0,
            "validation_sample_count": 4,
            "forecast_lead_time_days": 10.0,
            "future_object_state_use": "validation_only",
            "object_state_reference_rows_available_to_integrator": 1,
            "forecast_origin_leq_cutoff": False,
        }
    )
    (bundle / "report.json").write_text(json.dumps(report), encoding="utf-8")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(
        '{"independent_holdout_min_validation_samples": 4, "independent_holdout_min_lead_days": 10.0}',
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--evaluate",
            "--bundle",
            str(bundle),
            "--output-root",
            str(tmp_path / "eval"),
            "--thresholds",
            str(thresholds),
            "--allow-partial",
        ],
        check=False,
    )
    assert result.returncode == 2
    threshold_report = json.loads((tmp_path / "eval" / "threshold_report.json").read_text(encoding="utf-8"))
    failed = [check["check"] for check in threshold_report["checks"] if check["passed"] is False]
    assert "tier_b_origin_not_after_cutoff" in failed


def test_benchmark_manifest_adds_tier_c_when_astrometry_exists(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "tools" / "benchmark_neos.py"
    astrometry_root = tmp_path / "astrometry"
    astrometry_root.mkdir()
    (astrometry_root / "apophis.csv").write_text(
        "date_tdb,ra_deg,dec_deg,observer_x_au,observer_y_au,observer_z_au\n"
        "2025-12-15T00:00:00Z,1,2,0,0,0\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--output-root",
            str(tmp_path / "bench"),
            "--astrometry-root",
            str(astrometry_root),
            "--include-tier-c",
        ],
        check=True,
    )
    manifest = json.loads((tmp_path / "bench" / "benchmark_manifest.json").read_text(encoding="utf-8"))
    tier_c_rows = [row for row in manifest if row["forecast_tier"] == "C"]
    assert len(tier_c_rows) >= 3
    assert {row["target_label"] for row in tier_c_rows} == {"apophis"}
    assert all(row["astrometry_csv"].endswith("apophis.csv") for row in tier_c_rows)
    assert tier_c_rows[0]["date_min"] == "2025-06-15"
    assert all(row["force_model_role"] == "standard_nbody_baseline_no_hypothesis_cascade" for row in tier_c_rows)
    command = tier_c_rows[0]["command"]
    assert command[command.index("--astrometry-start-date") + 1] == "2025-06-18"
    assert command[command.index("--cascade-vector-weights") + 1] == "0,0,0"
