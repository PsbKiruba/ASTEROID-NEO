from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import asteroid_neo as neo
import neo_infographic_viewer as viewer
from tools import benchmark_neos as bench


FIXTURE_BUNDLE = Path(__file__).parent / "fixtures" / "dense_bundle"


def test_convergence_budget_handles_small_errors_and_missing_runs():
    from tools.convergence_study import mixed_stability
    assert mixed_stability([1., .1, .01], 1., .15)['passed']
    assert not mixed_stability([100., 50., 20.], 1., .15)['passed']
    assert not mixed_stability([1., float('nan'), .01], 1., .15)['passed']


def test_time_weighting_does_not_overweight_dense_samples():
    assert neo._time_average([0, 1, 10], [0, 1, 10]) == pytest.approx(5)
    assert neo._time_average([0, 5, 10], [0, 5, 10]) == pytest.approx(5)


def test_state_interpolation_preserves_flyby_geometry():
    times = np.array([0., 1.])
    states = np.array([[-1., 1., 0., 2., 0., 0.], [1., 1., 0., 2., 0., 0.]])
    assert neo._state_range_at_epoch(times, states, np.zeros((2, 3)), .5) == pytest.approx(neo.AU_KM)


def test_suite_requires_both_profiles_and_sensitivity():
    rows = bench.collect_report_rows(Path('/nonexistent'), [FIXTURE_BUNDLE])
    checks, passed = bench.evaluate_thresholds(rows, bench.BenchmarkThresholds(), False)
    assert not passed
    assert any(c['check'] == 'required_profiles' and not c['passed'] for c in checks)
    assert any(c['check'] == 'distinct_sensitivity_runs' and not c['passed'] for c in checks)


def test_forecast_withholds_unvalidated_uncertainty(tmp_path):
    diagnostics = {'forecast_tier': 'B'}
    assert neo._write_uncertainty_propagation(tmp_path, None, None, None, None, [], 128, diagnostics) == ([], [], [])
    assert diagnostics['forecast_uncertainty_coverage_validated'] is False


def test_missing_vector_metrics_cannot_pass_forecast():
    row = bench.collect_report_rows(Path('/nonexistent'), [FIXTURE_BUNDLE])[0]
    row['forecast_tier'] = 'B'
    checks = bench._row_thresholds(row, bench.BenchmarkThresholds())
    vector_checks = [c for c in checks if c['check'] in {'position_rmse_km', 'velocity_rmse_km_s'}]
    assert len(vector_checks) == 2
    assert all(c['passed'] is False for c in vector_checks)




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
    assert math.isclose(float(math.hypot(*run.earth_fixed_au[:2])), 1.0, rel_tol=1.0e-12)
    assert run.earth_source.startswith("1 au circular Earth context")
    assert run.earth_pos_au.shape == run.pos_au.shape


def test_viewer_spice_earth_geometry_matches_de442s_fixture() -> None:
    report = {
        "dynamics": {
            "numerical_diagnostics": {
                "integrated_state_convention": {
                    "state_frame": "J2000_ecliptic",
                    "state_origin": "SSB",
                }
            }
        }
    }
    states = viewer._spice_earth_sun_states(
        np.asarray([2462240.416666667], dtype=float),
        report,
    )
    assert states is not None
    earth, sun, source = states
    assert source.startswith("SPICE DE442s")
    assert earth.shape == (1, 3)
    assert sun.shape == (1, 3)
    assert earth[0] == pytest.approx(
        [-0.916169268091995, -0.406309368100951, 0.0000608372346940705],
        abs=2.0e-12,
    )


def test_viewer_offscreen_smoke_render(tmp_path: Path) -> None:
    screenshot = tmp_path / "viewer.png"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(viewer.__file__)),
            "--bundle",
            str(FIXTURE_BUNDLE),
            "--smoke-test",
            "--smoke-screenshot",
            str(screenshot),
        ],
        cwd=Path(viewer.__file__).parent,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert screenshot.exists()
    assert screenshot.stat().st_size > 10_000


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


def test_output_schema_validation_rejects_nonfinite_and_nonmonotonic_values(tmp_path: Path) -> None:
    source = FIXTURE_BUNDLE / "table_dynamical_integrator_timeseries.csv"
    rows = source.read_text(encoding="utf-8").splitlines()
    nonfinite = tmp_path / "table_dynamical_integrator_timeseries.csv"
    fields = rows[1].split(",")
    fields[2] = "nan"
    nonfinite.write_text("\n".join([rows[0], ",".join(fields), *rows[2:]]) + "\n", encoding="utf-8")
    with pytest.raises(neo.SchemaValidationError, match="non-finite"):
        neo.validate_csv_table(nonfinite)

    duplicate = tmp_path / "duplicate" / "table_dynamical_integrator_timeseries.csv"
    duplicate.parent.mkdir()
    duplicate_rows = list(rows)
    second = duplicate_rows[2].split(",")
    second[0] = duplicate_rows[1].split(",")[0]
    duplicate_rows[2] = ",".join(second)
    duplicate.write_text("\n".join(duplicate_rows) + "\n", encoding="utf-8")
    with pytest.raises(neo.SchemaValidationError, match="strictly increasing"):
        neo.validate_csv_table(duplicate)


def test_json_artifacts_are_strict_sanitized_and_registered(tmp_path: Path) -> None:
    artifact = tmp_path / "threshold_report.json"
    artifact.write_text(
        '{"thresholds":{"rmse":NaN},"rows":[],"checks":[],"passed":false}',
        encoding="utf-8",
    )
    with pytest.raises(neo.SchemaValidationError, match="non-standard JSON constant NaN"):
        neo.validate_json_artifact(artifact)

    neo.write_json_artifact(
        artifact,
        {"thresholds": {"rmse": float("nan")}, "rows": [], "checks": [], "passed": False},
    )
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["thresholds"]["rmse"] is None

    unknown = tmp_path / "unregistered_output.json"
    unknown.write_text("{}", encoding="utf-8")
    with pytest.raises(neo.SchemaValidationError, match="no registered JSON artifact schema"):
        neo.validate_json_artifact(unknown)




def test_analytic_force_partials_match_numerical_derivatives() -> None:
    import numpy as np

    physical = neo.PhysicalParameters(
        non_grav_a1_au_d2=5.0e-13,
        non_grav_a2_au_d2=-2.9e-14,
        non_grav_a3_au_d2=1.0e-15,
        non_grav_alpha=1.0,
        non_grav_k=0.0,
        non_grav_m=2.0,
        non_grav_r0_au=1.0,
    )
    dummy = SimpleNamespace(physical=physical)
    r = np.asarray([0.92, -0.31, 0.08], dtype=float)
    v = np.asarray([0.004, 0.012, -0.001], dtype=float)
    mu = neo.GM_SUN_M3_S2 * neo.SECONDS_PER_DAY**2 / neo.AU_M**3

    def numerical_jacobian(function: object) -> tuple[np.ndarray, np.ndarray]:
        jac_r = np.zeros((3, 3), dtype=float)
        jac_v = np.zeros((3, 3), dtype=float)
        for index in range(3):
            dr = np.zeros(3, dtype=float)
            dr[index] = 1.0e-6
            jac_r[:, index] = (function(r + dr, v) - function(r - dr, v)) / (2.0e-6)  # type: ignore[operator]
            dv = np.zeros(3, dtype=float)
            dv[index] = 1.0e-8
            jac_v[:, index] = (function(r, v + dv) - function(r, v - dv)) / (2.0e-8)  # type: ignore[operator]
        return jac_r, jac_v

    gr_r, gr_v = neo._solar_relativistic_jacobian_au_d2(r, v, mu)
    num_gr_r, num_gr_v = numerical_jacobian(lambda rp, vp: neo._solar_relativistic_correction_au_d2(rp, vp, mu))
    assert gr_r == pytest.approx(num_gr_r, rel=2.0e-5, abs=1.0e-16)
    assert gr_v == pytest.approx(num_gr_v, rel=2.0e-5, abs=1.0e-16)

    ng_r, ng_v = neo._standard_nongrav_jacobian_au_d2(r, v, dummy)
    num_ng_r, num_ng_v = numerical_jacobian(lambda rp, vp: neo._standard_nongrav_acceleration_au_d2(rp, vp, dummy))
    assert ng_r == pytest.approx(num_ng_r, rel=2.0e-5, abs=1.0e-18)
    assert ng_v == pytest.approx(num_ng_v, rel=2.0e-5, abs=1.0e-18)

    parameter_partials = neo._standard_nongrav_parameter_partials_au_d2(r, v, dummy)
    parameter_names = ("non_grav_a1_au_d2", "non_grav_a2_au_d2", "non_grav_a3_au_d2")
    parameter_step = 1.0e-15
    for index, name in enumerate(parameter_names):
        nominal = float(getattr(physical, name) or 0.0)
        plus = SimpleNamespace(physical=replace(physical, **{name: nominal + parameter_step}))
        minus = SimpleNamespace(physical=replace(physical, **{name: nominal - parameter_step}))
        numerical = (
            neo._standard_nongrav_acceleration_au_d2(r, v, plus)
            - neo._standard_nongrav_acceleration_au_d2(r, v, minus)
        ) / (2.0 * parameter_step)
        assert parameter_partials[:, index] == pytest.approx(numerical, rel=1.0e-8, abs=1.0e-12)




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






def test_state_convention_audit_accepts_explicit_contract_and_rejects_mismatch() -> None:
    import numpy as np

    jd = np.asarray([2459000.0, 2459001.0], dtype=float)
    state = np.asarray(
        [
            [1.0, 0.1, 0.0, 0.0, 0.017, 0.0],
            [1.0, 0.117, 0.0, 0.0, 0.017, 0.0],
        ],
        dtype=float,
    )
    metadata = {
        "state_origin": ["SSB", "SSB"],
        "state_frame": ["J2000_ecliptic", "J2000_ecliptic"],
        "time_scale": ["TDB", "TDB"],
        "position_unit": ["au", "au"],
        "velocity_unit": ["au/day", "au/day"],
        "ra_dec_frame": ["ICRF", "ICRF"],
    }

    accepted = neo._audit_state_conventions(
        "barycentric",
        jd,
        state,
        observer_au=state[:, :3] * 0.9,
        metadata=metadata,
    )
    assert accepted["state_convention_status"] == "accepted"

    mismatched = dict(metadata)
    mismatched["state_origin"] = ["SUN", "SUN"]
    mismatched["time_scale"] = ["UTC", "UTC"]
    with pytest.raises(neo.SourceError, match="state convention audit failed"):
        neo._audit_state_conventions(
            "barycentric",
            jd,
            state,
            observer_au=state[:, :3] * 0.9,
            metadata=mismatched,
        )


def test_major_asteroid_perturbers_use_horizons_small_body_commands() -> None:
    assert neo.PLANETARY_PERTURBERS["ceres"]["command"] == "1;"
    assert neo.PLANETARY_PERTURBERS["pallas"]["command"] == "2;"
    assert neo.PLANETARY_PERTURBERS["vesta"]["command"] == "4;"
    assert neo._horizons_command("2;") == "2;"


def test_earth_j2_analytic_jacobian_matches_finite_difference() -> None:
    import numpy as np

    position = np.asarray([8.0e-5, -5.0e-5, 3.0e-5], dtype=float)
    _, analytic = neo._earth_j2_acceleration_and_jacobian_au_d2(position)
    step = 1.0e-10
    finite_difference = np.zeros((3, 3), dtype=float)
    for axis in range(3):
        offset = np.zeros(3, dtype=float)
        offset[axis] = step
        plus, _ = neo._earth_j2_acceleration_and_jacobian_au_d2(position + offset)
        minus, _ = neo._earth_j2_acceleration_and_jacobian_au_d2(position - offset)
        finite_difference[:, axis] = (plus - minus) / (2.0 * step)

    assert analytic == pytest.approx(finite_difference, rel=2.0e-7, abs=1.0e-14)


def test_earth_hyperbolic_b_vector_matches_two_body_invariants() -> None:
    import numpy as np

    periapsis_km = 40_000.0
    expected_v_infinity_km_s = 5.0
    earth_mu_km3_s2 = neo.GM_EARTH_M3_S2 / 1.0e9
    periapsis_speed_km_s = math.sqrt(
        expected_v_infinity_km_s**2
        + 2.0 * earth_mu_km3_s2 / periapsis_km
    )
    incoming, b_vector, v_infinity, eccentricity = (
        neo._earth_hyperbolic_asymptote_b_vector(
            np.asarray([periapsis_km, 0.0, 0.0]),
            np.asarray([0.0, periapsis_speed_km_s, 0.0]),
        )
    )

    expected_eccentricity = (
        1.0
        + periapsis_km * expected_v_infinity_km_s**2 / earth_mu_km3_s2
    )
    expected_b_km = (
        periapsis_km * periapsis_speed_km_s / expected_v_infinity_km_s
    )
    assert np.linalg.norm(incoming) == pytest.approx(1.0)
    assert v_infinity == pytest.approx(expected_v_infinity_km_s)
    assert eccentricity == pytest.approx(expected_eccentricity)
    assert np.linalg.norm(b_vector) == pytest.approx(expected_b_km)
    assert np.dot(incoming, b_vector) == pytest.approx(0.0, abs=1.0e-9)
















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


def test_benchmark_thresholds_pass_fixture_bundle_requires_sensitivity(tmp_path: Path) -> None:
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
        check=False,
    )
    report = json.loads((tmp_path / "threshold_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False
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


def test_benchmark_independent_holdout_gates_accept_fixture_requires_sensitivity(tmp_path: Path) -> None:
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
        check=False,
    )
    threshold_report = json.loads((tmp_path / "eval" / "threshold_report.json").read_text(encoding="utf-8"))
    assert threshold_report["passed"] is False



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






def test_benchmark_runtime_guard_writes_failure_report(tmp_path: Path) -> None:
    row = {
        "target_label": "apophis",
        "target": "99942",
        "profile": "tier_b_horizons_holdout_730d",
        "prediction_mode": "tier_b_horizons_pre_cutoff_forecast",
        "forecast_tier": "B",
        "state_refresh_days": 0.0,
        "validation_holdout_days": 730.0,
        "output_dir": str(tmp_path / "apophis" / "tier_b_horizons_holdout_730d"),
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
