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
from tools import fetch_mpc_astrometry as fetch_mpc
from tier_c_trust import evaluate_tier_c_trust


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


def test_grouped_astrometry_holdout_separates_complete_nights() -> None:
    import numpy as np

    jd = np.asarray([2460000.6 + night + offset for night in range(7) for offset in (0.01, 0.02)], dtype=float)
    stations = np.asarray([f"S{index % 3}" for index in range(len(jd))], dtype=object)
    mask, diagnostics = neo._grouped_astrometry_holdout_mask(jd, stations, 4, 8)
    nights = np.floor(jd - 0.5).astype(int)
    heldout_nights = set(nights[mask])
    training_nights = set(nights[~mask])

    assert diagnostics["astrometry_holdout_strategy"] == "grouped_night_station_block"
    assert diagnostics["astrometry_holdout_grouping_status"] == "accepted"
    assert len(heldout_nights) >= 2
    assert heldout_nights.isdisjoint(training_nights)
    assert not bool(mask[-1])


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


def test_shared_tier_c_trust_contract_requires_every_gate() -> None:
    metrics = {
        "astrometry_preforecast_gate_status": "accepted",
        "astrometry_fit_success": True,
        "astrometry_fit_exact_polish_status": "accepted",
        "astrometry_fit_integrator_consistency_status": "accepted",
        "astrometry_fit_variational_equations_status": "accepted_analytic_force_light_time_aberration",
        "astrometry_geometry_validation_status": "accepted",
        "astrometry_observer_geometry_models": ["spice_itrf93_to_j2000_ecliptic"],
        "astrometry_observer_kernel_provenance_status": "accepted",
        "astrometry_ephemeris_consistency_status": "accepted",
        "astrometry_state_convention_status": "accepted",
        "astrometry_state_convention_metadata_status": "accepted-explicit",
        "state_convention_status": "accepted",
        "astrometry_selection_gate_status": "accepted",
        "astrometry_debias_status": "accepted",
        "astrometry_observation_count": 72,
        "astrometry_arc_days": 180.0,
        "astrometry_station_count": 12,
        "astrometry_selection_selected_apparition_count": 3,
        "astrometry_selection_apparition_coverage_fraction": 1.0,
        "astrometry_fit_rms_arcsec": 0.4,
        "astrometry_fit_holdout_count": 8,
        "astrometry_fit_holdout_rms_arcsec": 0.6,
        "astrometry_holdout_strategy": "leave_one_apparition_out",
        "astrometry_square_root_information_status": "accepted_qr_square_root_information",
        "astrometry_branch_accepted_count": 2,
        "astrometry_branch_ambiguity_status": "accepted",
        "astrometry_branch_cutoff_position_spread_km": 100.0,
        "astrometry_branch_cutoff_velocity_spread_m_s": 0.01,
        "astrometry_force_parameter_gate_status": "not_applicable-fixed_model",
        "astrometry_covariance_calibration_status": "heldout_residual_inflated",
        "astrometry_state_covariance_transition_status": "stm_variational_state_transition_to_cutoff",
        "od_covariance_forecast_status": "ok",
        "od_covariance_width90_km_median_validation": 1000.0,
        "tier_c_state_substitution_status": "accepted-propagator-parity",
        "tier_c_clone_bplane_status": "accepted",
        "tier_c_clone_bplane_xi_width90_km": 1000.0,
        "tier_c_clone_bplane_zeta_width90_km": 1000.0,
        "tier_c_encounter_validation_status": "accepted",
        "validation_sample_count": 730,
        "forecast_lead_time_days": 730.0,
        "validation_rmse_km": 1000.0,
        "cad_anchor_required": True,
        "cad_anchor_scored_count": 1,
        "cad_anchor_rmse_km": 500.0,
        "nearest_cad_error_km": 100.0,
        "sensitivity_sweep_count": 3,
        "sensitivity_rmse_relative_drift": 0.01,
        "sensitivity_cad_anchor_rmse_relative_drift": 0.01,
    }
    assert evaluate_tier_c_trust(metrics)["accepted"] is True

    excessive_bplane = dict(metrics)
    excessive_bplane["tier_c_clone_bplane_zeta_width90_km"] = 300_000.0
    bplane_rejected = evaluate_tier_c_trust(excessive_bplane)
    assert bplane_rejected["accepted"] is False
    assert "nonlinear clone b-plane propagation" in bplane_rejected["gate_failures"]

    radar_required = dict(metrics)
    radar_required["tier_c_plus_radar_required"] = True
    assert evaluate_tier_c_trust(radar_required)["accepted"] is False
    radar_required.update(
        {
            "tier_c_plus_radar_status": "accepted_radar_assisted_tier_c_plus",
            "tier_c_plus_radar_observation_count": 4,
            "tier_c_plus_radar_normalized_rms": 0.8,
        }
    )
    assert evaluate_tier_c_trust(radar_required)["accepted"] is True

    inferred_metadata = dict(metrics)
    inferred_metadata[
        "astrometry_state_convention_metadata_status"
    ] = "rejected-inferred-legacy-metadata"
    assert evaluate_tier_c_trust(inferred_metadata)["accepted"] is False

    metrics["astrometry_branch_accepted_count"] = 0
    rejected = evaluate_tier_c_trust(metrics)
    assert rejected["accepted"] is False
    assert "no admissible OD branch" in rejected["gate_failures"]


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
    assert (
        diagnostics["astrometry_selection_method"]
        == "quality_balanced_multi_apparition_temporal_station_catalog_cap"
    )
    assert diagnostics["astrometry_selection_selected_station_count"] >= 8


def test_tier_c_astrometry_selector_preserves_multi_apparition_coverage() -> None:
    import numpy as np

    jd = np.concatenate(
        [
            2453000.0 + np.arange(30, dtype=float),
            2455000.0 + np.arange(30, dtype=float),
            2459000.0 + np.arange(30, dtype=float),
        ]
    )
    count = len(jd)
    obs = {
        "jd": jd,
        "sigma_arcsec": np.linspace(0.2, 1.5, count),
        "station": np.asarray([f"S{i % 9:02d}" for i in range(count)], dtype=object),
        "astcat": np.asarray(["Gaia2" if i % 2 else "USNOB1" for i in range(count)], dtype=object),
        "obsid": np.asarray([f"obs-{i}" for i in range(count)], dtype=object),
        "observer": np.zeros((count, 3), dtype=float),
    }

    thinned, indices, diagnostics = neo._thin_pre_cutoff_astrometry(obs, 24)

    assert len(indices) == 24
    assert len(thinned["jd"]) == 24
    assert diagnostics["astrometry_selection_source_apparition_count"] == 3
    assert diagnostics["astrometry_selection_selected_apparition_count"] == 3
    assert diagnostics["astrometry_selection_apparition_coverage_fraction"] == pytest.approx(1.0)
    assert diagnostics["astrometry_selection_span_coverage_fraction"] == pytest.approx(1.0)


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


def test_tier_c_radar_parser_and_repeated_epoch_schema(tmp_path: Path) -> None:
    radar = tmp_path / "radar.csv"
    radar.write_text(
        "jd_tdb,measurement_type,value,sigma,observer_x_au,observer_y_au,observer_z_au,"
        "observer_vx_au_d,observer_vy_au_d,observer_vz_au_d,stn\n"
        "2459000.0,range_km,40000000,5,1,0,0,0,0.017,0,DSS-14\n"
        "2459000.0,range_rate_km_s,-1.25,0.001,1,0,0,0,0.017,0,DSS-14\n"
        "2459100.0,range_km,39000000,5,1,0,0,0,0.017,0,DSS-14\n",
        encoding="utf-8",
    )
    rows = neo._read_pre_cutoff_radar(radar, 2459050.0)
    assert [row["measurement_type"] for row in rows] == ["range_km", "range_rate_km_s"]
    assert rows[1]["observed_value"] == pytest.approx(-1.25)

    table = tmp_path / "table_tier_c_state_substitution_diagnostics.csv"
    table.write_text(
        "scenario,horizon_days,jd_tdb,position_error_km,velocity_error_m_s,"
        "geocentric_range_error_km,state_origin,state_frame\n"
        "horizons_cutoff_state,0,2459000.0,0,0,0,SSB,J2000_ecliptic\n"
        "tier_c_cutoff_state,0,2459000.0,10,0.1,5,SSB,J2000_ecliptic\n",
        encoding="utf-8",
    )
    neo.validate_csv_table(table)


def test_mpc_acquisition_retries_deadline_and_atomic_failure_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = tmp_path / "fixture.bsp"
    kernel.write_bytes(b"fixture-kernel")
    kernel_manifest, kernel_set_hash = fetch_mpc._kernel_manifest([kernel])
    assert kernel_manifest[0]["size_bytes"] == len(b"fixture-kernel")
    assert len(kernel_manifest[0]["sha256"]) == 64
    assert len(kernel_set_hash) == 64

    calls: list[str] = []

    def flaky_request(
        url: str,
        payload: dict[str, object],
        method: str,
        timeout_seconds: float,
    ) -> dict[str, bool]:
        calls.append(method)
        if len(calls) < 3:
            raise OSError("transient")
        return {"ok": True}

    monkeypatch.setattr(fetch_mpc, "_json_request", flaky_request)
    assert fetch_mpc._get_json(
        "https://fixture.invalid",
        {},
        retries=3,
        backoff_seconds=0.0,
    ) == {"ok": True}
    assert calls == ["GET", "GET", "GET"]

    with pytest.raises(TimeoutError, match="deadline exceeded"):
        fetch_mpc._get_json(
            "https://fixture.invalid",
            {},
            deadline_monotonic=fetch_mpc.time.monotonic() - 1.0,
            retries=1,
        )

    output = tmp_path / "astrometry.csv"
    failure = tmp_path / "failure.json"

    def fail_build(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("fixture acquisition failure")

    monkeypatch.setattr(fetch_mpc, "build_tier_c_csv", fail_build)
    result = fetch_mpc.main(
        [
            "--target",
            "99942",
            "--cutoff-date",
            "2021-05-22",
            "--output",
            str(output),
            "--failure-report",
            str(failure),
        ]
    )
    payload = json.loads(failure.read_text(encoding="utf-8"))
    assert result == 2
    assert output.exists() is False
    assert payload["partial_output_committed"] is False
    assert payload["fallback_used"] is False


def test_encounter_validation_requires_every_window(tmp_path: Path) -> None:
    import numpy as np

    encounter_jd = 2000.0
    full_jd = np.arange(encounter_jd - 365.0, encounter_jd + 61.0, 1.0)
    diagnostics: dict[str, object] = {}
    paths = neo._write_tier_c_encounter_validation(
        tmp_path,
        full_jd,
        np.zeros(len(full_jd), dtype=float),
        encounter_jd,
        diagnostics,
    )
    assert paths
    assert diagnostics["tier_c_encounter_validation_status"] == "accepted"

    sparse_diagnostics: dict[str, object] = {}
    neo._write_tier_c_encounter_validation(
        tmp_path / "sparse",
        np.arange(encounter_jd - 10.0, encounter_jd + 11.0, 1.0),
        np.zeros(21, dtype=float),
        encounter_jd,
        sparse_diagnostics,
    )
    assert sparse_diagnostics["tier_c_encounter_validation_status"] == "rejected"
    assert "pre_encounter_365_to_30d" in sparse_diagnostics[
        "tier_c_encounter_validation_failed_windows"
    ]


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
    assert diagnostics["astrometry_fit_branch_discovery_count"] >= 1
    assert diagnostics["astrometry_fit_full_arc_promoted_count"] <= 4
    assert diagnostics["astrometry_fit_full_arc_completed_count"] >= 1
    assert all(
        "promotion_reason" in row
        for row in diagnostics["astrometry_fit_branch_discovery_records"]
    )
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
    fixture_profiles = {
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
                "astrometry_selection_selected_apparition_count": 3,
                "astrometry_selection_apparition_coverage_fraction": 1.0,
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
                "astrometry_fit_success": True,
                "tier_c_forecast_trust_status": "accepted",
            "tier_c_forecast_rmse_gate_status": "accepted",
            "astrometry_fit_initial_guess_source": "observation_only_range_grid_multistart",
            "astrometry_fit_force_model": "same_nbody_force_model_as_forecast",
                "astrometry_fit_exact_polish_status": "accepted",
                "astrometry_fit_variational_equations_status": "accepted_analytic_force_light_time_aberration",
                "astrometry_fit_integrator_consistency_status": "accepted",
            "astrometry_uses_horizons_seed": False,
                "astrometry_observer_geometry_models": ["fixture_topocentric"],
                "astrometry_observer_kernel_provenance_status": "accepted",
                "astrometry_geometry_validation_status": "accepted",
                "astrometry_ephemeris_consistency_status": "accepted",
                "astrometry_state_convention_status": "accepted",
                "astrometry_state_convention_metadata_status": "accepted-explicit",
                "state_convention_status": "accepted",
                "astrometry_holdout_strategy": "leave_one_apparition_out",
                "astrometry_square_root_information_status": "accepted_qr_square_root_information",
                "astrometry_covariance_calibration_status": "heldout_residual_inflated",
            "astrometry_state_covariance_transition_status": "stm_variational_state_transition_to_cutoff",
            "astrometry_branch_ambiguity_status": "accepted",
            "astrometry_branch_accepted_count": 2,
            "astrometry_branch_cutoff_position_spread_km": 100.0,
            "astrometry_branch_cutoff_velocity_spread_m_s": 0.01,
                "od_covariance_forecast_status": "ok",
                "od_covariance_width90_km_median_validation": 10.0,
                "tier_c_state_substitution_status": "accepted-propagator-parity",
                "tier_c_clone_bplane_status": "accepted",
                "tier_c_clone_bplane_xi_width90_km": 10.0,
                "tier_c_clone_bplane_zeta_width90_km": 10.0,
                "tier_c_encounter_validation_status": "accepted",
                "cad_anchor_scored_count": 2,
            "sensitivity_sweep_count": 2,
            "sensitivity_rmse_relative_drift": 0.01,
            "sensitivity_cad_anchor_rmse_relative_drift": 0.01,
        },
    }
    fixture_profiles["tier_c_dense"] = dict(fixture_profiles["tier_c"])
    for name, diagnostics_patch in fixture_profiles.items():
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
    assert tier_c_rows[0]["date_min"] == "2025-12-12"
    assert all(row["force_model_role"] == "standard_nbody_baseline_no_hypothesis_cascade" for row in tier_c_rows)
    command = tier_c_rows[0]["command"]
    assert command[command.index("--astrometry-start-date") + 1] == "2025-12-15"
    assert command[command.index("--cascade-vector-weights") + 1] == "0,0,0"


def test_benchmark_manifest_separates_radar_tier_c_plus_sensitivity(
    tmp_path: Path,
) -> None:
    astrometry_root = tmp_path / "astrometry"
    radar_root = tmp_path / "radar"
    astrometry_root.mkdir()
    radar_root.mkdir()
    (astrometry_root / "apophis.csv").write_text(
        "jd_tdb,ra_deg,dec_deg,observer_x_au,observer_y_au,observer_z_au\n"
        "2459000,1,2,0,0,0\n",
        encoding="utf-8",
    )
    (radar_root / "apophis.csv").write_text(
        "jd_tdb,measurement_type,value,sigma,observer_x_au,observer_y_au,observer_z_au\n"
        "2459000,range_km,1000000,1,0,0,0\n",
        encoding="utf-8",
    )

    manifest = bench.build_manifest(
        tmp_path / "benchmark",
        astrometry_root=astrometry_root,
        include_tier_c=True,
        radar_root=radar_root,
    )
    radar_rows = [row for row in manifest if row["radar_csv"]]
    assert len(radar_rows) == 2
    assert {
        row["prediction_mode"]
        for row in radar_rows
    } == {"tier_c_plus_radar_pre_cutoff_forecast"}
    assert all("--radar-csv" in row["command"] for row in radar_rows)


def test_benchmark_sensitivity_drift_rejects_incomplete_numeric_sweep() -> None:
    rows = [
        {
            "target": "99942",
            "prediction_mode": "tier_c_astrometry_pre_cutoff_forecast",
            "validation_rmse_km": 100.0,
            "cad_anchor_rmse_km": 10.0,
        },
        {
            "target": "99942",
            "prediction_mode": "tier_c_astrometry_pre_cutoff_forecast",
            "validation_rmse_km": float("nan"),
            "cad_anchor_rmse_km": 11.0,
        },
    ]

    annotated = bench._annotate_sensitivity_metrics(
        rows,
        bench.BenchmarkThresholds(),
    )

    assert all(row["sensitivity_sweep_count"] == 1 for row in annotated)
    assert all(
        row["sensitivity_rmse_relative_drift"]
        == bench.MISSING_SENSITIVITY_DRIFT
        for row in annotated
    )
    assert all(
        row["sensitivity_rmse_drift_status"]
        == "missing_required_sensitivity_sweep"
        for row in annotated
    )
