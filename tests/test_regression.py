from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import asteroid_neo as neo
import neo_infographic_viewer as viewer


FIXTURE_BUNDLE = Path(__file__).parent / "fixtures" / "dense_bundle"


def test_classifier_boundaries() -> None:
    assert neo.classify_neo_group(0.922, 0.746, 1.099) == "ATE"
    assert neo.classify_neo_group(1.0, 1.017, 1.5) == "APO"
    assert neo.classify_neo_group(1.1, 1.3, 1.8) == "AMO"
    assert neo.classify_neo_group(0.8, 0.6, 0.9) == "IEO"
    assert neo.classify_neo_group(0.9, 0.7, 0.983) == "NEO_UNCLASSIFIED_BOUNDARY"
    assert neo.classify_neo_group(1.4, 1.31, 2.0) == "NON_NEO"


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
                "tier_c_astrometry_fit_rms_arcsec_max": 2.0,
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
            "astrometry_arc_days": 2.0,
            "astrometry_fit_rms_arcsec": 0.5,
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
    (astrometry_root / "apophis.csv").write_text("placeholder\n", encoding="utf-8")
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
    assert len(tier_c_rows) == 1
    assert tier_c_rows[0]["target_label"] == "apophis"
    assert tier_c_rows[0]["astrometry_csv"].endswith("apophis.csv")
