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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import asteroid_neo as neo

@dataclass(frozen=True)
class BenchmarkTarget:
    label: str
    target: str
    date_min: str
    date_max: str
    dist_max: str = '0.5'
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
    prediction_mode: str = 'single_arc_predictor'
    forecast_tier: str = 'auto'
    runtime_timeout_seconds: int = 900
    cascade_vector_weights: str = '1,0,1'
    phase_warp_gain: float = 1.0
    force_model_role: str = 'hypothesis_diagnostic'

@dataclass(frozen=True)
class BenchmarkThresholds:
    min_completed_targets: int = 1
    single_arc_validation_rmse_km_max: float = 500000.0
    single_arc_nearest_cad_error_km_max: float = 5000.0
    single_arc_cad_anchor_rmse_km_max: float = 25000.0
    reconstruction_validation_rmse_km_max: float = 100.0
    reconstruction_nearest_cad_error_km_max: float = 5000.0
    reconstruction_cad_anchor_rmse_km_max: float = 2000.0
    independent_holdout_validation_rmse_km_max: float = 500000.0
    independent_holdout_nearest_cad_error_km_max: float = 5000.0
    independent_holdout_cad_anchor_rmse_km_max: float = 25000.0
    independent_holdout_min_validation_samples: int = 365
    independent_holdout_min_lead_days: float = 365.0
    independent_holdout_max_state_refresh_count: float = 0.0
    position_rmse_km_max: float = 500000.0
    velocity_rmse_km_s_max: float = 0.1
    sensitivity_rmse_relative_drift_max: float = 0.15
    sensitivity_cad_anchor_rmse_relative_drift_max: float = 0.1
DEFAULT_TARGETS = [BenchmarkTarget('apophis', '99942', '2026-04-27', '2030-12-31', require_cad_anchor=True)]
CAD_ANCHOR_REQUIRED_TARGETS = {target.target for target in DEFAULT_TARGETS if target.require_cad_anchor}
MISSING_SENSITIVITY_DRIFT = 1e+99
DEFAULT_PROFILES = [BenchmarkProfile(label='tier_a_reconstruct_30d', horizons_step='1d', refine_step='1h', refine_window_days=5.0, integrator_max_step_days=0.125, integrator_rtol=1e-11, integrator_atol=1e-13, uncertainty_samples=128, state_refresh_days=30.0, prediction_mode='tier_a_reconstruction', forecast_tier='A'), BenchmarkProfile(label='tier_b_horizons_holdout_730d', horizons_step='1d', refine_step='1h', refine_window_days=5.0, integrator_max_step_days=0.125, integrator_rtol=1e-11, integrator_atol=1e-13, uncertainty_samples=128, validation_holdout_days=730.0, prediction_mode='tier_b_horizons_pre_cutoff_forecast', forecast_tier='B', cascade_vector_weights='0,0,0', phase_warp_gain=0.0, force_model_role='standard_nbody_baseline_no_hypothesis_cascade')]

def _slug(text: str) -> str:
    return ''.join((ch.lower() if ch.isalnum() else '_' for ch in text)).strip('_')

DEFAULT_PROFILES += [replace(p, label=p.label + '_sensitivity', horizons_step='12h',
                            refine_step='15m', integrator_rtol=1e-12,
                            integrator_atol=1e-14, integrator_max_step_days=0.0625)
                     for p in list(DEFAULT_PROFILES)]

def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')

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
    if value.lower() in {'now', 'today'}:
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

def _pass_metric(value: float, limit: float) -> bool | str:
    if not _finite(value):
        return False
    return bool(value <= limit)

def _profile_command(target: BenchmarkTarget, profile: BenchmarkProfile, output_root: Path) -> tuple[Path, list[str]]:
    output_dir = output_root / _slug(target.label) / profile.label
    validation_start_date = _date_plus_days(target.date_min, profile.validation_holdout_days) if profile.validation_holdout_days > 0.0 else None
    command_date_min = target.date_min
    command = [sys.executable, str(ROOT / 'astro.py'), '--target', target.target, '--date-min', command_date_min, '--date-max', target.date_max, '--dist-max', target.dist_max, '--dynamics', '--horizons-step', profile.horizons_step, '--refine-step', profile.refine_step, '--refine-window-days', f'{profile.refine_window_days:g}', '--uncertainty-samples', str(profile.uncertainty_samples), '--cascade-vector-weights', profile.cascade_vector_weights, '--dynamics-frame', 'barycentric', '--integrator-method', 'DOP853', '--integrator-max-step-days', f'{profile.integrator_max_step_days:g}', '--integrator-rtol', f'{profile.integrator_rtol:.3g}', '--integrator-atol', f'{profile.integrator_atol:.3g}', '--phase-warp-gain', f'{profile.phase_warp_gain:g}', '--forecast-tier', profile.forecast_tier, '--plot-dir', str(output_dir), '--json', str(output_dir / 'report.json')]
    if profile.state_refresh_days > 0.0:
        command.extend(['--state-refresh-days', f'{profile.state_refresh_days:g}'])
    if validation_start_date:
        command.extend(['--validation-start-date', validation_start_date])
    return (output_dir, command)

def build_manifest(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    profiles = list(DEFAULT_PROFILES)
    for target in DEFAULT_TARGETS:
        for profile in profiles:
            output_dir, command = _profile_command(target, profile, output_root)
            validation_start_date = _date_plus_days(target.date_min, profile.validation_holdout_days) if profile.validation_holdout_days > 0.0 else ''
            rows.append({'target_label': target.label, 'target': target.target, 'cad_anchor_required': bool(target.require_cad_anchor), 'date_min': command[command.index('--date-min') + 1], 'date_max': target.date_max, 'dist_max': target.dist_max, 'profile': profile.label, 'prediction_mode': profile.prediction_mode, 'forecast_tier': profile.forecast_tier, 'state_refresh_days': profile.state_refresh_days, 'validation_holdout_days': profile.validation_holdout_days, 'validation_start_date': validation_start_date, 'runtime_timeout_seconds': int(profile.runtime_timeout_seconds), 'cascade_vector_weights': profile.cascade_vector_weights, 'phase_warp_gain': float(profile.phase_warp_gain), 'force_model_role': profile.force_model_role, 'output_dir': str(output_dir), 'command': command})
    return rows

def write_manifest(output_root: Path, rows: list[dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    neo.write_json_artifact(output_root / 'benchmark_manifest.json', rows)
    with (output_root / 'benchmark_manifest.csv').open('w', newline='', encoding='utf-8') as fh:
        fieldnames = ['target_label', 'target', 'cad_anchor_required', 'date_min', 'date_max', 'dist_max', 'profile', 'prediction_mode', 'forecast_tier', 'state_refresh_days', 'validation_holdout_days', 'validation_start_date', 'runtime_timeout_seconds', 'cascade_vector_weights', 'phase_warp_gain', 'force_model_role', 'output_dir', 'command']
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def write_runtime_failure_report(row: dict[str, Any], *, failure_kind: str, message: str, returncode: int | None, elapsed_seconds: float, timeout_seconds: int) -> Path:
    output_dir = Path(str(row['output_dir']))
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / 'report.json'
    forecast_tier = str(row.get('forecast_tier', ''))
    prediction_mode = str(row.get('prediction_mode', 'benchmark_runtime_failure'))
    diagnostics = {'prediction_mode': prediction_mode, 'forecast_tier': forecast_tier, 'forecast_protocol': str(row.get('prediction_mode', '')), 'trust_claim': 'not forecast evidence; benchmark job failed before producing a scientific report', 'benchmark_runtime_status': 'failed', 'benchmark_failure_kind': failure_kind, 'benchmark_failure_message': message, 'benchmark_returncode': returncode, 'benchmark_elapsed_seconds': float(elapsed_seconds), 'benchmark_timeout_seconds': int(timeout_seconds), 'state_refresh_count': float(row.get('state_refresh_days', 0.0) or 0.0), 'future_object_state_use': 'unknown', 'object_state_reference_rows_available_to_integrator': 0, 'forecast_origin_leq_cutoff': False, 'validation_sample_count': 0, 'forecast_lead_time_days': float(row.get('validation_holdout_days', 0.0) or 0.0), 'pre_cutoff_arc_days': float(row.get('validation_holdout_days', 0.0) or 0.0)}
    report = {'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'target': str(row.get('target', '')), 'standard': {'source': 'benchmark runtime guard'}, 'hypothesis': {}, 'object': {'fullname': str(row.get('target_label', ''))}, 'dynamics': {'enabled': True, 'method': 'Benchmark runtime guard failure report', 'n_samples': 0, 'horizons_step': '', 'integrator': '', 'validation_mae_km': None, 'validation_rmse_km': None, 'cad_validation_error_km': None, 'numerical_diagnostics': diagnostics, 'anchor_validation': [], 'figures': [], 'tables': [], 'publication_assets': [], 'caveats': ['This is a benchmark failure sentinel, not a scientific propagation result.']}}
    neo.write_json_artifact(report_path, report)
    return report_path

def load_thresholds(path: Path | None) -> BenchmarkThresholds:
    if path is None:
        return BenchmarkThresholds()
    data = json.loads(path.expanduser().read_text(encoding='utf-8'))
    valid = {field.name for field in BenchmarkThresholds.__dataclass_fields__.values()}
    unknown = sorted(set(data).difference(valid))
    if unknown:
        raise ValueError(f"unknown threshold key(s): {', '.join(unknown)}")
    return BenchmarkThresholds(**data)

def _report_row(bundle: Path) -> dict[str, Any]:
    report_path = bundle / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    dynamics = report.get('dynamics', {})
    diagnostics = dynamics.get('numerical_diagnostics', {})
    geometry_models = ''
    if isinstance(geometry_models, list):
        geometry_models_text = ','.join((str(value) for value in geometry_models))
    else:
        geometry_models_text = str(geometry_models)
    state_refresh_count = _float_or_nan(diagnostics.get('state_refresh_count', 0.0))
    mode = str(diagnostics.get('prediction_mode') or '')
    if not mode:
        mode = 'osculating_reconstruction' if state_refresh_count > 0.0 else 'single_arc_predictor'
    target = str(report.get('target', ''))
    cad_anchor_required = bool(target in CAD_ANCHOR_REQUIRED_TARGETS)
    return {'position_rmse_km': _float_or_nan(diagnostics.get('position_rmse_km')), 'velocity_rmse_km_s': _float_or_nan(diagnostics.get('velocity_rmse_km_s')), 'integrator_rtol': diagnostics.get('integrator_rtol'), 'integrator_max_step_days': diagnostics.get('integrator_substep_max_days'), 'bundle': str(bundle), 'target': target, 'object': str(report.get('object', {}).get('fullname', '')), 'prediction_mode': mode, 'n_samples': int(dynamics.get('n_samples', 0) or 0), 'horizons_step': dynamics.get('horizons_step', ''), 'state_refresh_count': state_refresh_count, 'state_refresh_segment_days': _float_or_nan(diagnostics.get('state_refresh_segment_days')), 'forecast_tier': str(diagnostics.get('forecast_tier', '')), 'forecast_tier_label': str(diagnostics.get('forecast_tier_label', '')), 'initial_state_source': str(diagnostics.get('initial_state_source', '')), 'state_estimation_method': str(diagnostics.get('state_estimation_method', '')), 'forecast_protocol': str(diagnostics.get('forecast_protocol', '')), 'validation_sample_count': _int_or_zero(diagnostics.get('validation_sample_count', dynamics.get('n_samples', 0))), 'validation_start_jd_tdb': _float_or_nan(diagnostics.get('validation_start_jd_tdb')), 'forecast_cutoff_jd_tdb': _float_or_nan(diagnostics.get('forecast_cutoff_jd_tdb')), 'initial_state_epoch_jd_tdb': _float_or_nan(diagnostics.get('initial_state_epoch_jd_tdb')), 'forecast_origin_leq_cutoff': str(diagnostics.get('forecast_origin_leq_cutoff', '')), 'forecast_origin_to_cutoff_days': _float_or_nan(diagnostics.get('forecast_origin_to_cutoff_days')), 'forecast_lead_time_days': _float_or_nan(diagnostics.get('forecast_lead_time_days')), 'pre_cutoff_arc_days': _float_or_nan(diagnostics.get('pre_cutoff_arc_days')), 'forecast_span_days': _float_or_nan(diagnostics.get('forecast_span_days')), 'future_object_state_use': str(diagnostics.get('future_object_state_use', '')), 'object_state_reference_rows_available_to_integrator': _int_or_zero(diagnostics.get('object_state_reference_rows_available_to_integrator', 0)), 'trust_claim': str(diagnostics.get('trust_claim', '')), 'state_convention_status': str(diagnostics.get('state_convention_status', '')), 'cad_anchor_required': cad_anchor_required, 'cad_anchor_count': _int_or_zero(diagnostics.get('cad_anchor_count', len(dynamics.get('anchor_validation', []) or []))), 'cad_anchor_scored_count': _int_or_zero(diagnostics.get('cad_anchor_scored_count', 0)), 'cad_anchor_gate_applicability': str(diagnostics.get('cad_anchor_gate_applicability', '')), 'sensitivity_sweep_count': _int_or_zero(diagnostics.get('sensitivity_sweep_count', 0)), 'sensitivity_rmse_drift_status': str(diagnostics.get('sensitivity_rmse_drift_status', '')), 'sensitivity_cad_anchor_drift_status': str(diagnostics.get('sensitivity_cad_anchor_drift_status', '')), 'sensitivity_rmse_relative_drift': _float_or_nan(diagnostics.get('sensitivity_rmse_relative_drift')), 'sensitivity_cad_anchor_rmse_relative_drift': _float_or_nan(diagnostics.get('sensitivity_cad_anchor_rmse_relative_drift')), 'benchmark_runtime_status': str(diagnostics.get('benchmark_runtime_status', 'completed')), 'benchmark_failure_kind': str(diagnostics.get('benchmark_failure_kind', '')), 'validation_mae_km': _float_or_nan(dynamics.get('validation_mae_km')), 'validation_rmse_km': _float_or_nan(dynamics.get('validation_rmse_km')), 'nearest_cad_error_km': _float_or_nan(dynamics.get('cad_validation_error_km')), 'cad_anchor_rmse_km': _float_or_nan(diagnostics.get('cad_anchor_integrated_rmse_km'))}

def collect_report_rows(output_root: Path, bundles: list[Path]) -> list[dict[str, Any]]:
    seen: set[Path] = set()
    paths: list[Path] = []
    for report_path in sorted(output_root.expanduser().glob('**/report.json')):
        bundle = report_path.parent.resolve()
        if bundle not in seen:
            seen.add(bundle)
            paths.append(bundle)
    for bundle in bundles:
        resolved = bundle.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)
    return [_report_row(path) for path in paths if (path / 'report.json').exists()]

def _check(scope: str, target: str, mode: str, name: str, value: Any, limit: Any, passed: bool | str) -> dict[str, Any]:
    return {'scope': scope, 'target': target, 'mode': mode, 'check': name, 'value': value, 'limit': limit, 'passed': passed}

def _pass_minimum(value: float, limit: float) -> bool | str:
    if not _finite(value):
        return False
    return bool(value >= limit)

def _row_thresholds(row: dict[str, Any], thresholds: BenchmarkThresholds) -> list[dict[str, Any]]:
    mode = str(row['prediction_mode'])
    tier = str(row.get('forecast_tier', ''))
    scope = str(row['bundle'])
    target = str(row['target'])
    checks = [_check(scope, target, mode, 'benchmark_runtime_status', row.get('benchmark_runtime_status', ''), 'completed', bool(row.get('benchmark_runtime_status', '') == 'completed'))]
    if tier == 'B':
        for key, limit in [('position_rmse_km', thresholds.position_rmse_km_max),
                           ('velocity_rmse_km_s', thresholds.velocity_rmse_km_s_max)]:
            value = _float_or_nan(row.get(key))
            checks.append(_check(scope, target, mode, key, value, limit, _pass_metric(value, limit)))
    if tier in {'B'} or mode == 'independent_holdout_forecast':
        future_state_use = str(row.get('future_object_state_use', ''))
        prefix = 'tier_b' if tier == 'B' else 'independent'
        checks.extend([_check(scope, target, mode, f'{prefix}_no_future_refresh', row['state_refresh_count'], thresholds.independent_holdout_max_state_refresh_count, _pass_metric(row['state_refresh_count'], thresholds.independent_holdout_max_state_refresh_count)), _check(scope, target, mode, f'{prefix}_future_state_use', future_state_use, 'validation_only', bool(future_state_use == 'validation_only')), _check(scope, target, mode, f'{prefix}_single_object_state_reference', row.get('object_state_reference_rows_available_to_integrator', 0), 1, bool(row.get('object_state_reference_rows_available_to_integrator', 0) == 1)), _check(scope, target, mode, f'{prefix}_origin_not_after_cutoff', row.get('forecast_origin_leq_cutoff', ''), True, bool(str(row.get('forecast_origin_leq_cutoff', '')).lower() == 'true')), _check(scope, target, mode, f'{prefix}_holdout_sample_count', row['validation_sample_count'], thresholds.independent_holdout_min_validation_samples, _pass_minimum(float(row['validation_sample_count']), float(thresholds.independent_holdout_min_validation_samples))), _check(scope, target, mode, f'{prefix}_forecast_horizon_days', row['forecast_lead_time_days'], thresholds.independent_holdout_min_lead_days, _pass_minimum(row['forecast_lead_time_days'], thresholds.independent_holdout_min_lead_days)), _check(scope, target, mode, f'{prefix}_forecast_error', row['validation_rmse_km'], thresholds.independent_holdout_validation_rmse_km_max, _pass_metric(row['validation_rmse_km'], thresholds.independent_holdout_validation_rmse_km_max)), _check(scope, target, mode, f'{prefix}_cad_anchor_residual', row['cad_anchor_rmse_km'], thresholds.independent_holdout_cad_anchor_rmse_km_max, _pass_metric(row['cad_anchor_rmse_km'], thresholds.independent_holdout_cad_anchor_rmse_km_max)), _check(scope, target, mode, f'{prefix}_nearest_cad_error', abs(row['nearest_cad_error_km']), thresholds.independent_holdout_nearest_cad_error_km_max, _pass_metric(abs(row['nearest_cad_error_km']), thresholds.independent_holdout_nearest_cad_error_km_max))])
        if tier == 'B':
            checks.append(_check(scope, target, mode, 'tier_b_initial_state_source', row.get('initial_state_source', ''), 'pre_cutoff_horizons_state', bool(row.get('initial_state_source') == 'pre_cutoff_horizons_state')))
        return checks
    if tier == 'A' or mode in {'osculating_reconstruction', 'tier_a_reconstruction'}:
        metric_checks = [('reconstruction_error', row['validation_rmse_km'], thresholds.reconstruction_validation_rmse_km_max), ('reconstruction_cad_anchor_residual', row['cad_anchor_rmse_km'], thresholds.reconstruction_cad_anchor_rmse_km_max), ('reconstruction_nearest_cad_error', abs(row['nearest_cad_error_km']), thresholds.reconstruction_nearest_cad_error_km_max)]
    else:
        metric_checks = [('single_arc_forecast_error', row['validation_rmse_km'], thresholds.single_arc_validation_rmse_km_max), ('single_arc_cad_anchor_residual', row['cad_anchor_rmse_km'], thresholds.single_arc_cad_anchor_rmse_km_max), ('single_arc_nearest_cad_error', abs(row['nearest_cad_error_km']), thresholds.single_arc_nearest_cad_error_km_max)]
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
        index.setdefault((str(row.get('target', '')), str(row.get('prediction_mode', ''))), []).append(row)
    for key, group in index.items():
        target, mode = key
        sweep_count = len(group)
        rmse_values = [float(row.get('validation_rmse_km', float('nan'))) for row in group]
        finite_rmse_count = sum((_finite(value) for value in rmse_values))
        rmse_drift = _relative_spread(rmse_values)
        finite_anchor_values = [float(row.get('cad_anchor_rmse_km', float('nan'))) for row in group if _finite(float(row.get('cad_anchor_rmse_km', float('nan'))))]
        cad_required = bool(target in CAD_ANCHOR_REQUIRED_TARGETS)
        if len(finite_anchor_values) >= 2:
            anchor_drift = _relative_spread(finite_anchor_values)
            anchor_status = 'computed'
        elif not cad_required and (not finite_anchor_values):
            anchor_drift = 0.0
            anchor_status = 'not_applicable_no_required_cad_anchors'
        else:
            anchor_drift = MISSING_SENSITIVITY_DRIFT
            anchor_status = 'missing_required_cad_sensitivity_sweep'
        rmse_status = 'computed' if finite_rmse_count >= 2 else 'missing_required_sensitivity_sweep'
        for row in group:
            row['sensitivity_rmse_relative_drift'] = rmse_drift
            row['sensitivity_rmse_drift_status'] = rmse_status
            row['sensitivity_cad_anchor_rmse_relative_drift'] = anchor_drift
            row['sensitivity_cad_anchor_drift_status'] = anchor_status
            row['sensitivity_sweep_count'] = int(finite_rmse_count)
    return annotated

def _drift_thresholds(rows: list[dict[str, Any]], thresholds: BenchmarkThresholds) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row['target']), str(row['prediction_mode'])), []).append(row)
    checks: list[dict[str, Any]] = []
    for (target, mode), group in sorted(grouped.items()):
        signatures = {(r.get('horizons_step'), r.get('integrator_rtol'),
                       r.get('integrator_max_step_days')) for r in group}
        if len(signatures) < 2:
            checks.append(_check(target, target, mode, 'distinct_sensitivity_runs', len(signatures), 2, False))
            continue
        rmse_drift = _relative_spread([row['validation_rmse_km'] for row in group])
        anchor_drift = _relative_spread([row['cad_anchor_rmse_km'] for row in group])
        checks.extend([{'scope': f'{target}:{mode}', 'target': target, 'mode': mode, 'check': 'sensitivity_rmse_relative_drift', 'value': rmse_drift, 'limit': thresholds.sensitivity_rmse_relative_drift_max, 'passed': bool(rmse_drift <= thresholds.sensitivity_rmse_relative_drift_max)}, {'scope': f'{target}:{mode}', 'target': target, 'mode': mode, 'check': 'sensitivity_cad_anchor_rmse_relative_drift', 'value': anchor_drift, 'limit': thresholds.sensitivity_cad_anchor_rmse_relative_drift_max, 'passed': bool(anchor_drift <= thresholds.sensitivity_cad_anchor_rmse_relative_drift_max)}])
    return checks

def evaluate_thresholds(rows: list[dict[str, Any]], thresholds: BenchmarkThresholds, allow_partial: bool) -> tuple[list[dict[str, Any]], bool]:
    rows[:] = _annotate_sensitivity_metrics(rows, thresholds)
    checks: list[dict[str, Any]] = []
    targets = sorted({str(row['target']) for row in rows if row.get('target')})
    if not allow_partial:
        for target in DEFAULT_TARGETS:
            available = {r.get('forecast_tier') for r in rows
                         if str(r.get('target')) == target.target
                         and r.get('benchmark_runtime_status') == 'completed'}
            checks.append(_check('benchmark_suite', target.target, 'all',
                                 'required_profiles', ','.join(sorted(available)), 'A,B',
                                 {'A', 'B'}.issubset(available)))
        passed = len(targets) >= thresholds.min_completed_targets
        checks.append({'scope': 'benchmark_suite', 'target': ','.join(targets), 'mode': 'all', 'check': 'completed_target_count', 'value': len(targets), 'limit': thresholds.min_completed_targets, 'passed': bool(passed)})
    for row in rows:
        checks.extend(_row_thresholds(row, thresholds))
    checks.extend(_drift_thresholds(rows, thresholds))
    failed = [check for check in checks if check['passed'] is False]
    return (checks, not failed)

def write_evaluation(output_root: Path, rows: list[dict[str, Any]], checks: list[dict[str, Any]], thresholds: BenchmarkThresholds) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / 'benchmark_summary.csv'
    checks_path = output_root / 'threshold_report.csv'
    json_path = output_root / 'threshold_report.json'
    md_path = output_root / 'threshold_report.md'
    if rows:
        with summary_path.open('w', newline='', encoding='utf-8') as fh:
            fieldnames = list(rows[0].keys())
            for row in rows[1:]:
                fieldnames.extend((key for key in row if key not in fieldnames))
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if checks:
        with checks_path.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(checks[0].keys()))
            writer.writeheader()
            writer.writerows(checks)
    neo.write_json_artifact(json_path, {'thresholds': asdict(thresholds), 'rows': rows, 'checks': checks, 'passed': all((check['passed'] is not False for check in checks))})
    with md_path.open('w', encoding='utf-8') as fh:
        fh.write('# NEO Benchmark Threshold Report\n\n')
        fh.write(f"Overall: {('PASS' if all((check['passed'] is not False for check in checks)) else 'FAIL')}\n\n")
        fh.write('| target | mode | check | value | limit | passed |\n')
        fh.write('| --- | --- | --- | --- | --- | --- |\n')
        for check in checks:
            fh.write(f"| {check['target']} | {check['mode']} | {check['check']} | {check['value']} | {check['limit']} | {check['passed']} |\n")
    print(f'wrote {summary_path}')
    print(f'wrote {checks_path}')
    print(f'wrote {json_path}')
    print(f'wrote {md_path}')

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Benchmark ASTEROID-NEO for Apophis with hard forecast thresholds.')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs' / 'neo_benchmarks')
    parser.add_argument('--thresholds', type=Path, help='Optional JSON file overriding benchmark thresholds.')
    parser.add_argument('--execute', action='store_true', help='Run the planned benchmark commands.')
    parser.add_argument('--resume', action='store_true', help='Skip planned runs whose report.json already exists.')
    parser.add_argument('--continue-on-error', action='store_true', help='Continue executing later benchmark runs after a command failure.')
    parser.add_argument('--dry-run', action='store_true', help='Write and print the benchmark manifest only.')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate completed benchmark report.json files.')
    parser.add_argument('--bundle', action='append', type=Path, default=[], help='Additional output bundle to evaluate.')
    parser.add_argument('--include-local-outputs', action='store_true', help='Evaluate the existing local Apophis output bundles.')
    parser.add_argument('--allow-partial', action='store_true', help='Do not fail when fewer than the configured target count is complete.')
    parser.add_argument('--no-fail', action='store_true', help='Always exit 0 after writing threshold reports.')
    parser.add_argument('--max-runs', type=int, default=0, help='Limit planned/executed benchmark runs; 0 means all.')
    parser.add_argument('--job-timeout-seconds', type=int, default=0, help='Override per-profile benchmark runtime guard; 0 uses the profile default.')
    return parser.parse_args(argv)

def main(argv: list[str] | None=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    thresholds = load_thresholds(args.thresholds)
    manifest = build_manifest(args.output_root)
    if args.max_runs > 0:
        manifest = manifest[:args.max_runs]
    if args.evaluate:
        bundles = list(args.bundle)
        if args.include_local_outputs:
            bundles.extend([ROOT / 'outputs' / 'predictor_full', ROOT / 'outputs' / 'predictor_high_samples', ROOT / 'outputs' / 'predictor_3x_samples', ROOT / 'outputs' / 'predictor_refresh30'])
        rows = collect_report_rows(args.output_root, bundles)
        checks, passed = evaluate_thresholds(rows, thresholds, allow_partial=args.allow_partial)
        write_evaluation(args.output_root, rows, checks, thresholds)
        if not rows:
            print('no completed benchmark reports found', file=sys.stderr)
            return 2 if not args.no_fail else 0
        return 0 if passed or args.no_fail else 2
    write_manifest(args.output_root, manifest)
    print(f'planned {len(manifest)} benchmark runs under {args.output_root}')
    for row in manifest:
        print(' '.join(row['command']))
    if args.dry_run or not args.execute:
        return 0
    failures: list[dict[str, Any]] = []
    for row in manifest:
        print(f"\n=== running {row['target_label']} / {row['profile']} ===")
        report_path = Path(str(row['output_dir'])) / 'report.json'
        if args.resume and report_path.exists():
            print(f'skipping existing report: {report_path}')
            continue
        timeout_seconds = int(args.job_timeout_seconds or row.get('runtime_timeout_seconds', 0) or 0)
        started = time.monotonic()
        try:
            result = subprocess.run(row['command'], cwd=ROOT, check=False, timeout=timeout_seconds if timeout_seconds > 0 else None)
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            report_path = write_runtime_failure_report(row, failure_kind='timeout', message=f'benchmark job exceeded {timeout_seconds} seconds', returncode=None, elapsed_seconds=elapsed, timeout_seconds=timeout_seconds)
            failure = {'target_label': row['target_label'], 'target': row['target'], 'profile': row['profile'], 'returncode': None, 'failure_kind': 'timeout', 'elapsed_seconds': elapsed, 'timeout_seconds': timeout_seconds, 'output_dir': row['output_dir'], 'report': str(report_path), 'command': row['command']}
            failures.append(failure)
            print(f"FAILED {row['target_label']} / {row['profile']} with timeout after {elapsed:.1f}s", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                raise subprocess.CalledProcessError(124, row['command']) from exc
            continue
        elapsed = time.monotonic() - started
        if result.returncode != 0:
            report_path = write_runtime_failure_report(row, failure_kind='nonzero-exit', message=f'benchmark command exited with return code {result.returncode}', returncode=int(result.returncode), elapsed_seconds=elapsed, timeout_seconds=timeout_seconds)
            failure = {'target_label': row['target_label'], 'target': row['target'], 'profile': row['profile'], 'returncode': int(result.returncode), 'failure_kind': 'nonzero-exit', 'elapsed_seconds': elapsed, 'timeout_seconds': timeout_seconds, 'output_dir': row['output_dir'], 'report': str(report_path), 'command': row['command']}
            failures.append(failure)
            print(f"FAILED {row['target_label']} / {row['profile']} with return code {result.returncode}", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                raise subprocess.CalledProcessError(result.returncode, row['command'])
    if failures:
        failure_path = args.output_root / 'benchmark_failures.json'
        neo.write_json_artifact(failure_path, failures)
        print(f'wrote {failure_path}', file=sys.stderr)
        return 2
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
