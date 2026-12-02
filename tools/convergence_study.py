"""One-factor-at-a-time Apophis reconstruction convergence study."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import benchmark_neos as bench
import asteroid_neo as neo


def mixed_stability(values, absolute_km, relative):
    import math
    if len(values) < 2 or not all(math.isfinite(v) for v in values):
        return {'passed': False, 'reason': 'missing_or_nonfinite_results'}
    delta = abs(values[-1] - values[-2])
    limit = absolute_km + relative * max(abs(values[-1]), abs(values[-2]))
    return {'passed': delta <= limit, 'finest_pair_delta_km': delta,
            'allowed_delta_km': limit, 'values_km': values,
            'successive_differences_km': [abs(b-a) for a,b in zip(values, values[1:])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = next(p for p in bench.DEFAULT_PROFILES if p.label == 'tier_a_reconstruct_30d')
    profiles = [replace(base, label='baseline'),
                replace(base, label='cadence_30m', refine_step='30m'),
                replace(base, label='cadence_15m', refine_step='15m'),
                replace(base, label='tolerance_12', integrator_rtol=1e-12, integrator_atol=1e-14),
                replace(base, label='tolerance_13', integrator_rtol=1e-13, integrator_atol=1e-15)]
    plan = {'scope': 'Tier A numerical reconstruction only',
            'rule': 'finest_pair_absolute_change <= absolute_allowance + relative_allowance * max(abs(pair))',
            'rmse_absolute_km': 1.0, 'rmse_relative': 0.15,
            'cad_absolute_km': 20.0, 'cad_relative': 0.10,
            'rationale': 'Absolute allowances are 1 percent of existing reconstruction RMSE (100 km) and CAD RMSE (2000 km) budgets; provisional engineering budgets, not physical certification.',
            'axes': {'cadence': ['baseline', 'cadence_30m', 'cadence_15m'],
                     'tolerance': ['baseline', 'tolerance_12', 'tolerance_13']},
            'jobs': []}
    for profile in profiles:
        path, cmd = bench._profile_command(bench.DEFAULT_TARGETS[0], profile, root)
        cmd.append('--no-dynamics-plots')
        plan['jobs'].append({'profile': profile.label, 'output_dir': str(path), 'command': cmd})
    neo.write_json_artifact(root/'study_plan.json', plan)
    if not args.execute:
        print(f'Wrote predeclared study plan: {root}')
        return 0
    results = {}
    for job in plan['jobs']:
        print('Running', job['profile'], flush=True)
        try:
            log = root/(job['profile']+'.log')
            with log.open('w') as stream:
                run = subprocess.run(job['command'], cwd=ROOT, stdout=stream,
                                     stderr=subprocess.STDOUT, timeout=900)
            if run.returncode:
                results[job['profile']] = {'failure': f'exit {run.returncode}', 'log': str(log)}
                continue
            p = Path(job['output_dir'])/'report.json'
            neo.validate_report_file(p)
            d = json.loads(p.read_text())['dynamics']
            results[job['profile']] = {'range_rmse_km': d['validation_rmse_km'],
                'cad_rmse_km': d['numerical_diagnostics']['cad_anchor_integrated_rmse_km'],
                'position_rmse_km': d['numerical_diagnostics']['position_rmse_km']}
        except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
            results[job['profile']] = {'failure': str(exc)}
        neo.write_json_artifact(root/'study_results.json', results)
    checks = {}
    for axis, names in plan['axes'].items():
        checks[axis] = {}
        for metric, absolute, relative in [('range_rmse_km', 1., .15), ('cad_rmse_km', 20., .10)]:
            values = [results[name].get(metric, float('nan')) for name in names]
            checks[axis][metric] = mixed_stability(values, absolute, relative)
    passed = all(c['passed'] for axis in checks.values() for c in axis.values())
    neo.write_json_artifact(root/'convergence_report.json', {'passed': passed, 'checks': checks, 'results': results, 'plan': plan})
    print(json.dumps({'passed': passed, 'checks': checks}, indent=2))
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
