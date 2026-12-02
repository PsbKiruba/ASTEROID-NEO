# ASTEROID-NEO

Experimental Apophis trajectory analysis. `asteroid_neo.py` is the canonical
module; `astro.py` and `Clude_gen-V5.py` are compatibility entry scripts.

## Supported Workflows

- Tier A: reconstruction using declared Horizons state refreshes. This checks
  integration consistency and is not forecast evidence.
- Tier B: propagation from a pre-cutoff Horizons state, validated against future
  Horizons and CAD data. Trust requires passing forecast and sensitivity gates.
- Legacy single-arc diagnostics remain available without a declared cutoff.

The hypothesis parameter `v` denotes orbital tilt, not a speed ratio. This is
experimental research software; software tests do not establish forecast accuracy.

## Setup and Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python astro.py --self-test
python -m pytest -q
```

Dependencies are pinned. Legacy ML uses `requirements-legacy-ml.txt` separately.

## Benchmark

```bash
python tools/benchmark_neos.py --dry-run --output-root outputs/benchmark_ab
python tools/benchmark_neos.py --execute --output-root outputs/benchmark_ab
python tools/benchmark_neos.py --evaluate --output-root outputs/benchmark_ab
```

Jobs have runtime guards and structured failure reports. Use `--help` for
threshold overrides and resume options. Sensitivity runs are provided by
`tools/sensitivity_sweep.py`. Numerical runs require network source data.
Generated JSON and CSV tables are schema validated.

The benchmark includes baseline and denser/tighter A/B runs. Full-suite PASS
requires both tiers and distinct sensitivity configurations. Forecast gates
include vector position and velocity error, alongside time-weighted range
error. Forecast horizon is measured forward from initialization; pre-cutoff
source duration is reported separately.

CAD epochs use DOP853 dense-state evaluation (Hermite state interpolation for
RK4), and continuous closest-approach time/distance are separate diagnostics.
Exported `integrated_helio_*` columns are Sun-relative even when propagation
uses barycentric coordinates; report metadata records this distinction.

Forecast uncertainty coverage is currently unavailable. A/B runs withhold
bands until initial-state covariance is propagated and validated through the
forecast force model. Legacy two-body diagnostic bands are centered on their
own nominal prediction and must not be interpreted as forecast coverage.

## Reconstruction Convergence Study

```bash
python tools/convergence_study.py --execute --output-root outputs/convergence
```

This separate Tier A study saves its plan before running five jobs: a shared
baseline, two finer encounter cadences, and two tighter solver tolerances.
The max integration step, reconstruction reset period, and all other settings
remain fixed. Each axis compares its two finest results using
`absolute change <= absolute allowance + relative allowance * max(abs(pair))`.
The provisional absolute allowances are 1% of the existing reconstruction
budgets: 1 km for range RMSE and 20 km for CAD-anchor RMSE. Relative allowances
are 15% and 10%, respectively. These are numerical engineering budgets, not
physical accuracy certification. This study does not override the main
benchmark's original relative-only sensitivity gate.

## Viewer

```bash
python neo_infographic_viewer.py
python neo_infographic_viewer.py --bundle outputs/apophis_b --start-encounter
```

The viewer selects a schema-valid bundle automatically. It provides trajectory
animation, available A/B overlays, live close-approach plots, generated figures,
searchable tables and report inspection. Space controls playback, J jumps to
the encounter, and R resets the camera.

Earth/Sun positions use local DE442s kernels in the declared coordinate frame
and are checked against saved ranges. Asteroid markers are enlarged. GEO and
Earth-Moon views expose separate distance scales.

```bash
QT_QPA_PLATFORM=offscreen python neo_infographic_viewer.py \
  --bundle tests/fixtures/dense_bundle --smoke-test \
  --smoke-screenshot outputs/viewer_smoke.png
```

Preserved A/B bundles from removed experiment directories are under
`outputs/retained_ab/`. Invalid historical bundles are skipped by automatic
selection. Predictor options are documented by `python astro.py --help`.

## License

GPL; see [LICENSE](LICENSE).
