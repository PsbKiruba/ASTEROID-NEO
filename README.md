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
