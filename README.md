# ASTEROID-NEO

ASTEROID-NEO is an experimental, GPL-licensed numerical study code for near-Earth-object close-approach analysis. The current implementation focuses on 99942 Apophis by default, but the command line accepts any small-body designation that is resolvable by the JPL Small-Body Database and Horizons services.

The code is deliberately framed as a challenger research model. It does not replace JPL Horizons, CNEOS Close Approach Data, Sentry, or any operational orbit-determination pipeline. Its scientific role is to start from authoritative online state data, propagate a transparent force model, overlay the supplied NEO Hypothesis diagnostics, and compare the resulting trajectory against untouched JPL/CAD anchors.

## License

This repository is distributed under the GNU General Public License. See [LICENSE](LICENSE).

## Main Files

The canonical implementation is:

```text
asteroid_neo.py
```

The historical script names remain as thin compatibility entry points:

```text
astro.py
Clude_gen-V5.py
```

The default supported prediction path is the dynamics-first numerical branch enabled by `--dynamics`. It uses no supervised CAD-trained residual correction in the active predictor flow.

## Quick Start

Create and activate a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the internal formula and parser sanity checks:

```bash
python Clude_gen-V5.py --self-test
```

Run the fixture regression suite:

```bash
python -m pytest
```

Core dependencies are pinned in `requirements.txt` for reproducible local
runs. The scientific path uses `numpy`, `scipy`, `astropy`, `matplotlib`, and
`spiceypy`; the immersive viewer uses `PySide6`. TensorFlow is not installed by
the core environment. Legacy ML experiments use `requirements-legacy-ml.txt`
inside a separate CPython 3.12 virtual environment so a native ML dependency
failure cannot crash the forecast or viewer process.

Run the default Apophis diagnostic without the numerical propagator:

```bash
python Clude_gen-V5.py --target 99942 --date-min now --date-max 2030-12-31 --dist-max 0.5
```

Run the full dynamics-first predictor:

```bash
python Clude_gen-V5.py \
  --target 99942 \
  --date-min 2026-04-27 \
  --date-max 2030-12-31 \
  --dist-max 0.5 \
  --dynamics \
  --horizons-step 1d \
  --refine-step 1h \
  --refine-window-days 5 \
  --uncertainty-samples 384 \
  --cascade-vector-weights 1,0,1 \
  --dynamics-frame barycentric \
  --nbody-bodies mercury,venus,earth,moon,mars,jupiter,saturn,uranus,neptune,ceres,pallas,vesta \
  --integrator-method DOP853 \
  --integrator-max-step-days 0.125 \
  --integrator-rtol 1e-11 \
  --integrator-atol 1e-13 \
  --phase-warp-gain 1.0 \
  --plot-dir outputs/predictor_full \
  --json outputs/predictor_full/report.json
```

Generated JSON reports and referenced CSV tables are schema-validated before
the command exits successfully. A malformed table header, empty CSV, missing
required report field, or schema drift raises a validation error instead of
silently leaving questionable artifacts behind.

Open the dense-bundle interactive viewer:

```bash
python neo_infographic_viewer.py --bundle outputs/predictor_3x_samples
```

The viewer includes a trust panel with validation RMSE, nearest CAD error, CAD
anchor RMSE, sample cadence, sample count, and accepted/rejected gate states.

Prepare sensitivity sweep commands without launching long network jobs:

```bash
python tools/sensitivity_sweep.py --dry-run
```

Include broad-residual reconstruction profiles that periodically refresh the
osculating state from Horizons. These are useful for reconstruction and force
model diagnostics, but they are not single-arc forecasts:

```bash
python tools/sensitivity_sweep.py --dry-run --include-reconstruction
```

Summarize the already-generated sample-density bundles:

```bash
python tools/sensitivity_sweep.py --summarize-existing
```

The existing `outputs/predictor_refresh30` profile uses a declared 30-day
state refresh. On the coarse 1-day/1-hour bundle it reduced broad Horizons
RMSE from roughly `428,011 km` in single-arc mode to roughly `4 km`, while the
report labels the mode as `osculating_reconstruction`.

Run the sweep when you are ready for the full Horizons-backed workload:

```bash
python tools/sensitivity_sweep.py --execute --max-runs 4
```

Plan a multi-object NEO benchmark suite with hard gates for reconstruction,
pre-cutoff forecast error, CAD anchor residuals, and sensitivity drift:

```bash
python tools/benchmark_neos.py --dry-run
```

Evaluate completed benchmark outputs against the default thresholds:

```bash
python tools/benchmark_neos.py --evaluate
```

For incremental/local checks against the existing Apophis bundles:

```bash
python tools/benchmark_neos.py --evaluate --include-local-outputs --allow-partial
```

The benchmark manifest is Apophis-only with Tier A reconstruction, Tier B
Horizons-pre-cutoff forecast, and three Tier C astrometry-pre-cutoff sensitivity
profiles. Tier C profiles are included only when a matching Apophis observation
CSV is supplied:

```bash
python tools/benchmark_neos.py --dry-run --astrometry-root data/astrometry --include-tier-c
```

Tier C CSV files are matched by target label or id, for example
`data/astrometry/apophis.csv` or `data/astrometry/99942.csv`. Required columns
are `jd_tdb` or `date_tdb`, `ra_deg`, `dec_deg`, and `observer_x_au`,
`observer_y_au`, `observer_z_au` in the selected dynamics frame. Strict runs
should also carry `observer_vx_au_d`, `observer_vy_au_d`,
`observer_vz_au_d`, `stn`, `astcat`, and per-observation uncertainty fields.
Trusted runs must explicitly provide `state_origin`, `state_frame`,
`time_scale`, `position_unit`, `velocity_unit`, and `ra_dec_frame`; legacy
files may be diagnosed with inferred defaults but cannot pass the convention
gate.
If observer velocity columns are absent, Tier C estimates them by finite
differencing the observer-position sequence. The
`--allow-partial` flag is intentionally explicit: without it, threshold
evaluation requires the configured full Apophis benchmark suite. Default Tier C
gates require at least 30 retained observations, two stations, three
apparitions with at least 80% source-apparition coverage, a 7-day minimum arc,
observation-only OD seeding, independent holdout validation, QR square-root
information covariance, SPICE observer geometry, explicit frame/time/unit
audits, branch stability, bounded nonlinear clone b-plane width, all encounter
windows, target-aware CAD availability, and non-NaN sensitivity drift. Apophis
is the only CAD-anchor-required target in the default suite.

Direct runs and `tools/benchmark_neos.py` use the same fail-closed trust contract
from `tier_c_trust.py`. Missing evidence rejects rather than becoming `n/a` or a
zero spread. Acceptance requires a converged exact solve, an analytic
variational Jacobian, at least one admissible branch, grouped holdout
validation, SPICE geometry, hashed ephemeris provenance, calibrated STM
covariance, propagator state-substitution parity, nonlinear b-plane clones,
encounter-window validation, sufficient future coverage, CAD validation, and
completed sensitivity sweeps. Generated tables are checked for schema, numeric
finiteness, epoch ordering, interval ordering, physical sign constraints, and
role consistency; the viewer validates a bundle before loading it.

Before treating Tier C failures as forecast failures, run the synthetic OD
truth harness. It generates deterministic topocentric astrometry from a known
state, fits it through the same Tier C OD loop, and reports state recovery error,
fit RMS, holdout RMS, and a residual table:

```bash
python astro.py --synthetic-od-truth-test --synthetic-od-output-dir outputs/synthetic_od_truth_test
```

The Tier C OD loop fits the state at the last retained pre-cutoff observation,
then propagates that fitted state to the declared forecast cutoff. This avoids
solving a poorly conditioned multi-year backward OD problem at every residual
evaluation. Initial states are observation-only: the seed pool combines a
range-grid initializer with N-body endpoint shooting over the latest
pre-cutoff apparition. All seed branches are then fitted on a short arc and
forward-scored with the state-only N-body model on a sparse sample spanning
every available apparition. The best candidate in each logarithmic range bin
competes for the bounded full-arc variational solve, and every
non-promoted branch is retained in the diagnostics with its screening score and
reason. Endpoint shooting itself uses a small range-diverse trial budget and a
per-propagation runtime guard so a singular trial branch cannot consume the
profile-level timeout. Dense bundles are thinned with a quality-balanced multi-apparition
selector that preserves endpoints, apparitions, stations, catalogs, and
reported quality. The benchmark no longer uses the former 58/180-day
recent-arc bottleneck; its Tier C profiles retain 160-192 representative rows
across the full supplied pre-cutoff arc.

The benchmark profile keeps range-diverse seed candidates, stages differential
correction through short-arc, multi-apparition, and full-pre-cutoff masks, performs
robust outlier rejection with rejected observations reported, writes
`table_tier_c_astrometry_residuals.csv`, and finishes with an exact
forecast-model polish using the same integrator method, max step, relative
tolerance, and absolute tolerance used by the forecast. DOP853 Tier C runs use a
variational-equation STM with analytic Newtonian, solar-1PN, and SBDB A1/A2/A3
force partials. The measurement Jacobian differentiates the same iterative
light-time and first-order aberration model used by the residual function. The
expensive exact variational polish runs once after coarse branch selection
rather than once per seed. OD covariance comes from the QR square-root
information factor and is propagated to the cutoff through the same STM.
Exact polish is accepted only after optimizer convergence and objective
non-degradation. Benchmark gates require
`astrometry_fit_exact_polish_status=accepted`,
`astrometry_fit_integrator_consistency_status=accepted`, and
`astrometry_fit_force_model=same_nbody_force_model_as_forecast`.

The astrometry weighting path reads separate ADES/MPC RA and Dec uncertainties
and correlation when present, whitens the tangent-plane residuals with that
2-by-2 covariance, and applies catalog/date/station-quality floors. The same
whitening is used by state-only and A1/A2/A3 residuals and Jacobians. A
training-only debias model can
estimate small catalog, station, and station/catalog tangent-plane offsets; the
raw and debiased residuals are both written so bias correction is visible rather
than hidden. Holdout validation removes a complete internal apparition when at
least three exist, otherwise it falls back to complete observing-night blocks.
Optical-only A1/A2/A3 trials jointly fit
the six-state vector and force parameters, retain state-force cross-covariance,
and are attempted only for arcs with enough leverage after the optical OD,
holdout, and range-branch gates pass. Residual and Jacobian evaluations share
the same state/sensitivity propagation. Trials are bounded by physical
plausibility and uncertainty checks and are applied to the forecast only when
the gate passes. Rejected force
trials remain in the diagnostics as force-model drift, not as forecast evidence.
Radar-assisted Tier C+ is deliberately separate. Supply `--radar-csv` directly
or `--radar-root` to the benchmark runner. Radar CSVs accept `jd_tdb` or
`date_tdb`, `measurement_type` (`range_km` or `range_rate_km_s`), `value`,
`sigma`, observer position/velocity columns, and `stn`. Range/range-rate
residuals and the Tier C+ decision are reported separately from optical-only
Tier C.

Tier B and Tier C benchmark trust paths use a standard-force baseline with the
hypothesis cascade/phasing disabled; the hypothesis layer remains a diagnostic,
not part of the forecast trust claim. The default Tier C profile also propagates
the best competing pre-cutoff OD branches to the forecast cutoff; if multiple
low-residual branches diverge by more than the configured position or velocity
spread limits, the preforecast gate is rejected as range-branch ambiguous before
any future Horizons/CAD validation is considered. Posterior Monte Carlo clones,
line-of-variations samples, and every surviving range branch are propagated
nonlinearly through the 2029 encounter. Benchmark execution has a per-profile
runtime guard; a timeout writes a failure `report.json` so threshold evaluation
fails explicitly instead of hanging.

Real Tier C input CSVs can be prepared from public MPC astrometry and MPC
observatory-code geometry:

```bash
python tools/fetch_mpc_astrometry.py \
  --target 99942 \
  --cutoff-date 2021-05-22 \
  --output data/astrometry/apophis.csv \
  --max-observations 256 \
  --overall-timeout-seconds 900 \
  --request-retries 4 \
  --obscode-cache data/mpc_obscode_cache.json
```

`--max-observations` is a balanced multi-apparition cap, not a latest-N slice;
use `0` to retain every usable row. The helper uses the MPC Observations API for
ADES optical astrometry, the MPC
Observatory Codes API for fixed-site parallax constants, and JPL Horizons Earth
vectors to write observer positions and velocities in the selected dynamics
frame. For stricter station geometry, use `--observer-geometry spice` with
explicit `--spice-kernel` paths; this requires pinned `spiceypy` plus suitable
SPK/PCK/LSK/FK kernels and fails closed if the kernels are unavailable. Fetches
have an overall deadline, bounded exponential-backoff retries, persistent
observatory-code caching, atomic output replacement, and a structured
`astrometry_fetch_failure.json`. A failed refresh never silently substitutes an
older bundle. Successful SPICE acquisition writes an atomic
`apophis.provenance.json`, records every kernel path/size/SHA-256, and stamps
the aggregate kernel-set fingerprint onto every observation row; missing or
mixed fingerprints reject the observer-geometry trust gate.
For Tier C runs, choose `--date-min` early enough to cover the pre-cutoff
astrometry arc so the same planetary perturber vectors are available during the
orbit-determination fit and the forward forecast.

For fast OD tuning runs that should still write schema-validated JSON and CSV
artifacts without spending time on figures, use:

```bash
python astro.py --dynamics --forecast-tier C --no-dynamics-plots ...
```

## Online Data Sources

The code retrieves authoritative input data at runtime:

| Source | Purpose |
|---|---|
| JPL SBDB API | Object identity, orbit elements, physical parameters, covariance, model parameters |
| JPL CAD API | Close-approach anchor table used only for validation overlays |
| JPL Sentry API | Risk-list status reporting |
| JPL Horizons API | Asteroid, Earth, Sun, planet, and Moon vectors for propagation and validation |

No object-specific close-approach values are hardcoded. Physical constants are taken from `astropy` and `scipy` where available, with documented IAU/CODATA fallback constants.

## Scientific Scope

The predictor combines four layers:

1. Authoritative online object state retrieval.
2. Standard NEO classification and close-approach reporting.
3. NEO Hypothesis diagnostics from the supplied hypothesis document.
4. Numerical propagation with barycentric N-body perturbations and optional hypothesis-driven cascade perturbation.

The CAD table is not used as a training label in the active dynamics branch. CAD appears only after propagation as a validation reference.

## Mathematical Background

### NEO Classification

The object group is derived from semimajor axis $a$, perihelion distance $q$, and aphelion distance $Q$:

```text
ATE: a < 1 au and Q > 0.983 au
APO: a >= 1 au and q <= 1.017 au
AMO: 1.017 au < q <= 1.3 au
IEO: Q < 0.983 au
```

The potentially hazardous asteroid rule is evaluated with the usual geometric proxy:

```math
\mathrm{PHA} \approx \left(\mathrm{NEO}\right) \land \left(H \le 22\right) \land \left(\mathrm{MOID} \le 0.05\,\mathrm{au}\right)
```

### PDF Gamma

The hypothesis gamma is not $GM/c^2$. It is a dimensionless ratio selected from the NEO Hypothesis gamma table. For the Apophis Aten, low-inclination case, the implemented rule is:

```math
\gamma =
\frac{g_\mathrm{Mercury} + g_\mathrm{Venus} + g_\mathrm{Earth} + g_\mathrm{Moon}}
     {g_\mathrm{Sun}}
```

where the $g$ values are the surface-gravity values transcribed from the supplied PDF.

### Orbital Tilt Parameter

The hypothesis parameter previously labelled in this repository as `v/c` was a
misread. It is the orbital tilt parameter, implemented as the SBDB orbital
inclination converted to radians:

```math
\nu_\mathrm{tilt} = i_\mathrm{rad}
```

The selected speed $U$ remains a separate physical speed term in the extracted
diagnostic equations. It is not divided by the speed of light for this
parameter.

### Hypothesis Diagnostic Terms

The code preserves the PDF-style diagnostic family as a separated layer. Representative terms include:

```math
J_{\odot,\mathrm{crit}} =
\frac{N\,\Delta T\,e\,f\,\gamma\,U}{\left(1 + \nu_\mathrm{tilt}\right)^2}
```

```math
T_\mathrm{norm} =
\frac{N\,\gamma\,e\,f}{\nu_\mathrm{tilt}\,U}
```

```math
T_\mathrm{cause} =
\frac{\gamma\,e\,f\,\nu_\mathrm{tilt}\,U}{J_{\odot,\mathrm{crit}}}
```

```math
A_\mathrm{cause}^{-1} =
\frac{\gamma\,e\,f\,U}{J_{\odot,\mathrm{crit}}\,\nu_\mathrm{tilt}}
```

```math
\Delta_\mathrm{slip} =
\frac{N\,\gamma\,e\,f\,\nu_\mathrm{tilt}}{U}
```

```math
\Phi_\mathrm{NEO} =
\frac{U\,\nu_\mathrm{tilt}\,\Delta T\,e}{\gamma}
```

The implementation reports range-preserved values over the PDF $N$ bands rather than collapsing every diagnostic into a single unqualified scalar.

### GI/OI Cascade

The code evaluates a GI/OI-style cascade diagnostic using the same PDF gamma. A compact representation of the cascade family is:

```math
\mathrm{OI}_k =
4\,J_\odot^2\,\gamma^2\,U^{k+1}
```

The cascade terms are not declared as accepted celestial mechanics. They are treated as hypothesis-driven diagnostics and, when `--dynamics` is enabled, as an optional perturbation experiment.

### Dynamics State

The numerical state is:

```math
\mathbf{y}(t) =
\begin{bmatrix}
\mathbf{r}(t) \\
\mathbf{v}(t)
\end{bmatrix}
```

with position in au and velocity in au/day.

The integrated equation is:

```math
\frac{d\mathbf{y}}{dt} =
\begin{bmatrix}
\mathbf{v} \\
\mathbf{a}_\mathrm{total}
\end{bmatrix}
```

### Barycentric N-body Gravity

In barycentric mode, the direct perturbing-body acceleration is:

```math
\mathbf{a}_\mathrm{Nbody}
=
\sum_i \mu_i
\frac{\mathbf{r}_i - \mathbf{r}}
     {\lVert \mathbf{r}_i - \mathbf{r} \rVert^3}
```

where each $\mathbf{r}_i$ is retrieved from JPL Horizons.

### Solar Relativistic Correction

The optional solar 1PN correction is applied relative to the Sun:

```math
\mathbf{a}_\mathrm{1PN}
=
\frac{\mu_\odot}{c^2 r^3}
\left[
\left(4\frac{\mu_\odot}{r} - v^2\right)\mathbf{r}
+ 4(\mathbf{r}\cdot\mathbf{v})\mathbf{v}
\right]
```

The code converts this into au/day units internally.

### Standard Non-gravitational A1/A2/A3

When SBDB model parameters are available, radial, transverse, and normal non-gravitational terms are applied as:

```math
\mathbf{a}_\mathrm{NG}
=
g(r)\left(A_1\,\hat{\mathbf{r}} + A_2\,\hat{\mathbf{t}} + A_3\,\hat{\mathbf{n}}\right)
```

where $\hat{\mathbf{r}}$ is the radial unit vector, $\hat{\mathbf{t}}$ is the
along-track unit vector, and $\hat{\mathbf{n}}$ is the orbit-normal unit vector.
The radial law $g(r)$ uses the SBDB `ALN`, `NK`, `NM`, `NN`, and `R0` model
parameters when present; the Apophis model reduces to the published inverse-square
form. The report records those parameters and does not silently apply one radial
law to every object.

### Cascade Force Direction

The cascade direction uses user-selectable velocity, radial, and orbital-normal weights:

```math
\hat{\mathbf{d}} =
\frac{
w_v\hat{\mathbf{v}} +
w_r\hat{\mathbf{r}} +
w_n\hat{\mathbf{n}}
}
{
\left\lVert
w_v\hat{\mathbf{v}} +
w_r\hat{\mathbf{r}} +
w_n\hat{\mathbf{n}}
\right\rVert
}
```

The default is:

```math
(w_v,w_r,w_n)=(1,0,1)
```

so the perturbation combines along-velocity and orbital-normal structure.

### Cascade Acceleration

The cascade acceleration is:

```math
\mathbf{a}_\mathrm{cascade}
=
a_c\,\hat{\mathbf{d}}
```

By default, $a_c$ is source-backed by the SBDB A1/A2/A3 acceleration norm. A user can override it with `--cascade-accel-au-d2`, but the recommended mode is to let the code derive it from online SBDB parameters.

### Neo/Gravity Phasing

The phasing term is implemented differently by integrator:

| Integrator | Phasing treatment |
|---|---|
| `RK4` | bounded position warp during the step |
| `DOP853` | continuous acceleration modulation |

The adaptive DOP853 path now applies:

```math
\mathbf{a}_\mathrm{phase}
=
g_\phi \, s_\phi \, \mathbf{a}_\mathrm{cascade}
```

where $g_\phi$ is `--phase-warp-gain` and $s_\phi$ is a bounded scalar derived from the NEO phasing and gravity-phasing diagnostics.

### Total Active Acceleration

For the supported predictor branch:

```math
\mathbf{a}_\mathrm{total}
=
\mathbf{a}_\mathrm{Nbody}
+ \mathbf{a}_\mathrm{1PN}
+ \mathbf{a}_\mathrm{NG}
+ \mathbf{a}_\mathrm{cascade}
+ \mathbf{a}_\mathrm{phase}
```

Terms can be disabled for sensitivity testing, but the full model is the recommended scientific run.

## Forecast Tiers

The dynamics runner separates three trust tiers:

```text
Tier A: Reconstruction
Uses future Horizons state refreshes.
Purpose: interpolation/integration consistency.
Trust claim: not forecast evidence.

Tier B: Horizons pre-cutoff forecast
Starts at a declared cutoff from a pre-cutoff Horizons-derived state only.
Purpose: propagation and force-model forecast testing.
Trust claim: independent-style forecast.

Tier C: Astrometry-only pre-cutoff forecast
Starts at a declared cutoff from a topocentric angular orbit-determination fit
to a pre-cutoff astrometry CSV. Each trial state is propagated through the same
N-body force model used for the forecast, compared against observer-centered
RA/Dec with an iterative light-time correction, and weighted from ADES/MPC
uncertainty fields with conservative catalog/date/station-quality floors. The optimizer seed is
generated from pre-cutoff astrometry only via topocentric range-grid candidates
and staged N-body endpoint-shooting candidates; Horizons asteroid vectors are
not used as an OD seed.
Observer velocity is used for first-order aberration, DOP853 fits can use
analytic STM-composed force/light-time/aberration partials, and covariance is
inflated from a held-out apparition, or grouped observing nights when fewer than
three apparitions are available. Residuals are
reported raw and debiased by observation and summarized by station/catalog/date
role before any forecast trust claim is accepted.
Purpose: closest supported protocol to independent forecasting.
Trust claim: strongest available in this repository, but still not a replacement
for professional orbit determination.

Tier C+: Radar-assisted pre-cutoff forecast
Starts from the optical Tier C solution and adds pre-cutoff range/range-rate
constraints. It is reported and benchmarked separately; a Tier C+ result is not
used to make the optical-only Tier C claim look stronger.
```

The PDF-derived hypothesis quantities and Tier C answer different questions.
PDF formulas and furnished values are reproduced as hypothesis diagnostics;
Tier C neither refits nor overwrites them. Tier C is an independent
astrometry-only regression and future-state validation protocol for the
broader dynamical prediction claim. A Tier C rejection therefore limits that
broader forecast claim; it does not degrade or invalidate faithful reproduction
of the original PDF calculations.

Examples:

```bash
python astro.py --dynamics --forecast-tier A --state-refresh-days 30
python astro.py --dynamics --forecast-tier B --validation-start-date 2028-01-01
python astro.py --dynamics --forecast-tier C --validation-start-date 2028-01-01 --astrometry-csv data/astrometry/apophis.csv
python astro.py --dynamics --forecast-tier C --validation-start-date 2028-01-01 --astrometry-csv data/astrometry/apophis.csv --radar-csv data/radar/apophis.csv
```

This distinction matters. A reconstruction can look very close to Horizons
because it is periodically reset to Horizons. Tier B and Tier C are the stricter
forecast tests, and reconstruction metrics are reported separately from
forecast trust.

For Tier B and Tier C, the runner now selects the last object-state sample at or
before the declared cutoff as the propagation origin. Benchmark gates reject any
run whose origin falls after the cutoff or whose integrator can see more than
one asteroid state row. Future asteroid vectors may appear only as validation
labels.

## Implementation Map

### Data Containers

| Name | Purpose |
|---|---|
| `SourceRecord` | Captures API provenance |
| `OrbitElements` | Stores parsed SBDB orbital elements |
| `PhysicalParameters` | Stores diameter, absolute magnitude, MOID, NEO/PHA flags |
| `CloseApproach` | Stores CAD close-approach rows |
| `SentryStatus` | Stores JPL Sentry status |
| `NEOObject` | Combines SBDB, CAD, Sentry, and source records |
| `HypothesisTerms` | Stores gamma, orbital tilt, Seq/Traj diagnostics, GI/OI terms |
| `DynamicalPropagationReport` | Stores predictor metrics, plots, tables, caveats |
| `AnalysisReport` | Top-level report object serialized to JSON |

### Online Retrieval

| Subroutine | Annotation |
|---|---|
| `_http_json` | Shared JSON fetcher with API provenance and error reporting |
| `fetch_sbdb` | Retrieves SBDB orbit, physical, covariance, and model-parameter data |
| `fetch_cad` | Retrieves CNEOS close-approach anchors |
| `fetch_sentry` | Retrieves Sentry risk-list state |
| `_horizons_command` | Formats small-body and major-body Horizons commands correctly |
| `fetch_horizons_vectors` | Retrieves vector ephemerides from Horizons |
| `_merge_horizons_vectors` | Merges base and refined vector grids without duplicate epochs |
| `_refinement_center_jds` | Finds close-approach refinement centers from the coarse distance grid |
| `_refine_horizons_near_minima` | Requests high-cadence asteroid vectors around minima |

### Parsing and Object Construction

| Subroutine | Annotation |
|---|---|
| `parse_sbdb` | Converts SBDB JSON into typed orbit and physical records |
| `parse_cad` | Converts CAD rows into typed close-approach objects |
| `parse_sentry` | Converts Sentry JSON into a typed status object |
| `load_neo` | Builds the complete `NEOObject` from all online sources |
| `build_standard_assessment` | Creates the standard NASA/JPL-facing assessment |
| `analyze` | Runs the non-dynamics analysis pipeline |

### Hypothesis Diagnostics

| Subroutine | Annotation |
|---|---|
| `classify_neo_group` | Computes Aten/Apollo/Amor/IEO group |
| `gamma_from_pdf` | Selects the dimensionless PDF gamma rule |
| `calc_jsuncrit` | Computes the PDF-style solar critical diagnostic |
| `calc_time_norm` | Computes the normalized time diagnostic |
| `calc_time_cause` | Computes the time-causality diagnostic |
| `calc_acceleration_cause_inverse` | Computes the inverse acceleration-cause diagnostic |
| `calc_trajectory_slip` | Computes the trajectory-slip diagnostic |
| `calc_trajectory_precession` | Computes the trajectory-precession diagnostic |
| `calc_neo_phasing` | Computes the Neo phasing diagnostic |
| `calc_gravity_neo_phasing` | Computes the gravity phasing diagnostic |
| `calc_bound_factor` | Computes the bound-factor diagnostic |
| `calc_time_slip` | Computes the time-slip diagnostic |
| `calc_lapse_factor` | Computes the lapse-factor diagnostic |
| `_oi_cascade` | Builds the GI/OI cascade sequence |
| `evaluate_hypothesis` | Evaluates and labels all hypothesis diagnostics |

### Numerical Propagation

| Subroutine | Annotation |
|---|---|
| `_parse_vector_weights` | Parses cascade direction weights |
| `_interp_vector` | Interpolates vector ephemerides on the propagation grid |
| `_cascade_direction` | Builds the normalized velocity/radial/normal cascade direction |
| `_cascade_acceleration_au_d2` | Converts cascade strength and direction into acceleration |
| `_phase_warp_displacement_au` | Applies the bounded RK4 position warp |
| `_phase_modulated_acceleration_au_d2` | Applies continuous phasing acceleration for DOP853 |
| `_solar_relativistic_correction_au_d2` | Computes the solar 1PN acceleration |
| `_standard_nongrav_acceleration_au_d2` | Computes SBDB A1/A2/A3 radial-transverse-normal acceleration |
| `_fetch_planetary_perturbers` | Retrieves base and refined Sun/planet/Moon ephemerides |
| `_fetch_earth_position_for_frame` | Retrieves Earth vectors for distance validation |
| `_integrate_cascade_dynamics` | Runs RK4 or DOP853 propagation |
| `run_dynamical_propagation` | Orchestrates the full predictor branch |

### Numerical Utility Routines

| Subroutine | Annotation |
|---|---|
| `_safe_log10_abs` | Computes protected logarithms for wide-range diagnostics |
| `_finite_array` | Converts iterables to finite numerical arrays with fallback handling |
| `_parse_step_days` | Converts Horizons-style step strings into day units |
| `_local_poly_predict_log_distance` | Legacy local polynomial predictor for log-distance experiments |
| `_local_poly_predict_value` | Legacy local polynomial scalar predictor |
| `_estimate_local_curve_minimum` | Estimates a local minimum from sampled range curves |
| `_solve_state_taylor_minimum` | Solves a Taylor-state close-approach minimum estimate |
| `_fit_local_state_osculating_center` | Builds a two-sided local osculating-state fit around an encounter center |
| `_encounter_center_objective` | Scores encounter timing and offset candidates |
| `_build_time_block_partitions` | Creates chronological partitions for leakage-resistant validation experiments |
| `_build_purged_time_splits` | Builds purged chronological train/calibration/validation splits |
| `_r2_score_np` | Computes a NumPy R-squared metric |
| `_median_absolute_error_np` | Computes a NumPy median absolute error metric |
| `_bootstrap_metric_band` | Estimates bootstrap uncertainty bands for scalar metrics |
| `_coverage_by_distance_regime` | Summarizes coverage behavior by distance regime |

### Legacy ML Research Utilities

The active command-line predictor does not expose a supervised ML switch. The source file still contains legacy TensorFlow and feature-engineering routines from earlier research iterations so that old experiments remain auditable. They are not part of the default validated predictor path.

| Subroutine | Annotation |
|---|---|
| `MLSurrogateReport` | Legacy report container for old ML/DL surrogate runs |
| `_tensorflow_available_version` | Checks TensorFlow availability for legacy experiments |
| `_TensorFlowTabularRegressor` | Legacy Keras tabular regressor wrapper |
| `_tensorflow_kernel_ridge_distance_km` | Legacy TensorFlow kernel-ridge distance reconstructor |
| `_tensorflow_encounter_reconstruction` | Legacy continuous-time encounter reconstruction helper |
| `_select_primary_tensorflow_model` | Legacy model-selection helper |
| `_build_local_refinement_design` | Builds encounter-centered legacy feature matrices |
| `_select_local_refinement_model` | Selects legacy local refinement candidates |
| `_build_anchor_validation_rows` | Builds anchor comparison rows used by older synthesis tables |
| `_write_anchor_tables` | Writes anchor-validation tables |
| `_write_publication_tables` | Writes legacy manuscript tables |
| `_write_tensorflow_gate_tables` | Writes legacy TensorFlow gate diagnostics |
| `_ml_figure_caption_library` | Stores legacy ML figure-caption metadata |
| `_build_ml_feature_matrix` | Builds the legacy feature matrix from orbital and hypothesis terms |
| `_write_ml_plots` | Writes legacy ML/DL plots |
| `run_ml_surrogate` | Legacy supervised surrogate entry point retained for auditability, not wired into current CLI |

### Uncertainty and Tables

| Subroutine | Annotation |
|---|---|
| `_sbdb_covariance_nominal_map` | Maps SBDB covariance labels to nominal orbital values |
| `_covariance_clone_matrix` | Samples covariance clones for uncertainty propagation |
| `_propagate_covariance_elements_to_position_au` | Propagates sampled orbital elements to positions |
| `_hypothesis_cascade_clone_score` | Scores clone sensitivity under GI/OI cascade diagnostics |
| `_write_uncertainty_propagation` | Writes covariance and cascade uncertainty tables/plots |
| `_write_dynamics_tables` | Writes propagated time-series and anchor-validation CSVs |
| `_write_dynamics_plots` | Writes distance, residual, and 3D trajectory figures |
| `_write_figure_captions` | Writes manuscript-style figure captions |

### Command-line and Reporting

| Subroutine | Annotation |
|---|---|
| `print_report` | Prints the human-readable terminal report |
| `_json_default` | Serializes dataclasses and paths to JSON |
| `default_date_max` | Supplies default CAD horizon |
| `run_self_tests` | Runs non-network internal sanity tests |
| `parse_args` | Defines the command-line interface |
| `main` | Executes the pipeline and writes JSON if requested |

## Outputs

The dynamics run writes:

| Output | Purpose |
|---|---|
| `report.json` | Machine-readable full report |
| `table_dynamical_integrator_timeseries.csv` | Propagated distance time series |
| `table_dynamical_integrator_anchor_validation.csv` | CAD anchor comparison |
| `table_tier_c_astrometry_residuals.csv` | Tier C retained, held-out, and rejected astrometry residual diagnostics |
| `table_tier_c_od_covariance_forecast.csv` | Tier C state-covariance forecast envelope |
| `table_tier_c_state_substitution_diagnostics.csv` | Horizons-cutoff-state versus fitted-state propagation localization at 0/1/7/30/90/365 days |
| `table_tier_c_force_model_parity.csv` | Per-component acceleration comparison at the forecast cutoff |
| `table_tier_c_encounter_validation.csv` | Separate incoming, closest-approach, outgoing, and long-post-encounter gates |
| `table_tier_c_clone_bplane.csv` | Nonlinear Monte Carlo, line-of-variations, and range-branch b-plane coordinates |
| `table_tier_c_radar_residuals.csv` | Separate Tier C+ range/range-rate residuals |
| `table_covariance_gi_oi_cascade_uncertainty.csv` | Covariance and cascade uncertainty summary |
| `fig_dynamical_integrator_distance.*` | Distance curve against Horizons |
| `fig_dynamical_integrator_residuals.*` | Residual diagnostics |
| `fig_dynamical_integrator_residual_structure.*` | Raw residual, linear trend, and detrended residual curvature |
| `fig_dynamical_integrator_close_approach_zoom.*` | Close-approach distance and residual zoom in lunar-distance units |
| `fig_gravitational_potential_gi_oi_comparison.*` | Standard gravitational potential compared with GI/OI effective potential contribution |
| `fig_gravitational_potential_close_approach.*` | Close-approach zoom of standard and GI/OI effective potential terms |
| `fig_dynamical_integrator_3d_trajectory.*` | 3D trajectory view |
| `fig_public_close_approach_timeline.*` | Public-facing CAD encounter timeline in lunar distances |
| `fig_public_close_approach_dashboard.*` | Four-panel encounter explainer with distance, range rate, geometry, and residuals |
| `fig_public_solar_system_context.*` | Ecliptic Sun-Earth-NEO context map for outreach and society talks |
| `fig_public_force_budget.*` | Acceleration-scale comparison for the active force terms |
| `fig_public_hypothesis_diagnostics.*` | Plain-language view of hypothesis diagnostic magnitudes along the arc |
| `fig_covariance_gi_oi_cascade_anchor_bands.*` | Anchor uncertainty bands |
| `fig_covariance_gi_oi_cascade_diagnostics.*` | GI/OI uncertainty diagnostics |
| `dynamical_integrator_captions.md` | Publication-style captions |
| `covariance_uncertainty_captions.md` | Uncertainty-plot captions |

Figures are saved in PNG, SVG, and PDF form for both inspection and manuscript workflows.

## Current Validation Snapshot

Important: runs generated before the orbital-tilt correction used the wrong
interpretation for the hypothesis scalar formerly labelled `v/c`. Those reports
must not be cited for hypothesis diagnostics, GI/OI cascade terms, phasing
terms, or any run where the hypothesis perturbation was enabled. Regenerate
outputs with the corrected code before making a scientific claim.

A full Apophis run on 2026-04-29 with barycentric N-body propagation, DOP853, 1-day Horizons cadence, 1-hour close-approach refinement, and no osculating refreshes produced:

| Metric | Value |
|---|---:|
| Prediction mode | `single_arc_predictor` |
| Samples | 2630 |
| Horizons validation MAE | 172,799 km |
| Horizons validation RMSE | 428,051 km |
| CAD anchor MAE | 9,306 km |
| CAD anchor RMSE | 17,838 km |
| 2029 CAD miss | 1,461 km |
| Integrated minimum error vs sampled Horizons minimum | 177 km |

These values are run-dependent because Horizons and SBDB are queried live. They should be reported as reproducibility notes, not as immutable constants.

### Tier C Gate Status

The last pre-mitigation smoke result is archived evidence only. It used 36 rows
from a 506-row source bundle and failed with roughly 66 million km global RMSE
and 2.3 million km CAD error. It does not evaluate the current long-arc
multi-apparition selector, convention audit, square-root information solve,
state-substitution matrix, clone b-plane, encounter decomposition, or Tier C+
radar path.

The current implementation must therefore be treated as **unvalidated until a
fresh full Apophis Tier C sensitivity suite is completed**. A successful unit
or synthetic OD recovery test establishes code consistency, not empirical
forecast trust. The benchmark report is the authority: every optical OD,
holdout, branch, covariance, propagation, CAD, b-plane, encounter, and
sensitivity gate must pass simultaneously before the trust status may become
`accepted`.

## Scientific Limitations

This code is not an operational orbit-determination system. Tier B starts from a
pre-cutoff Horizons state and therefore depends on an authoritative upstream
solution. Tier C removes the Horizons asteroid-state seed and fits from
pre-cutoff astrometry only, but its current Apophis OD/forecast gates still fail
and it should be treated as an experimental independent-style protocol, not a
validated prediction product.

The NEO Hypothesis terms are experimental diagnostics from the supplied hypothesis document. They are not accepted replacements for standard perturbation modeling, astrometric weighting, or covariance estimation.

CAD anchors are used for validation overlays only in the active predictor branch. They should not be interpreted as training labels or proof of independent operational accuracy.

The benchmark suite is intentionally Apophis-only; adding another object should
be treated as a deliberate research expansion rather than part of the default
robustness claim.

Recommended scientific practice:

1. Run the diagnostic report first without `--dynamics`.
2. Confirm SBDB orbit condition, covariance availability, NEO group, and Sentry status.
3. Run `--dynamics` with conservative tolerances.
4. Compare CAD anchors only after propagation.
5. Report the predictor mode, force model, step sizes, refinement window, and all caveats.

## Reproducibility Notes

Network access is required. The code depends on public JPL services at runtime.

If macOS or Python certificate handling blocks HTTPS calls, install `certifi` and run:

```bash
SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')" \
python Clude_gen-V5.py --self-test
```

Then use the same `SSL_CERT_FILE` prefix for network runs.

## Repository Hygiene

Generated outputs belong in `outputs/` and are ignored by Git. Commit source code, documentation, and reproducibility metadata. Avoid committing generated plots, API caches, virtual environments, or local notebook checkpoints.

## Citation and Use

When using this repository in a paper or appendix, cite:

1. JPL SBDB for orbit and physical inputs.
2. JPL CAD for close-approach validation anchors.
3. JPL Horizons for vector ephemerides.
4. This GPL repository for the experimental dynamics-first NEO Hypothesis implementation.

Always state that the model is a research challenger and not an operational replacement for NASA/JPL products.
