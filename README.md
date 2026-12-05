# Zero-position observation and return-to-centre control for hand-wheel-free steer-by-wire

Code and results for the manuscript. Every number reported in the paper is
produced by one script in `code/`, written to one JSON file in `results/`, and
re-checked against the committed copy by `run_all.py`. Nothing is computed by
hand and nothing is transcribed by hand.

## Layout

```
run_all.py        runs every script and compares the outputs with results/
code/             62 files: the plant, the observers, the verification scripts,
                  the experiment drivers, the seventeen figure scripts, and the
                  helpers and layout modules they share
results/          28 JSON files, one per script -- the committed numbers
data/             third-party datasets, not tracked (see data/README.md)
figures/          written by the figure scripts, not tracked: they belong to the
                  manuscript
```

`paths.py` resolves everything from the location of the file it lives in, so the
package runs from any directory and on any machine. There are no absolute paths
anywhere in `code/`.

## Quick start

```bash
python -m pip install -r requirements.txt

python run_all.py                 # everything; needs the datasets in data/external
python run_all.py --sim-only      # simulated experiments only, ~10 min
python run_all.py --sim-only --only verify_dither   # a single script
```

`run_all.py` deletes each output before running its script, runs it as a
separate process, then compares the fresh JSON with the copy that was in
`results/` when the run started. A disagreement is printed field by field rather
than being silently overwritten. Running the check overwrites `results/`;
`git checkout -- results` puts the committed copies back.

The simulated group needs nothing beyond numpy, scipy and matplotlib. The
external group needs the three third-party deposits described in
[`data/README.md`](data/README.md); without them those five scripts are reported
as skipped, not as passed.

## What each script establishes

| Script | Output | Question it answers |
|:--|:--|:--|
| `verify_standard_maneuvers` | `verify_standard_maneuvers.json` | does the 7-DOF plant reproduce the standard handling manoeuvres (FMVSS 126 sine dwell, ISO 3888-2 double lane change) it was built to reproduce |
| `mvp_zero_observer` | `mvp_zero_observer.json` | can a steering zero position be observed at all in a system that has no steering wheel |
| `verify_observer_v2` | `verify_observer_v2.json` | the engineered observer: robustness over measurement noise, model error and excitation level |
| `verify_observer_rls` | `observer_rls_results.json` | batch against recursive observer on one identical stream, and what the recursive form costs per sample |
| `verify_zero_on_vehicle` | `verify_zero_on_vehicle.json` | does the single-axis probe survive at vehicle level |
| `verify_rtc` | `rtc_results.json` | return-to-centre law on the 7-DOF platform |
| `verify_dither` | `dither_results.json` | excitation when a full-stroke sweep is not allowed |
| `verify_calib_window` | `verify_calib_window.json` | why calibration is only possible at standstill or at very low speed |
| `verify_theorem_bounds` | `theorem_verification.json` | the structural predictions of Propositions 1-3 |
| `eso_vs_force` | `eso_vs_force.json` | regressing on measured motor effort against regressing on the ESO disturbance estimate |
| `esr3_actuator_params` | `esr3_actuator_params.json` | the two actuator constants, from the quasi-static ITEAM ESR 3 characterisation |
| `esr3_cogging` | `esr3_cogging.json` | the periodic ripple of the mean branch on a tyre-free bench |
| `validate_l2_esr3` | `esr3_rate_sweep.json` | Proposition 2 tested on a rate sweep, with the excitation measured first |
| `validate_l2` | `esr2_l2_validation.json` | the branch decomposition against the ITEAM ESR 2 rig data |
| `probe_zero_bias_comma` | `comma_zero_bias.json` | is the steering-wheel zero really 0, and does it settle to 0 at standstill, on real driving data |
| `exp_static_baselines` | `static_baselines.json` | can any resting-reading estimator survive, given five of them from naive to generous on the same stream |
| `exp_mc_zero` | `mc_zero_positions.json` | what is the distribution of the estimate over measurement realisations, not a single realisation |
| `exp_detent_recovery` | `detent_recovery.json` | why is the detent amplitude recovered at 65 % rather than at 100 % |
| `exp_joint_robust` | `joint_robustness.json` | five quantities off nominal at once, sampled by Latin hypercube rather than one at a time |
| `exp_dropout` | `dropout.json` | what dropout and what duplicated timestamps do to the estimate |
| `exp_drift` | `drift_tracking.json` | does the estimate follow a zero that creeps over a service interval |
| `exp_cost` | `cost.json` | what the batch estimator costs as a function of sample count, measured against a 200 us control step |
| `exp_recursion_cost` | `recursion_cost.json` | does the candidate bank cost three recursions or less: the ratio of three to one, measured on one stream in one process |
| `exp_ctrl_envelope` | `ctrl_envelope.json` | over what region does the return-to-centre law work, and what happens outside it |
| `exp_ff_band` | `ff_band.json` | up to what racking speed does the spectral band test stay valid |
| `exp_ff_gain` | `ff_gain.json` | does the detent feedforward help in closed loop, and at what fraction |

Modules rather than scripts: `vehicle7dof` (plant), `zero_observer` and
`zero_observer_rls` (the observer, batch and recursive), `rtc_control` (the
return-to-centre law), `mc_harness` (the Monte Carlo driver the experiment
scripts share), `parallel` (single-threaded BLAS and the worker count, imported
before numpy). Helper scripts `get_iteam`, `fetch_public_datasets` and
`fetch_comma_steering` download or inventory the third-party data; they write no
result file.

`num_audit.py` writes no result file either: it reads the stored JSON and prints
each headline number of the manuscript next to the value the data gives, so a
figure that drifted shows up as `CHECK` rather than as a memory. It is a
convenience, not part of the chain `run_all.py` verifies.

## Figures

Every figure in the article is drawn by one script in `code/`, and the script is
named after the figure: `fig07_mc.py` draws Figure 7. The scripts read nothing
but the JSON in `results/` -- and, for Figure 3, the ESR 2 deposit -- and write
`figNN_*.pdf` into `figures/`:

```bash
python code/fig07_mc.py          # one figure
for f in code/fig*.py; do echo "$f"; done   # the list, in paper order
```

Two layout modules travel with the package because four of the scripts import
them: `figlib.py` (Figures 1 and 6) and `figstyle.py` with `palette.py` (Figure
3). Figures 2, 4 and 5 fall back to `venue_style.py`, which holds the type scale
and the colour cycle. Nothing is fetched, and no figure is retouched by hand.

Two practical notes. Figure 1 simulates its own signals on first use and caches
them in `data/cache/`; the cache is an artefact, not data, and deleting it only
costs a minute. Figure 3 needs the ESR 2 deposit in `data/external/esr2_sbw/`;
without it the script stops at the first `sio.loadmat`, which is the honest
outcome, since the deposit is not redistributed here.

## Reproducibility notes

**Determinism.** Every random draw is a `numpy.random.default_rng` built from a
literal seed, so the simulated experiments repeat exactly. A run against the
committed copies reproduces every deterministic value in all 28 files; the only
fields that move are the wall-clock ones described below. `run_all.py` allows a
relative 1e-6 on floating point, because a different BLAS or interpreter is
entitled to reorder a sum.

**Figures are reproduced, not stored.** Rebuilding all seventeen on the machine
described below returns a pixel-identical picture for every one of them, both
when the figure script is run on its own and when it is run inside a fresh
clone. That is a stricter test than comparing numbers, because it also catches a
legend, a panel letter or an axis limit that moved without a number changing.

**Row order.** The sweep scripts collect through `Pool.imap`, which yields in
the order the jobs were submitted, and the jobs are built by plain nested loops.
The rows in every JSON therefore sit in a fixed order and `run_all.py` compares
them position by position. Collecting through `imap_unordered` would have made
the file record the order in which workers happened to finish, which no rerun
could be matched against.

**Line endings.** The committed JSON is stored with LF (see `.gitattributes`).
On Windows, Python writes CRLF, so `git status` will list `results/*.json` as
modified after a run even though every value is identical; `git checkout --
results` restores them. On Linux and macOS a run leaves no diff at all.

**Wall-clock fields.** `results/observer_rls_results.json` carries the per-sample
timings measured when the manuscript was written (57.6 ms for the batch
estimate step, 0.063 ms for the recursive one). Absolute timings are properties
of a machine and its load, so they are not reproducible to the digit. They are
listed in `VOLATILE_KEY` inside `run_all.py`, reported separately from the
deterministic fields, and only counted as a failure if they drift by more than
60 per cent. Everything else in that file -- the estimator outputs, the residual
verdicts -- is deterministic and is checked to 1e-6.

`results/cost.json` is the same class of measurement and is listed the same way:
its slope, intercept, R-squared and single-recursion cost are wall-clock. Fig. 17
draws them, so a fresh run will move the third digit of the per-sample cost and
the figure with it; the committed copy is the run the article reports, and
`git checkout -- results` is what puts it back after a check. The claim that
survives every run is the shape -- linear in the sample count, about
2.5 us per sample, some 200 control periods for sixteen thousand samples -- not
the absolute value.

**Environment the committed copies were produced on.** Python 3.12.13, numpy
2.4.3, scipy 1.17.1, matplotlib 3.10.9, mat73 0.65, Windows 11, AMD Ryzen 9
8945HX. Nothing in the package is GPU-dependent and nothing needs a compiler.

## Data

Three third-party deposits, none of them redistributed here. Sources, licences
and the exact directory layout the scripts expect are in
[`data/README.md`](data/README.md).

## Citation

See `CITATION.cff`.

## Licence

The code in this package is released under the MIT licence (`LICENSE`). The
third-party datasets keep their own licences: the ITEAM/Volvo deposits on Zenodo
are CC BY 4.0, and the comma.ai driving data follows the terms of its original
release. Cite them as their own READMEs ask.
