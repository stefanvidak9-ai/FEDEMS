# Phase 10 — Reproducibility and validation report

**Evidence cutoff:** 2026-12-27

## 1. Work performed for this package

- Inspected Phase 4/5 data contracts, Phase 6 model documentation, Phase 9
  metrics, final local/physical FedAvg checkpoints and round logs, Person A's
  reports, evidence manifest, and hardware tables.
- Confirmed the 180-row test contract: 45 dates for each of buildings
  6479–6482, from 2022-11-07 through 2022-12-21.
- Recomputed pooled final local FedAvg test predictions from the three
  tracked local checkpoints and compared aggregate results with the tracked
  final summaries.
- Confirmed local and physical aggregate metrics agree to reported precision;
  checkpoint predictions are numerically close but not bitwise-identical.
- Verified all 32 tracked items named in the Person A manifest against the
  source commit declared by that manifest. Seven manifest items marked
  local-only are absent from this workstation.
- Added a tracked-checkpoint fallback to the Block 3 test evaluator so local
  evaluation does not require ignored `results/phase8/block1` checkpoints.
- Added a selectable output directory to the evaluator to support safe
  reproducibility runs without overwriting tracked summaries or existing
  local predictions.
- Added a script that rebuilds the final Phase 10 comparison, per-building,
  seed-variation, and convergence figures from tracked result files.

No training, hyperparameter search, or physical deployment was initiated for
this report. The package uses project data and saved experiment outputs, not
synthetic data.

## 2. Re-evaluate the final local FedAvg checkpoints

From the repository root, with the project's installed Python environment:

```powershell
python -m scripts.block3.evaluate_block3_test --output-dir results/phase10/reproduced-test
```

The evaluator reads the local checkpoints from
`docs/phase9/block3/evidence/local_runs/`, reloads the finalized Phase 5
windows, verifies feature order, seven-day window length, target/date
alignment, finite predictions, and 180 predictions per seed, then writes
three row-level prediction CSVs and pooled/per-building metrics under the
selected output directory. The output directory should be new; prediction
files are created exclusively and are not silently replaced.

The default output behavior remains available for existing Phase 9 workflows.
Use `--output-dir` for independent reruns so existing tracked/local outputs
are preserved. This evaluator covers the tracked **local** checkpoints. The
raw physical campaign archive referenced by the historical physical
evaluation command is absent from this checkout.

## 3. Rebuild final figures

```powershell
python -m scripts.phase10.create_final_figures
```

This reads only tracked Phase 9 comparison tables, per-building metrics,
three-seed metric JSON, and local/physical round histories. It does not load
the raw physical CSV archive or train a model. It creates:

- `docs/phase10/figures/four_building_prediction_metrics.png`
- `docs/phase10/figures/per_building_test_mae.png`
- `docs/phase10/figures/fedavg_seed_variability.png`
- `docs/phase10/figures/fedavg_validation_convergence.png`

## 4. Focused validation commands

Run the evaluator-specific tests and existing Phase 9 analysis/monitor tests:

```powershell
python -m pytest -q tests/test_phase9_analysis.py tests/test_phase9_pi_resource_monitor.py
```

Check Python syntax and whitespace:

```powershell
python -m compileall -q scripts/block3/evaluate_block3_test.py scripts/phase10/create_final_figures.py
git diff --check
```

The exact command results for this change are recorded in the implementation
handover response. In this checkout, the focused tests passed (14 passed),
the tracked-checkpoint re-evaluation matched all three tracked per-seed
metrics, the figure-generation command completed, and Pylance reported no
diagnostics for the two changed Python files.

## 5. Evidence checks and constraints

- The evaluator uses the tracked local checkpoint copies and shared Phase 5
  inputs; it no longer depends on ignored Block 1 checkpoint paths.
- Final local per-seed metrics are computed over the same 180 targets.
- Physical/local comparisons are numerical, not bitwise. Tiny differences
  remain between predictions from the separate physical and local checkpoints.
- The physical campaign tables/logs/checkpoints are tracked, but raw campaign
  monitoring CSVs and the archive are among the absent local-only items.
  Therefore this checkout cannot reprocess all per-sample CPU/RAM/network
  observations or independently recreate Person A's hardware aggregation.
- Phase 6's original trained checkpoints remain ignored/local-only; tracked
  historical aggregate metrics are available, but the checkpoint-dependent
  baseline prediction pipeline is not fully portable to a clean clone.
- The unchanged historical initialization digest discrepancy, early-stopping
  metadata caveat, and workload confounding in the 2/4/8/17-client study are
  documented in the final report and Phase 9 handover.
- No original formal numbered RQ source, approved final report template, or
  presentation instructions were found in the repository. These remain
  supervisor/project-owner inputs, not implementation defects.
