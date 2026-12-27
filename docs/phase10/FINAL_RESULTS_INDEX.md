# Phase 10 — Final results and evidence index

This index maps report claims to their source artifacts. `Tracked` means the
file is in the repository; `local-only` means the artifact is intentionally
ignored or absent from this checkout. Do not treat a local-only artifact as
available for another workstation to reproduce.

## Report deliverables

- [Final research report](FEDEMS_FINAL_REPORT.md)
- [Reproducibility and validation report](REPRODUCIBILITY_AND_TEST_REPORT.md)
- [Presentation outline](PRESENTATION_OUTLINE.md)
- [Regenerated figures](figures/)

## Data contract and baselines

| Evidence | Location | Status |
|---|---|---|
| Dataset metadata, source citation, and license note | [Dataset README](../../Dataset/raw/README_D1.txt) | Tracked |
| Phase 5 temporal split | [Step 21 temporal split](../data_reports/step21_temporal_split.csv) | Tracked |
| Processed seven-day windows and global scaler | `Dataset/processed/` | Tracked |
| Step 30–34 method and training definitions | [Phase 6 guide](../phase6/README.md) and linked step docs | Tracked |
| Pooled historical test metrics | [Complete forecasting metrics](../phase9/forecasting/forecasting_metrics_complete.csv) | Tracked |
| Historical per-building metrics | [Complete per-building metrics](../phase9/forecasting/per_building_metrics_complete.csv) | Tracked |
| Original Phase 6 model checkpoints | `results/phase6/` | Local-only; not included in a clean checkout |

## Final multi-seed FedAvg results

| Evidence | Location | Status |
|---|---|---|
| Local three-seed pooled and per-building metrics | [FedAvg test metrics JSON](../phase9/block3/fedavg_three_seed_test_metrics.json) | Tracked |
| Local/physical aggregate comparison | [Prediction accuracy CSV](../phase9/block3/physical_campaign_20261221/prediction_accuracy_comparison.csv) | Tracked |
| Seed-level physical results | [Physical seed summary](../phase9/block3/physical_campaign_20261221/physical_seed_summary.csv) | Tracked |
| Local checkpoints and round histories | `../phase9/block3/evidence/local_runs/` | Tracked |
| Physical selected checkpoints and round histories | `../phase9/block3/physical_campaign_20261221/evidence/` | Tracked |
| Row-level local predictions produced by prior evaluator | `results/phase9/block3/predictions/` | Local-only; regenerate with the evaluator command |

## Hardware and deployment

| Evidence | Location | Status |
|---|---|---|
| Consolidated physical hardware metrics | [Hardware metrics CSV](../phase9/block4/hardware_metrics.csv) | Tracked |
| Per-node and per-seed metrics | [Hardware by-node CSV](../phase9/block4/hardware_by_node.csv) | Tracked |
| Round timing | [Round timing CSV](../phase9/block4/round_timing_by_seed.csv) | Tracked |
| Nominal tensor and observed system-counter estimates | [Communication estimate CSV](../phase9/block4/communication_estimate.csv) | Tracked; counters are not Flower-only |
| Historical 2/4/8/17-client comparison | [Scalability metrics CSV](../phase9/block4/scalability_metrics.csv) | Tracked; not fixed-workload |
| Person A methods, findings, report contribution | [Phase 10 Person A README](person_a/README.md) | Tracked |
| Provenance manifest | [Person A evidence manifest](person_a/evidence_manifest.csv) | Tracked; 32 tracked hashes checked against its declared source commit |
| Raw physical campaign archive and seven detailed local-only items | Paths listed in the manifest | Local-only and absent from this checkout |

## Figures

- [Pooled four-building metrics](figures/four_building_prediction_metrics.png)
- [Per-building test MAE](figures/per_building_test_mae.png)
- [Three-seed test variation](figures/fedavg_seed_variability.png)
- [Local/physical validation convergence](figures/fedavg_validation_convergence.png)

Regenerate the four report figures from tracked CSV/JSON/JSONL evidence:

```powershell
python -m scripts.phase10.create_final_figures
```

This command does not train models. It reads the source files listed above
and writes only the named PNGs in `docs/phase10/figures/`.
