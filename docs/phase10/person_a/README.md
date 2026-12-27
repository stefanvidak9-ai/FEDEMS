# Phase 10 — Person A Final Handover

## 1. Completion status

Person A has completed tasks A1–A6 of the agreed
Phase 10 work division.

The hardware research contribution is ready for integration
into the final FEDEMS report.

## 2. Deliverables

| Document | Purpose |
| --- | --- |
| [Hardware report sections](hardware_report_sections.md) | Report-ready scientific contribution |
| [Hardware results](hardware_results.md) | Consolidated experimental results |
| [Research findings](hardware_research_findings.md) | Analysis, interpretation and research conclusions |
| [Hardware methodology](hardware_methodology.md) | Experimental methodology, metric definitions and figures |
| [Evidence manifest](evidence_manifest.csv) | Experiment references and SHA-256 evidence checksums |

The evidence manifest contains 39 references:
32 tracked files and 7 locally preserved evidence files.

Source repository commit:
2235bd07f70658a36721e3688238f501069a5244

## 3. Physical experiments

| Seed | Experiment ID | Flower run ID | Completed rounds |
| --- | --- | --- | --- |
| 42 | block3-b7-physical-seed42 | 8169671783916499867 | 26 |
| 43 | block3-b7-physical-seed43 | 17413790850616757619 | 27 |
| 44 | block3-b7-physical-seed44 | 16234085812309138958 | 27 |

The campaign completed 80 communication rounds across
four Raspberry Pis, with 640 monitoring CSV files
and no reported client failures.

Historical physical experiments with 2, 4, 8 and
17 clients are included as separate scalability evidence.

## 4. Main research findings

- Mean process CPU utilization: 99.82% of one logical core.
- Mean host CPU utilization: 26.29%.
- Mean training-stage process RSS: 726.845 MiB.
- Maximum sampled process RSS: 805.94 MiB.
- Mean local training time: 29.60 ms.
- Mean complete communication round: 17.01 seconds.
- Nominal model tensor payload: 7236 bytes.
- Historical deployment succeeded with up to 17 clients.
- Physical and local FedAvg achieved nearly identical
  forecasting metrics, but not bitwise-identical weights.

Federated learning is technically feasible on the tested
Raspberry Pi hardware for the investigated compact CNN
and daily heating-demand forecasting workload.

## 5. Scientific limitations

- Historical scalability experiments were single-round
  runs with expanding building populations.
- Comparable two-client round timing is unavailable.
- Historical CPU and RAM measurements are unavailable.
- Evaluation monitoring contains single snapshots.
- Network measurements cover monitored system-wide
  training windows, not complete Flower traffic.
- Exact communication latency, energy consumption,
  long-term thermal behavior and fault tolerance
  were not established.
- The physical global_latest checkpoints contain
  incorrect final-round metadata; their model weights
  were verified. Validation-selected global_best
  checkpoints were used for test evaluation.
- The historical initialization digest discrepancy
  relative to fresh local initialization remains documented.
- Original Phase 6 artifacts were restored locally,
  allowing the Phase 9 tests to pass, but remain
  outside the tracked repository.

These limitations must be retained in the final report.

## 6. Supporting Phase 9 evidence

- [Hardware evaluation](../../phase9/block4/BLOCK4_HARDWARE_EVALUATION.md)
- [Phase 9 final handover](../../phase9/PHASE9_FINAL_HANDOVER.md)
- [Hardware figures](../../phase9/block4/figures/)
- [Historical scalability evidence](../../phase8/step44/README.md)

The evidence manifest lists the original physical campaign archive at:

results/phase9/block3/physical_campaign_20261221/

That archive and six other local-only evidence items are absent from this
checkout. The tracked summaries, selected checkpoints, round logs, and the
manifest's provenance records remain available. Raw evidence is not duplicated
in this documentation package; do not claim to have independently
reprocessed the absent CSVs here.

## 7. Handover to Person B

Person B's current evidence-based report integrates the hardware contribution
in [the Phase 10 final report](../FEDEMS_FINAL_REPORT.md). The institutional
report requirements and formal acceptance remain subject to supervisor
review.

Person B is responsible for:

- Forecasting accuracy and seed variability analysis.
- Comparison of FedAvg, centralized, local-only
  and persistence methods.
- Integration of hardware and forecasting findings.
- Final scientific conclusions and future work.
- Final reproducibility documentation and presentation.

No repetition of Person A's hardware analysis or
additional main training is required for the agreed scope.

Formal project acceptance remains subject to the
approved project requirements.
