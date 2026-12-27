# Phase 10 research handover readiness

## Current package status — 2026-12-27

The user-provided Phase 10 Block 2 assignment has a draft evidence-based
research package in [docs/phase10](../phase10/README.md). This does not make
the work an approved institutional submission: the canonical numbered
research-question text, report/presentation template, and formal acceptance
criteria remain absent from this repository. Seven local-only items in Person
A's evidence manifest, including the detailed physical monitoring archive,
are also absent from this checkout. See the Phase 10 reproducibility report
and results index for exact boundaries.

The four-block Phase 9 experimental workflow described below remains the
source of the results. Its limitations and historical status are retained.

## Current status — 2026-12-21

The four-block Phase 9 research package is available for handover.

New evidence includes:

- Three-seed local and physical FedAvg convergence results.
- Three physical validation-selected model checkpoints.
- Frozen test prediction accuracy for all three seeds.
- Four-client CPU, RAM, training and round timing measurements.
- Nominal model tensor payload estimates.
- Historical 2/4/8/17-client scalability analysis.
- Reproducible accuracy and hardware figures.

See [PHASE9_FINAL_HANDOVER.md](PHASE9_FINAL_HANDOVER.md) for the
consolidated deliverable index and conclusions.

### Remaining limitations and external requirements

- Formal Phase 10 Steps 49 and 50 remain undefined in the repository.
  Obtain the approved supervisor specification before starting them.
- Historical initialization digest discrepancies remain documented.
- Historical baseline training budgets and scalability populations
  are not fully controlled.
- Complete end-to-end network communication costs remain unmeasured.
- Historical two-client comparable timing and checkpoint evidence
  are unavailable.
- The latest-checkpoint early-stopping metadata limitation remains
  documented in the Block 3 handover.

No additional experiment is planned within the agreed four-block
scope. Further work depends on formal project acceptance criteria.

## Historical readiness assessment

The following original assessment predates Blocks 1-4. Its references
to one-seed training and unexecuted physical monitoring have been
superseded for the new campaign. Historical limitations remain valid
for the original archived experiments.

---

## Formal requirements status

No Phase 10 definition or Steps 49/50 acceptance criteria were found in the
repository. Do not infer their scope from this outline. Obtain the approved
project plan or supervisor specification before labeling Phase 10 started or
complete.

## Available research evidence

- Forecasting task, feature order, scaling, and chronological split:
  `docs/phase4/`, `docs/phase5/`, `docs/data_reports/step21_temporal_split.csv`.
- Phase 6 centralized/local-only configs, metrics, histories, predictions,
  and local checkpoints: `results/phase6/` (local and Git-ignored).
- Phase 8 physical experiment configs, client/round logs, and 4/8/17
  FedAvg checkpoints: `docs/phase8/step44/`.
- Phase 9 prediction archive and prior evaluation figures:
  `docs/phase9/forecasting/`.
- Unified experiment rows, pooled and per-building accuracy metrics,
  historical hardware timings, and reproducible figures:
  `results/phase9/` (generated, Git-ignored).
- Reproduction command and supported optional plotting dependency:
  `python -m scripts.phase9.build_phase9_package` and
  `requirements-phase9.txt`.

## Verified conclusions suitable for discussion

1. On the shared four-building 45-day-per-building test set, persistence
   achieved pooled MAE/RMSE 53.583/80.126 kWh/day, below the centralized CNN
   (142.569/181.910), local-only CNN (163.782/202.620), and one-round FedAvg
   CNN (742.993/806.156).
2. Centralized CNN outperformed local-only CNN on each of the four buildings
   in this test period; FedAvg did not outperform the listed baselines.
3. 4/8/17-client physical FedAvg runs completed one round with no reported
   failed clients. Server-observed total round times were 9.89, 12.91, and
   20.54 seconds. Client count and training/evaluation population increase
   together, so this is not a fixed-data hardware scaling experiment.
4. The one-round result cannot establish convergence. The archived FedAvg
   predictions cluster in a narrow range and strongly underpredict the
   held-out set; the cause is not established.

## Limitations and unresolved reproducibility

- Phase 6 trained up to 100 epochs with validation-based early stopping;
  FedAvg used one local epoch and one communication round.
- Only one seed per configuration is available; there are no confidence
  intervals or between-seed estimates.
- The seed-42 initial hash is internally consistent across the archived
  4/8/17 physical runs but differs from a fresh local seed-42 initialization.
  Investigate runtime/version/platform initialization before any strict
  cross-environment reproducibility claim.
- Step 43's two-client checkpoint, per-client timing, and comparable round
  duration are missing. Step 44 numeric Flower run IDs for 4/8/17 were not
  retained.
- Historical physical CPU, RAM, exact update sizes, and per-client network
  bytes were not collected. Step 47's monitor is implemented but requires
  an approved physical execution.
- Phase 6 checkpoints reside in ignored local `results/phase6/`; archive
  these through the project's approved storage procedure if another
  workstation must regenerate predictions.
- Phase 10 Steps 49 and 50 remain undefined in the repository.

## Work required before a publication-ready claim

1. Obtain formal Step 49/50 requirements and map each requested result to an
   experiment, evidence file, and acceptance criterion.
2. Approve and execute a physical Step 47 sampling run on identified Pis;
   include representative 4/8/17-client cases only if authorized and
   feasible. Capture CPU/RAM, process and host scope, run timestamps,
   network byte-counter scope, slow-client timings, failures, and monitoring
   overhead. Do not reuse expired Step 43 TLS material.
3. Resolve or document the initial-weight hash mismatch and preserve a
   reproducible software/runtime manifest for the training environment.
4. If algorithm superiority or uncertainty claims are needed, run
   pre-specified repeated seeds with comparable data and training budgets.
   Keep that distinct from the existing descriptive results.
5. Review the unusually poor one-round FedAvg test result against the
   already archived validation/test periods and checkpoint-selection
   procedure without selecting on test results.
6. Use the existing results and figures to draft the research narrative;
   distinguish observed results from hypotheses and avoid causal claims
   about client count, hardware, or federation.

## Suggested report structure

Research objective; related work; COFACTOR dataset and provenance; Phase 4/5
preprocessing and chronological split; CNN architecture; centralized,
local-only, and FedAvg training procedures; Raspberry Pi deployment and
security; experimental design and budgets; prediction-quality results;
resource measurements; method comparison; discussion; limitations;
conclusions; reproducibility and artifact index.

This is a handover outline only, not a substitute for the missing formal
Phase 10 specification or a final research conclusion.
