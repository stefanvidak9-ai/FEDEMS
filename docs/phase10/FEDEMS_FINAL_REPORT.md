# FEDEMS — Final Research Report

## Phase 10, Block 2 evidence-based draft

**Project:** Federated Learning on EMS Edge Hardware (FEDEMS)

**Evidence cutoff:** 2026-12-27

**Status:** Research-package draft; not a formally submitted or supervisor-approved report.

> **Scope note.** This report synthesizes the evidence available in the
> repository and the user-provided Phase 10 Block 2 assignment. The repository
> does not contain the canonical numbered research-question document, an
> approved institutional report template, or presentation acceptance
> requirements. The questions below are therefore explicit operational
> formulations derived from the project evidence, not quotations of official
> research questions. The results are descriptive; no new model training or
> physical experiments were performed for this report.

## Abstract

FEDEMS evaluates next-day residential space-heating forecasts and a federated
learning deployment on Raspberry Pi edge hardware. It uses the COFACTOR
Residential Dataset 1 and the finalized Phase 4/5 processing contract. For
buildings 6479–6482, the task predicts daily space-heating energy from four
features over the preceding seven complete days. The chronological held-out
period contains 45 target days per building (180 observations total).

On this test period, persistence achieved pooled MAE/RMSE of
53.583/80.126 kWh/day (R² 0.9366), outperforming the weekly seasonal-naive
baseline and all evaluated CNNs. Centralized CNN performance was
142.569/181.910 kWh/day. Three-seed FedAvg averaged 155.177/193.869 kWh/day
(R² 0.6260); local and physical results were numerically very close. FedAvg
improved on the historical local-only CNN aggregate, but remained worse than
the centralized CNN and persistence. These comparisons are not
compute-matched and do not establish a general causal advantage or disadvantage
of federation.

Person A's tracked hardware summaries report 80 successful physical rounds
across three seeds and four Raspberry Pis, with no reported client failures.
Mean training-stage process CPU was about 99.82% of one core, mean training
RSS was 726.845 MiB, and mean round duration was 17.014 s. System-wide network
counters cannot be attributed to Flower traffic; power, energy, and thermal
measurements were not collected. Raw detailed physical monitoring files are
not present in this checkout, so those summaries cannot be independently
reprocessed here.

## 1. Objectives and research questions

The available project documents establish the following investigation areas.
Because the canonical original research-question text was not found, these are
operational formulations for this report:

1. **Forecast quality:** How do persistence, weekly seasonal naive,
   centralized CNN, independent local CNNs, and FedAvg compare on the same
   frozen Phase 5 test targets?
2. **Collaboration:** Does four-client FedAvg improve the measured aggregate
   test performance relative to independent local CNN training, and how does
   it compare with centralized training?
3. **Stability:** How do selected validation checkpoints and test results vary
   across the three available FedAvg random seeds?
4. **Edge feasibility:** What CPU, memory, training-time, and round-time
   measurements were recorded during the four-Pi physical campaign, and what
   can those measurements support about deployment feasibility?
5. **Scaling evidence:** What do the historical 2/4/8/17-client runs show,
   and what limitations prevent interpreting them as controlled scaling
   experiments?

The principal hardware question in Person A's findings is whether federated
learning is practical on Raspberry Pi-based energy-management hardware. The
available evidence supports a bounded feasibility description for this
specific four-Pi workload; it does not establish production readiness,
energy efficiency, or performance under a defined real-time service-level
target.

## 2. Data and forecasting task

### 2.1 Data source and provenance

The project uses COFACTOR Residential Dataset 1, an hourly dataset from
residential buildings in the Oslo area. The repository's dataset note
attributes it to Sørensen, Lien, and Walnum and describes the related
manuscript as submitted for publication in *Data in Brief* (no year, DOI, or
final publication details are supplied there). The Phase 4/5 processed data
are the research inputs; source data are retained unchanged.

The four federated clients correspond to buildings 6479, 6480, 6481, and 6482.
The Phase 5 chronological split supplies 203 training, 59 validation, and 45
test windows per building: 812 training, 236 validation, and 180 test
observations in total. Test target dates run from 2022-11-07 through
2022-12-21.

### 2.2 Features and prediction target

Each sample has shape `[4, 7]`: four features across the seven complete days
preceding the target day.

1. `HtSpace_kWh_day` — daily space-heating energy
2. `Tout_mean_C` — daily mean outdoor temperature
3. `SolGlob_kWh_m2_day` — daily global solar radiation
4. `WindSpd_mean_m_s` — daily mean wind speed

The one-day-ahead target is `HtSpace_kWh_day` in kWh/day. The shared global
scaler is fit using training data only; validation and test values use that
same scaler. Evaluation metrics are inverse-scaled and reported in
kWh/day. Across the pooled test targets, mean heating demand is about
1,173.78 kWh/day (standard deviation 318.11 kWh/day). The experiments use the
real Phase 5 windows; synthetic fixtures exist only for software tests and
are not research results.

### 2.3 Split and test-set caveat

All methods in the four-building comparison are scored on the same 180
building/date targets. Phase 9's final FedAvg checkpoint selection is based
on validation performance, not test performance. However, test-set results
were reported in earlier project work; prior human exposure cannot be ruled
out. The test period is only 45 consecutive days per building and does not
represent a full annual or multi-climate evaluation.

## 3. Models and experimental procedure

### 3.1 Baselines

- **Persistence:** forecast the next day's heating demand using the most
  recent daily heating value (`lag1`).
- **Weekly seasonal naive:** forecast from the corresponding value seven days
  earlier (`lag7`).

### 3.2 CNN

The shared `DailyHeatingCNN` is a compact one-dimensional CNN with two
convolutional layers (16 and 32 channels), adaptive average pooling, and a
single-value output layer. Centralized training pools the four buildings'
training windows. Independent local training fits a separate model per
building without exchanging data, weights, or gradients. Phase 6 CNN training
uses Adam, normalized-target MSE, learning rate 0.001, batch size 32, a
maximum of 100 epochs, and validation-based early stopping; budgets and
selection epochs differ by historical run.

### 3.3 FedAvg

The final four-client FedAvg runs use the same four Phase 5 client partitions,
one local epoch per round, Adam learning rate 0.001, batch size 32, and a
maximum of 50 rounds. Early stopping is enabled from round 20 with patience
15. The three seeds are 42, 43, and 44; the best validation checkpoints were
selected at rounds 11, 12, and 12, respectively. Training stopped after 26,
27, and 27 completed rounds.

The earlier one-round FedAvg experiment is retained as a historical result
and is not conflated with the three-seed Phase 9 results. It used a different
experimental stage and produced substantially worse test scores. The
multi-seed results cannot be attributed to round count alone because
configuration, initialization evidence, and training stage also differ.

The physical campaign ran the selected FedAvg configurations on four
Raspberry Pis. Person A documents authenticated TLS for the physical runs.
TLS protects transport in the configured deployment; it is not secure
aggregation, differential privacy, or a formal privacy guarantee.

### 3.4 Metrics and comparison constraints

MAE and RMSE are pooled over test observations, not macro-averaged over
buildings. R² is computed from pooled squared error and the pooled observed
mean. The three-seed FedAvg means are arithmetic means of the per-seed pooled
metrics; the reported standard deviations are population standard deviations
over these three seeds, not confidence intervals.

The comparisons are descriptive rather than compute-matched. In particular,
centralized and local-only CNN baselines are historical single-seed results
with up to 100 epochs, whereas final FedAvg uses one local epoch per
communication round and validation-based stopping. The older one-round
FedAvg result also has a documented initialization-digest discrepancy.

## 4. Forecasting results

### 4.1 Pooled frozen-test comparison

All rows below use the same 180 test targets for buildings 6479–6482.
Historical CNN/baseline values are single-run results; current local and
physical FedAvg are three-seed means.

| Method | MAE (kWh/day) | RMSE (kWh/day) | R² | Evaluation basis |
|---|---:|---:|---:|---|
| Persistence | 53.583 | 80.126 | 0.9366 | Single historical run |
| Weekly seasonal naive | 228.111 | 289.724 | 0.1705 | Single historical run |
| Centralized CNN | 142.569 | 181.910 | 0.6730 | Single historical run |
| Local-only CNN | 163.782 | 202.620 | 0.5943 | Single historical run |
| FedAvg, historical one-round | 742.993 | 806.156 | -5.4220 | Single historical run |
| Local FedAvg | 155.177 | 193.869 | 0.6260 | Mean of three seeds |
| Physical FedAvg | 155.177 | 193.869 | 0.6260 | Mean of three seeds |

The historical one-round FedAvg entry comes from the Phase 9 evaluation
archive and should not be substituted for the later three-seed results.
The per-method scores are reproduced in the [prediction accuracy comparison
CSV](../phase9/block3/physical_campaign_20261221/prediction_accuracy_comparison.csv).
The [pooled metrics figure](figures/four_building_prediction_metrics.png)
visually compares the selected current methods.

Persistence is the strongest measured predictor on this test period. Relative
to persistence, the three-seed local FedAvg mean has 189.60% higher MAE and
141.95% higher RMSE. FedAvg's aggregate MAE and RMSE are 5.25% and 4.32%
lower than the historical local-only CNN scores, but 8.84% and 6.57% higher
than centralized CNN. Centralized CNN has 12.95% lower MAE and 10.22% lower
RMSE than the local-only CNN. These percentages describe these saved results;
they are not controlled estimates of the effect of collaboration.

The recorded CNN comparisons also show negative mean prediction error
(underprediction). The available evidence does not establish a cause, so no
causal explanation is assigned to this bias.

### 4.2 Per-building errors

| Building | Persistence MAE | Centralized CNN MAE | Local-only CNN MAE | Local FedAvg MAE, 3-seed mean |
|---:|---:|---:|---:|---:|
| 6479 | 62.844 | 162.031 | 188.042 | 166.578 |
| 6480 | 49.178 | 138.656 | 151.776 | 152.344 |
| 6481 | 53.956 | 132.342 | 169.814 | 150.469 |
| 6482 | 48.356 | 137.249 | 145.497 | 151.318 |

Centralized CNN has lower MAE than the three-seed FedAvg mean on each of the
four buildings. FedAvg is not uniformly better than independent local CNN
training per building: the three-seed pooled FedAvg mean is mixed across
buildings. Persistence has the lowest per-building MAE in this comparison.
The [per-building figure](figures/per_building_test_mae.png) uses the final
three-seed FedAvg rows rather than the obsolete one-round FedAvg figure.

### 4.3 Seed variation and convergence

| Seed | Completed rounds | Best validation round | Test MAE | Test RMSE | Test R² |
|---:|---:|---:|---:|---:|---:|
| 42 | 26 | 11 | 172.564 | 210.094 | 0.5638 |
| 43 | 27 | 12 | 162.831 | 199.795 | 0.6055 |
| 44 | 27 | 12 | 130.137 | 171.717 | 0.7086 |
| **Mean** | — | — | **155.177** | **193.869** | **0.6260** |
| **Population SD** | — | — | **18.147** | **16.218** | **0.0609** |

Mean best validation RMSE is 115.687 kWh/day (population SD 0.475). Each
validation minimum occurred before the early-stopping window. Later completed
rounds had higher validation RMSE than the best checkpoint for each run. This
describes the recorded curves and does not determine why later scores rose.
The [seed-variability figure](figures/fedavg_seed_variability.png) and
[validation convergence figure](figures/fedavg_validation_convergence.png)
show the available run-level variation.

The two documented B6 alternatives (learning rate 0.0005 or two local epochs)
did not improve best validation RMSE over the retained learning-rate 0.001,
one-epoch baseline; the baseline configuration was therefore retained.

### 4.4 Interpretation

The 45-day test period is short, and the observed error differences do not
establish a general ranking across seasons, buildings, or deployment
conditions. The persistence result is a strong benchmark that future model
work should address. The results do not support claims that federated learning
is inherently inferior to centralized learning: the budgets, checkpoints,
and experimental histories are not matched. Nor do they support a claim of
FedAvg superiority over independent local training on every building.

## 5. Raspberry Pi hardware and deployment results

### 5.1 Four-Pi physical campaign

Person A's tracked summaries report four Raspberry Pis completing 80 total
communication rounds across seeds 42, 43, and 44. Each seed completed 26 or
27 rounds. The four clients completed every reported training and evaluation
stage without client failures. The run summaries state 320 training-stage and
320 evaluation-stage records; the campaign report states 640 monitoring CSV
files were collected.

| Measurement | Reported result | Scope and interpretation |
|---|---:|---|
| Mean process CPU utilization | 99.82% | Approximately one fully used core during training |
| Mean host CPU utilization | 26.29% | Host-wide sampled utilization |
| Mean training-stage process RSS | 726.845 MiB | Average over tracked campaign summary |
| Maximum sampled training RSS | 805.938 MiB | Highest recorded sample |
| Mean local training-loop time | 29.60 ms | Does not include the complete federated round |
| Mean complete round duration | 17.014 s | Server-observed round wall time |
| Nominal model tensor payload | 7,236 bytes | Model tensors only; excludes transport/protocol overhead |

These measurements indicate that the tested CNN's local training stage
completed on the four devices in tens of milliseconds and that the process
used approximately one core while training. Complete round duration was much
larger than local model training time; logs do not provide a controlled
decomposition of network transfer, synchronization, process startup, and
waiting. No agreed real-time deadline is defined, so these measurements alone
do not establish whether the deployment meets an application deadline.

The model-tensor communication estimate is not an observed network total.
For four clients, the reported estimate includes nominal downlink/uplink
training tensors and validation downlink transfers per round. System-wide
network byte counters were collected but cannot isolate Flower traffic or
attribute bytes solely to a training stage. No power, energy, thermal, or
device-level battery measurement was collected.

The hardware results are reported in Person A's [hardware results](person_a/hardware_results.md)
and the tracked [Block 4 hardware tables](../phase9/block4/).

### 5.2 Historical client-count runs

Historical single-round runs report 2, 4, 8, and 17 clients. The 4-, 8-, and
17-client server-observed round times were 9.888 s, 12.915 s, and 20.543 s.
Training examples grew from 812 to 1,624 to 3,451 as client count increased.
Thus both participating clients and workload changed together. These results
are descriptive observations, not a controlled fixed-workload scaling curve.
Comparable timing/checkpoint evidence for the two-client run is incomplete.
Do not infer per-client speedup or hardware-only scaling from these figures.

## 6. Limitations and evidence quality

1. **Raw physical data are incomplete in this checkout.** Person A's
   39-entry evidence manifest lists 32 tracked and 7 local-only entries.
   Tracked file hashes were verified against the manifest's declared source
   commit; the seven local-only campaign items, including the raw physical
   archive, are absent here. The tracked tables, logs, and checkpoints remain
   usable, but raw monitoring CSVs cannot be independently reprocessed on a
   clean checkout.
2. **Phase 6 original checkpoints are local-only.** Several historic CNN
   results depend on ignored `results/phase6` checkpoints. Their aggregate
   tables are tracked, but a clean clone cannot regenerate all old prediction
   rows from those absent checkpoints without obtaining them through the
   approved project storage process.
3. **Original research questions and institutional requirements are absent.**
   The canonical original wording, approved report template, presentation
   format, and supervisor acceptance criteria were not located. This report
   must be reconciled against those materials before submission.
4. **Dataset citation details are incomplete.** The repository's citation
   names a submitted manuscript without year or DOI. Confirm the final
   bibliographic record before formal publication.
5. **Comparisons have unequal training budgets.** The centralized and local
   CNNs are historical single-seed experiments; final FedAvg has three seeds
   and multiple communication rounds. The project does not provide a
   compute-matched protocol for causal comparison.
6. **Small seed count.** Three FedAvg seeds allow descriptive variation
   reporting, not reliable population uncertainty estimates or confidence
   intervals.
7. **Test period and prior exposure.** The held-out period is 45 days per
   building, and its scores circulated in prior work. No claim of complete
   human-level blinding is made.
8. **Initialization discrepancy.** A historical Step 44 initialization
   digest discrepancy remains unresolved. The newer local and physical
   three-seed predictions are numerically very close but are not
   bitwise-identical.
9. **Hardware measurement gaps.** Network counters are system-wide; no
   Flower-only network accounting, energy, power, or thermal study exists.
   Historical two-client timing and checkpoint details are incomplete.
10. **Implementation caveat.** The documented latest-checkpoint metadata
    limitation remains; validation-selected best checkpoints are used for the
    reported test metrics.

## 7. Conclusions

### Answers to the operational research questions

1. **Forecast quality:** Persistence had the lowest MAE and RMSE on the shared
   test period. The weekly seasonal-naive result was worse than persistence
   and all CNN comparisons except historical one-round FedAvg.
2. **Collaboration:** Three-seed FedAvg improved aggregate MAE/RMSE over the
   historical local-only CNN result, but remained worse than centralized CNN
   and persistence. Per-building FedAvg versus independent local CNN was
   mixed. Unequal budgets preclude a causal collaboration claim.
3. **Stability:** Across three seeds, local FedAvg test MAE was
   155.177 ± 18.147 kWh/day and RMSE was 193.869 ± 16.218 kWh/day, where
   ± denotes population SD. This is descriptive variation, not a confidence
   interval.
4. **Edge feasibility:** The specified four-Pi workload completed the
   reported 80 rounds with no client failures, around 99.82% of one CPU core
   used during training, mean training RSS of 726.845 MiB, and mean round
   time of 17.014 s. Feasibility is demonstrated only for this workload and
   measurement scope; energy efficiency, production readiness, network cost,
   and real-time guarantees are not established.
5. **Scaling evidence:** The historical 2/4/8/17-client runs are descriptive
   only because training examples grew with client count; they are not
   controlled fixed-workload scaling results.

The three local and physical seed results are numerically close, supporting
reproducibility of the reported forecasts within the documented non-bitwise
tolerance, not exact parameter or prediction identity. Final institutional
completion remains conditional on reconciliation with the original research
questions, approved report/presentation requirements, and review of the raw
physical evidence.

## 8. Recommendations

### 8.1 Recommendation supported by the current results

For the tested buildings, dates, and configurations, retain persistence as the
required forecasting benchmark. The results do not demonstrate a predictive
advantage for FedAvg over centralized CNN or persistence. The four-Pi campaign
does demonstrate execution feasibility for this particular workload, but
that alone is not a reason to deploy federated learning where centralized
training is acceptable. Prefer FedAvg only where data locality, governance,
or operational constraints justify its added coordination cost, and describe
that choice as an architectural tradeoff rather than an accuracy improvement.

A concise report conclusion could read:

> The tested FedAvg workload completed on four Raspberry Pis with close
> local/physical forecasting results, demonstrating bounded execution
> feasibility. However, FedAvg did not outperform centralized CNN or
> persistence on the shared test period. Persistence should remain the
> benchmark, and the present evidence does not justify a claim of predictive
> superiority for federated learning.

### 8.2 Recommendations for further research

1. **Make future model comparisons compute-matched.** Predefine the training
   budget, repeated seeds, checkpoint-selection rule, and metrics for
   centralized, independent-local, and federated approaches. Keep the test
   set frozen and report seed-level results rather than relying only on
   averages.
2. **Test generalization and forecast bias.** Evaluate more buildings and
   longer chronological holdouts spanning seasons. Quantify signed error
   and underprediction by building, season, and demand level; assess whether
   any correction improves validation results before examining a held-out
   test set.
3. **Measure the hardware questions not answered yet.** Preserve raw
   monitoring files; separate Flower traffic from system-wide network
   counters; measure power/energy and temperature; and instrument round
   components before attributing the gap between local training time and
   full round time to a specific cause.
4. **Use a controlled scaling design.** Vary client count while holding the
   training population and per-client workload fixed, repeat runs, and
   record failures and stragglers. Treat existing 2/4/8/17-client results as
   descriptive historical evidence only.
5. **Close reproducibility and submission gaps.** Obtain and preserve the
   missing Person A raw evidence and Phase 6 checkpoints through approved
   project storage; verify their hashes; confirm the dataset's final citation;
   and reconcile the draft with the official research questions, template,
   and supervisor acceptance criteria.

## 9. References and project evidence

1. Sørensen, Å. L., Lien, S. K., & Walnum, H. T. (n.d.). *COFACTOR-Residential:
   Hourly electricity and heating data from residential buildings in Norway*.
   Manuscript submitted for publication in *Data in Brief*. Dataset source:
   https://data.sintef.no/product/dp-b750d103-a434-45c2-ba5e-1af13f0a866f.
   Citation details are reproduced from the repository dataset README and
   should be checked against the final publication record.
2. Moradzadeh et al. (2022). *A Secure Federated Deep Learning-Based Approach
   for Heating Load Demand Forecasting in Building Environment*. IEEE Access,
   IEEE document 9665737. The project documentation describes FEDEMS as an
   adaptation, not an exact reproduction. This report does not claim to
   reproduce all mechanisms or results of that paper.
3. FEDEMS project evidence: [Phase 9 final handover](../phase9/PHASE9_FINAL_HANDOVER.md),
   [Phase 9 prediction comparison](../phase9/block3/physical_campaign_20261221/prediction_accuracy_comparison.csv),
   [Block 4 hardware results](../phase9/block4/), and
   [Person A Phase 10 hardware report sections](person_a/hardware_report_sections.md).
