# Phase 10 — Block 2 research package

## Status

The evidence-backed report and handover package for the user-provided Phase 10
Block 2 assignment is drafted from the tracked Phase 4/5, Phase 9, and Person A
materials. No model training or physical experiment was run while preparing
this package. The package is not a formally submitted university report:
the original numbered research-question source, approved report template, and
presentation requirements were not present in the repository.

The package makes that distinction explicit and records which evidence is
tracked versus unavailable for independent reprocessing on this checkout.
In particular, seven local-only items listed in Person A's evidence manifest,
including the raw physical campaign archive, are absent here.

## Deliverables

- [Final research report](FEDEMS_FINAL_REPORT.md)
- [Final results and evidence index](FINAL_RESULTS_INDEX.md)
- [Reproducibility and validation report](REPRODUCIBILITY_AND_TEST_REPORT.md)
- [Presentation outline](PRESENTATION_OUTLINE.md)
- [Report figures](figures/)

## Key source material

- [Phase 9 final handover](../phase9/PHASE9_FINAL_HANDOVER.md)
- [Block 3 physical campaign handover](../phase9/block3/BLOCK3_PERSON_A_PHYSICAL_HANDOVER.md)
- [Block 4 hardware evaluation](../phase9/block4/BLOCK4_HARDWARE_EVALUATION.md)
- [Person A Phase 10 hardware results](person_a/hardware_results.md)
- [Person A evidence manifest](person_a/evidence_manifest.csv)

Rebuild report figures from the tracked tables and round logs:

```powershell
python -m scripts.phase10.create_final_figures
```

The script does not train models. It overwrites only the four named PNGs under
`docs/phase10/figures/`.
