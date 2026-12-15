# ntcp-orn-audit

Code, experiment pipeline and result files for a systematic audit of normal-tissue-complication-probability (NTCP) models for mandibular osteoradionecrosis (ORN) in a public head-and-neck radiotherapy cohort (1,129 patients, 168 ORN events within 60 months).

The audit asks three questions: how much of poor calibration is attributable to modelling defects (especially data leakage), whether post-hoc recalibration can restore acceptable calibration, and how the answer depends on cohort size and on the number of events available for judging. A companion second cohort (3,027 patients, four oncological endpoints, no toxicity endpoint) checks that the pipeline transfers.

Manuscript: *"Discrimination, calibration and repair of NTCP models for mandibular osteoradionecrosis in a public head-and-neck radiotherapy cohort"* (in submission).

## Data

Both datasets are public (CC BY 4.0). Download and place as below; `data/*/PROVENANCE.md` has citations, MD5 checksums and download URLs, and each directory holds the official figshare metadata record.

| Directory | Dataset (figshare DOI) | Size |
|---|---|---|
| `data/orn_cohort/` | [MDACC ORN time-to-event dataset](https://doi.org/10.6084/m9.figshare.26240435.v1) | 1,129 x 61 CSV |
| `data/hn_predictor/` | [HNC-PREDICTOR clinical table](https://doi.org/10.6084/m9.figshare.21303000.v2) | 3,027 x 38 XLSX |

`src/io.py` asserts the exact shape and column semantics of both files, so a wrong or incomplete download fails fast.

## Environment

```bash
conda env create -f environment.yml
conda activate ntcp-orn-audit
pytest tests/ -v   # unit tests; the full-library tests need the downloaded data
```

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Library: data loading and assertions (`io`), covariate encoding (`features`), endpoint reconstruction (`endpoints`), model families (`models`, `arms`), the reference pipeline and its leakage variants (`pipeline`), within-fold preprocessing (`preprocess`), feature selection (`selection`), repair ladder (`repair`), judging schemes and bootstraps (`validation`), metrics (`metrics`) |
| `experiments/` | The experiment scripts (below) |
| `results/` | Result files of the released runs backing the manuscript tables and figures |
| `results/supplementary/` | Supplementary tables S1-S5 (markdown + machine-readable JSON) |
| `figures/` | Manuscript figures 1-5 and supplementary figures S1-S3 |
| `tests/` | Unit tests for endpoints, models/metrics, repairs, pipeline determinism |

## Experiments

Variant names in result files match the manuscript's variant names (Table 2); the pass rule everywhere is: the patient-level bootstrap interval of the calibration slope lies strictly inside (0.6, 1.5) and the point ICI is at most 0.05.

| Script | What it does | Manuscript output |
|---|---|---|
| `experiments/table1_cohort.py` | Cohort characteristics from the raw data only | Table 1 |
| `experiments/repeated_cv_variants.py` | All 12 model variants under repeated 10-fold cross-fitted pooled judging (100 repeats, no outcome resampling; paired differences within repeats) | Table 3, Figures 2-3 |
| `experiments/judging_set_experiment.py` | Single hold-out (300 splits), single-draw pooled (200 draws), ensemble (descriptive), and 30%-subset judging of the same base models | Figure 5, Table 4 |
| `experiments/repair_splits.py` | Repairs (unrepaired / affine / spline / stepwise) on the same 300 hold-out splits, five arms -> `results/repair_splits.jsonl`. The base refit uses the fixed 0.4-quantile penalty rule, so the arm labelled `reference` here is the fixed-penalty baseline: its unrepaired rows coincide, split for split, with the `fixed_penalty` rows of the judging-set experiment | Table 4, Figure 5 |
| `experiments/repair_update.py` | Second repair tier: ridge model update and nested refit on the same splits | Table 4 note |
| `experiments/posthoc_rescore.py` | Re-scores the stored predictions under one pass rule, per draw and per split (rebuilds the 200 draws from the stored split predictions under the same seeds; verifies the reference draw bit-for-bit against the stored pooled arrays) | Table 4 |
| `experiments/posthoc_rescore_subsets.py` | Same pass rule on 2,000 random 30% subsets of the reference draw | Table 4 |
| `experiments/events_calibration.py` | Cohort-size experiment, survival models: subcohorts of 150-1,129 patients under cross-fitted pooled judging, with repairs and the penalty fallback | Figure 4, Figure 5c, Table S5 |
| `experiments/events_calibration_binary.py` | Cohort-size experiment, fixed-window logistic variants | Figure 4 |
| `experiments/bootstrap_events.py` | Post-hoc patient-level bootstrap for every cohort size (re-scoring only) | Figure 4, Table S5 |
| `experiments/migration_second_cohort.py` | Applies the leakage variants to the second cohort (four oncological endpoints) | Table S4 |
| `experiments/summarize_migration.py` | Aggregates the migration draws into the per-endpoint table | Table S4 |
| `experiments/fig1_design.py` | Study-design schematic | Figure 1 |
| `experiments/postprocess_figures.py` | Aggregates the released result files into figures 2-5 and the numbers digest | Figures 2-5 |
| `experiments/build_supplementary.py` | Assembles supplementary tables S1-S5 and figures S1-S3 | Supplementary |

Supporting library scripts: `experiments/model_arms.py` (fitting/scoring helpers for the survival variants), `experiments/binary_arm.py` (fixed-window binary helpers), `experiments/make_table1.py` (renders Table 1 from `table1_cohort.json`).

## Reproducing

Run order (each script writes to `results/` or `figures/`):

```bash
python3 experiments/table1_cohort.py
python3 experiments/repeated_cv_variants.py          # hours; parallel
python3 experiments/judging_set_experiment.py        # hours; parallel
python3 experiments/repair_splits.py                 # hours; chunked via argv
python3 experiments/repair_update.py                 # hours; chunked via argv
python3 experiments/posthoc_rescore.py               # minutes; verifies the stored draws bit-for-bit
python3 experiments/posthoc_rescore_subsets.py
python3 experiments/events_calibration.py            # hours; parallel
python3 experiments/events_calibration_binary.py
python3 experiments/bootstrap_events.py
python3 experiments/migration_second_cohort.py
python3 experiments/summarize_migration.py
python3 experiments/fig1_design.py
python3 experiments/postprocess_figures.py
python3 experiments/build_supplementary.py
```

Determinism: same-process, same-seed reruns are bit-identical; each task's bootstrap uses its own fixed seed, so results do not depend on scheduling. Across process launches BLAS/threading can perturb fits at up to ~1e-7 relative, far below the 3-4 decimals reported.

Provenance note: the released result files record their generation timestamp and nothing else (no script hashes or commit ids). Between the runs that produced these files and this release, the scripts were edited for release only: comments and docstrings were rewritten in English, internal identifier names were replaced by descriptive ones (identically in code and in the result files), per-task wall-clock fields were dropped, and the derived artifacts (figures 2-5, Tables 3-4 markdown, the numbers digest, supplementary tables S1-S5) were regenerated with the released scripts from the released result files - the regenerated numbers match the released ones exactly, and the regenerated figures are pixel-identical to the released ones.

Checkpointing: the repair, migration and cohort-size scripts treat rows already present in their output files as done. For a fresh reproduction, run them with an empty results directory (move the released result files aside first), otherwise the checkpoint logic will skip every draw. Worker counts (`--jobs`/`n_jobs`, defaults 16-28) are machine-dependent knobs and do not affect results.

## Licence

MIT. The datasets are CC BY 4.0 and remain with their authors (see `data/*/PROVENANCE.md`).
