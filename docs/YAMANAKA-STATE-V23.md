# Yamanaka State v0.2.3 — Scientific Integrity Update

This is an additive, development-only diagnostic module for observational
brain aging. It does not change v0.2 checkpoints or certify biological
accuracy. No real cohort has been fitted in this release.

## Why this exists

The preliminary audit relayed by the project collaborator reports 31
donors, ages 18–94, with 13 in sequencing batch 8, 22 in ventrolateral
prefrontal cortex, 8 in middle frontal gyrus, 1 in dorsolateral
prefrontal cortex and 2 pre-manifest Alzheimer-positive donors. These
are collaborator-reported figures, not independently verified in this
release. Batch, region, sex and disease may be associated with age.
The purpose of diagnostics is to detect shortcut learning, not prove
that adjusting for metadata recovers a causal biological signal.

## Metadata handoff

Provide the existing v0.2 donor/cell-type pseudobulk expression CSV and
a separate local CSV with exactly these fields (order is not important):

```csv
donor_id,batch,region,sex,disease
```

Use exactly the donor IDs present in the expression export, including
the study prefix when used. One metadata row per donor. Disease must
be explicitly mapped to negative or positive using the source's
documented phenotype; do not infer unknown status. Verify batch,
region and sex labels and document the mapping. No empty or unknown
values, duplicated donors, extra rows or missing rows are accepted.
Do not include age, age group, donor name or individual clinical
details in the sidecar. Age is the outcome in the expression CSV.

Use a single development cohort only. Keep any independent validation
cohort inaccessible to this diagnostic. Store the files and all
generated results under ignored yamanaka-local/; reports include
aggregate metadata counts and can still be sensitive in small groups.

## Run

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
python src/yamanaka_state_v23.py audit-template --input yamanaka-local/cohort.csv --metadata yamanaka-local/metadata.csv --region VLPFC --out yamanaka-local/integrity-audit.json
```

Replace VLPFC with the exact verified source mapping for the
prespecified dominant region. Complete the generated audit honestly:
both input hashes, seed and sensitivity region are locked. Confirm
development-only use, verified metadata linkage and the existing v0.2
data audit requirements. Do not mark confirmations true without review.

```bash
python src/yamanaka_state_v23.py diagnose --input yamanaka-local/cohort.csv --metadata yamanaka-local/metadata.csv --region VLPFC --audit yamanaka-local/integrity-audit.json --out yamanaka-local/integrity-report.json
```

## Method

Per cell type, the input has exactly one row per donor. Five-fold
donor-random CV is contrasted with leave-one-sequencing-batch-out CV.
The same fold test observations are used for all five fixed comparators:

- median training age;
- metadata-only ridge (one-hot batch, region, sex, disease);
- expression-only ridge (up to 64 genes);
- metadata plus expression ridge;
- metadata-adjusted expression ridge, with training-fold-only
  penalized regression of expression and age on metadata.

All selection, encoding, scaling and adjustment happens inside each
training fold. Unseen categories encode as zeros and are counted.
No hyperparameter search is used for these diagnostics. A fold needs
12 training donors and at least four distinct training ages. A subset
needs 15 donors. Ineligible folds are explicitly reported; comparisons
on incomplete coverage are not cohort-wide estimates.

Run both CV modes for the full development cohort, a prespecified
region-only subset and a disease-negative-only subset. These are
sensitivity analyses on different populations; do not compare raw MAE
across subsets as if the outcomes were identical.

The report includes donor-level descriptive eta-squared for age
association with metadata, counts of sparse factor levels, MAE/RMSE/
bias, incremental gains over metadata-only models, and per-batch MAE
when at least three donors are scored. At least five represented batches
are needed for descriptive batch-resampled gain percentiles. Those
percentiles are not formal confidence intervals or significance tests;
cross-validated predictions share fitted models and the cohort is small.

Interpret failure to beat metadata-only, loss of accuracy with unseen
batches, incomplete coverage, and instability after restriction as
scientific warnings. Sparse or collinear factors may make age effects
unidentifiable. Penalized adjustment is not causal identification.
The report is deliberately labeled development_diagnostics_only even
if all comparisons look favorable. External independent replication,
formal inference and published-clock reproduction are still required.

## Release boundaries

The new CLI is separate from v0.2.2 train. It does not gate the old CLI
automatically. Run and review diagnostics before training, freeze
analysis choices and use independent data for final evaluation.
It fits fixed diagnostic models only when explicitly invoked. The
Seurat mapping and real-cohort compatibility still require verification
by the collaborator preparing the data. No real donor-level files are
committed. Synthetic tests include a batch-only shortcut trap, metadata
linkage, full and partial group coverage and region/disease restrictions.
