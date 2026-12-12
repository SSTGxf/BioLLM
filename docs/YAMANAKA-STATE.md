# Yamanaka State v0.1 — neuronal and glial aging

## Research question

Do neurons and their supporting cell types exhibit reproducible,
cell-type-specific age-associated expression patterns in adult human
brain tissue? Do age-prediction residuals covary across matched donors,
and does the result generalize to a separate study?

The model estimates chronological age from observed expression. Age
residuals are not a measure of cellular health, function, cellular
identity, or rejuvenation. Cross-sectional associations cannot establish
that supporting cells cause changes in neurons. This is the first
observational foundation, not the planned therapeutic simulator.

## Implementation

- `src/yamanaka_state.py`: cell-type-specific ridge regression trained from
  scratch using NumPy, with no pretrained weights and no LLM dependency.
  A dual solver keeps the system manageable on CPU even with many genes.
- `data/prepare_yamanaka_state.py`: optional raw-count H5AD to donor/cell-type
  pseudobulk adapter. It sums counts and outputs log(1 + CPM).
- Train, calibration and test groups contain disjoint donors. The model
  fits standardization and coefficients using training donors only.
- Held-out study evaluation is supported; use this for external validation.
- Each cell type is compared against its training mean age. Report donor
  macro MAE, per-type MAE/RMSE/bias, coverage and matched-donor residual
  correlation. No donor identifiers are written into reports or weights.
- A 90% split-conformal radius uses the maximum error per calibration
  donor, so correlated cell types are not counted as independent.
  Too few calibration donors produces null rather than a fabricated interval.
  Coverage relies on exchangeability; a new study may violate this, so
  measure empirical coverage and do not assume the nominal rate applies.

## Quick start

From the BioLLM repository root, Python 3.9+:

```bash
pip install numpy
python src/yamanaka_state.py smoke --out model/yamanaka-state-smoke
```

This creates a synthetic fixture and exercises training, evaluation,
uncertainty, and checkpoint export. Any results are engineering checks,
not biological evidence.

## Real data

Candidate public study: GSE291605, Human Brain Cell-Type-Specific Aging
Clocks Based on Single-Nuclei Transcriptomics (31 adult donors).
See https://pubmed.ncbi.nlm.nih.gov/40878446/ and
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291605.

A separate reference atlas is the lifespan DLPFC atlas (284 neurotypical
donors): https://doi.org/10.1038/s41586-026-10271-7. Verify available
processed files, permissions, metadata and donor overlap before use.
Adult-only analysis excludes developmental age effects.

For an authorized annotated H5AD with raw count data, install the optional
adapter dependencies:

```bash
pip install anndata scipy
python data/prepare_yamanaka_state.py --help
```

The required metadata column names are dataset-specific and must be
verified. Provide exact numeric age in years, not age bins or inferred
midpoints; consistent cell-type labels; stable unique gene IDs; and
a globally unique study prefix. Example (column names are placeholders):

```bash
python data/prepare_yamanaka_state.py --input adult_brain.h5ad --output data/yamanaka/adult_brain.csv --study study_a --donor-column donor_id --age-column age --cell-type-column cell_type --layer counts
python src/yamanaka_state.py train --input data/yamanaka/adult_brain.csv
```

Do not use normalized or batch-corrected data as raw counts. Use the same
gene ID convention and processing across studies. Include one row per
donor and cell type from one consistent tissue region, exclude low-quality
samples using the study's QC, and document selection and data licenses.
Do not publish donor-level data or protected metadata in Git.

CSV schema:

```text
donor_id,study_id,age,cell_type,gene:stable_id_1,gene:stable_id_2,...
```

For cross-study testing, harmonize features and cell labels before joining
tables; choose the gene universe without consulting held-out expression
or outcomes. Detect duplicate donors across publications before assigning
study-prefixed IDs. Then use:

```bash
python src/yamanaka_state.py train --input harmonized.csv --holdout-study study_b
```

Outputs: weights.npz (learned numeric parameters), model.json (schema),
report.json (evaluation). Synthetic output is explicitly marked.

## Validation gates

1. Synthetic smoke passes, with no data leakage and lower held-out error
   than the baseline on the toy fixture.
2. Real-data cohort audit: adult, consistent region and cell labels,
   study and donor overlap checked; document confounders (sex, tissue
   quality, postmortem interval, sequencing batch, diagnosis).
3. Freeze features, alpha, and evaluation plan before external testing.
   Report all modeled and skipped types; require independent donor-level
   replication and compare to both mean-age and published clock baselines.
4. Evaluate residual associations with age and technical covariates in a
   preregistered independent analysis before biological interpretation.
   Small test cohorts are exploratory, not proof of novel findings.
5. Future health and identity models require independent measured labels.
   No clinical, intervention, or survival prediction is established here.

Status: implementation only. No real biological data have been downloaded,
trained or evaluated as part of this commit. Existing Sinclair and protein
sequence Yamanaka paths remain unchanged.
