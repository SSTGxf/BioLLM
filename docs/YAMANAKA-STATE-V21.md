# Yamanaka State v0.2.1

This additive release preserves the v0.2 core and checkpoints. It adds
research infrastructure, not claims of scientific performance.

## Setup

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
python src/yamanaka_state_v21.py --help
python src/yamanaka_temporal.py --help
```

## Actual brain data

The reference study is Muralidharan et al., *Human Brain Cell-Type-Specific
Aging Clocks Based on Single-Nuclei Transcriptomics*, DOI
10.1002/advs.202506109, GEO GSE291605. The paper reports 31 donors and
73,941 nuclei from prefrontal cortex. See the source registry
`data/yamanaka/reference_clock.json`. The paper's data availability
section links the processed Seurat RDS and supplementary models.

Obtain authorized files from the study repository, verify file hashes,
metadata and data use terms. The actual RDS has not been downloaded or
executed in this release. The Seurat adapter is generic, not a verified
dataset-specific column mapping. R with Seurat and Matrix is required.

```bash
Rscript data/prepare_yamanaka_seurat.R inspect cohort.rds
Rscript data/prepare_yamanaka_seurat.R export cohort.rds cohort.csv GSE291605 donor_col age_col cell_col
```

Replace placeholder columns with verified metadata names. The adapter
aggregates raw RNA counts by donor/cell type, requires at least 30 cells
and produces log1p CPM. This is not the published clock's exact average
of log-normalized single-cell expression. The existing H5AD adapter is
also available. Harmonize cell labels and stable gene IDs upstream;
verify donor identity across studies independently.

## Harmonization

Specify a feature file with one `gene:stable_id` per line. It must be
fixed without looking at held-out expression/outcomes. The harmonizer
reorders each source to that feature set, rejects missing features,
duplicate donor/cell records and writes a hash manifest.

```bash
python src/yamanaka_state_v21.py harmonize --input study_a.csv study_b.csv --features features.txt --out merged.csv
```

Complete the v0.2 fingerprint-bound audit and run preflight. Neither
file hashes nor audit booleans prove actual biological provenance or
cross-study comparability; human review remains mandatory.

## Published benchmark

The reference registry records the paper's reported range of 8.5–11.2
years MAE for bootstrapped pseudobulk clocks. These numbers are context
only. The extension implements fixed median and ElasticNet reference-style
baselines using identical five-fold development splits and outer held-out
donors. It does not import the published model or recreate its preprocessing.
The small MLP (8 hidden units, regularized and standardized) is only
eligible with at least 100 outer-training donors per cell type. It is
trained from scratch and not expected to run on the first 31-donor cohort.

```bash
python src/yamanaka_state_v21.py benchmark --input merged.csv --audit audit.json --holdout-study study_b --out comparison.json
```

Use the same audited seed and holdout as v0.2. Plan both evaluations
before opening the test results. Do not choose models after inspecting
outer-test results. Formal head-to-head replication requires the paper's
exact processing, folds and/or published model predictions on matched
independent donors. That remains pending.

## Evidence graph

```bash
python src/yamanaka_state_v21.py graph --report model/yamanaka-state-v0.2/report.json --out graph.json
```

Exports typed feature/cell nodes and undirected edges for standardized
model coefficients and held-out age-adjusted associations. It is an
observational evidence graph, not a validated biological knowledge
graph of molecular interactions. Curated pathway import remains future
work. No causal direction is inferred.

## Epigenetic input

The harmonizer also accepts measured CpG beta values (0 to 1) with
`gene:cg...` column names. The prefix is a compatibility convention:
these are probe IDs, not genes. Use an independent methylation-only
dataset and audit, never mix expression and beta values as one modality.

```bash
python src/yamanaka_state_v21.py harmonize --input methylation.csv --features probes.txt --modality methylation --out methylation_aligned.csv
```

A separate v0.2 run can estimate chronological age from these measured
features after preflight. This is a foundation for epigenetic age
association, not a model of methylation dynamics, reprogramming or
causality. Real methylation data and validation are pending.

## Temporal foundation

`src/yamanaka_temporal.py` implements a one-step observational forecast
for a measured longitudinal endpoint, compared to a persistence baseline
on held-out donors. CSV schema: donor_id,time,value. Use one consistent
endpoint and time unit. An audit JSON must contain input_sha256, seed,
observational_only=true, endpoint_verified=true, donor_overlap_checked=true,
and nonempty endpoint, time_unit, source, evaluation_plan strings.
Requires at least 30 independent donors with two or more observations.

```bash
python src/yamanaka_temporal.py --input longitudinal.csv --audit longitudinal_audit.json --out temporal_report.json
```

This is not a cellular-health simulator, does not infer health from age,
does not forecast treatment outcomes, and must not be used for medical
decisions. It is tested with toy trajectories only. The actual cellular
state-transition simulator remains deferred until independently measured
longitudinal endpoints and validation are available.

## Validation status

The Python tests exercise these interfaces with synthetic data. The
Seurat adapter requires separate R/real dataset validation. No real
cohort has been trained, no published model has been beaten, and no
novel biological mechanism is established by this release.
