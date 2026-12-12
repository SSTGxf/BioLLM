# Yamanaka State v0.2.2 — training readiness

This release connects the observational aging engine to the real dataset
acquisition workflow. It does not train a model automatically. The
primary source and external validation candidates are recorded in
data/yamanaka/cohorts.json, based on the published data availability
statement (https://doi.org/10.1002/advs.202506109).

## 1. Install and validate

Use Python 3.11, a separate virtual environment, and the repository root.

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
python src/yamanaka_state_v22.py inventory
```

Inventory queries the specific Zenodo record 15188642 for file names,
sizes, license metadata and repository checksums. Review data rights,
available disk space and the exact RDS filename before downloading.
No filename, checksum or download size is guessed. The live repository
was not accessible from the build environment; the acquisition code
was tested using mock responses, not a live download.

```bash
python src/yamanaka_state_v22.py download --file "EXACT_RDS_FILENAME" --out-dir yamanaka-local/raw --confirm-data-rights
```

The downloader checks the expected byte count and repository checksum,
records SHA-256 locally, refuses overwrite and rejects unsafe filenames.
The staged copy requires roughly twice the source file size in free disk
space. It is not resumable; failed transfers can be retried. Do not
commit cohort files, donor metadata, or generated models to Git.

## 2. Prepare the real cohort

Install R, Seurat and Matrix, then use the existing RDS adapter.

```bash
Rscript data/prepare_yamanaka_seurat.R inspect yamanaka-local/raw/EXACT_RDS_FILENAME
Rscript data/prepare_yamanaka_seurat.R export yamanaka-local/raw/EXACT_RDS_FILENAME yamanaka-local/cohort.csv GSE291605 DONOR_COLUMN AGE_COLUMN CELL_TYPE_COLUMN
python src/yamanaka_state_v22.py inspect --input yamanaka-local/cohort.csv
```

Replace placeholders only after inspecting the real object and verifying
its metadata against the paper. The published cohort has 31 donors and
73,941 nuclei; adult cell-type filtering and minimum cells per group can
reduce coverage. Inspect reports aggregate donor counts, cell types,
features, all-zero rows, and the age range without individual identifiers.
Use this only during dataset development, not to tune on an external
test cohort. The real adapter and its exact column mapping remain untested.
The adapter uses log1p CPM after raw-count summation; this is not the
published clock's identical processing.

## 3. Lock the cohort and evaluation

```bash
python src/yamanaka_state_v2.py audit-template --input yamanaka-local/cohort.csv --out yamanaka-local/audit.json
python src/yamanaka_state_v22.py ready --input yamanaka-local/cohort.csv --audit yamanaka-local/audit.json --out yamanaka-local/readiness.json
```

Complete the generated audit before running ready: confirm authorization,
donor independence, adult tissue/region, gene and cell-label mapping,
QC and confounders. Audit includes input hash, seed and holdout study.
Do not mark an item true without verification. For an external study,
harmonize using v0.2.1 and lock the same --holdout-study value in every
command. Candidate sources include GSE254569, the Velmeshev collection
and SEA-AD PFC; none has been approved for this project yet.

The gate blocks insufficient donor counts, ineligible cell types,
all-zero training rows, and inadequate calibration/test representation.
It reports per-type train/calibration/test sizes and warns when the
neural network or finite uncertainty intervals are ineligible. It does
not fit models or score external test accuracy. A ready result means
eligible for exploratory training, not validated scientific performance.

## 4. Explicit training only

After the full engineering suite and data review pass, run:

```bash
python src/yamanaka_state_v22.py train --input yamanaka-local/cohort.csv --audit yamanaka-local/audit.json --out yamanaka-local/run-001
python src/yamanaka_state_v2.py verify --input yamanaka-local/cohort.csv --run yamanaka-local/run-001
```

The new entrypoint reruns readiness and a synthetic smoke test before
delegating to v0.2 training. Output retains the v0.2 checkpoint/report
schema. Existing v0.2 commands remain available and do not automatically
use the new readiness gate. Run the full unit suite separately.
Use one frozen outer split per scientific evaluation. Do not tune on
test scores. The 31-donor cohort is appropriate for exploratory classical
models, not the neural candidate gated at 100 training donors per type.

## Remaining blockers

Actual data inventory, acquisition, real RDS metadata and adapter
compatibility, completed human data audit, and independent replication
must still be verified. The reference-style benchmark is not exact
published-clock replication. No cellular-health, intervention or
clinical predictive accuracy is claimed. No real biological training
was run in this release.
