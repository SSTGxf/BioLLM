# Yamanaka State v0.2

## Scope

Observational adult brain transcriptomic age prediction and exploratory
neuron/glia residual associations. This version is a classical machine
learning research engine trained from scratch, not a neural simulator.
It does not estimate cellular health or biological rejuvenation.
See [the research question and CSV contract](YAMANAKA-STATE.md).

## Installation and pre-training engineering checks

Run from the repository root with Python 3.11 recommended:

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p test_yamanaka_state_v2.py -v
python src/yamanaka_state_v2.py smoke
```

The tests exercise malformed input, donor and study isolation,
train-only feature selection, audit locking, synthetic learning,
random-label controls, repeated training, checkpoint integrity and
cross-process restoration. GitHub Actions runs on Windows and Linux.
The smoke fixture is not evidence of biological performance.

## Model design

- One independent model per sufficiently represented cell type.
- Four-fold internal training-only cross-validation compares median
  baseline, ridge and ElasticNet; histogram gradient boosting is only
  considered when at least 60 training donors exist for that type.
- Feature ranking, standardization and fitting repeat inside each
  training fold. Candidates with convergence or numerical failures
  are recorded. Median baseline can legitimately win.
- The outer test is not used for feature or hyperparameter selection.
- Permuted training labels repeat model selection as a diagnostic.
  Five permutations are a fast engineering default, not an adequate
  scientific significance test. Freeze a larger permutation plan before
  any formal analysis. Permutations here are within cell type; no pooled
  cross-type significance claim is supported.
- Held-out donor macro MAE, per-type MAE/RMSE/bias and median baseline
  comparisons are reported, including unscored rows and types.
- Split-conformal intervals use donor-wise maximum errors. Insufficient
  calibration returns null; external distribution shift can invalidate
  nominal coverage. No assertion of clinical confidence.
- Linear model coefficients describe associations, not biological causes.
- Residual associations use calibration-only linear age-bias correction
  and at least ten matched test donors. Remaining confounding, nonlinear
  age effects, sampling and multiple testing limit interpretation.
- A saved checkpoint is reloaded and predictions compared before
  publishing the run directory. Inputs, environment versions and
  checkpoint checksums are recorded. Never load untrusted joblib files;
  checksums detect corruption, not malicious replacement of a whole run.

## Real dataset readiness

Prepare a consistent adult donor-by-cell-type pseudobulk CSV with
`data/prepare_yamanaka_state.py` or a verified equivalent. This optional
H5AD adapter requires anndata and scipy. It has not yet been validated
against the intended real dataset.

Create a fingerprint-bound audit template:

```bash
python src/yamanaka_state_v2.py audit-template --input data/yamanaka/adult_brain.csv --out audit.json
```

Review the data source, rights, cohort region, age metadata, donor
overlap, QC, gene ID harmonization, cell labels and confounders.
Document a frozen evaluation plan. Change the audit confirmations
from false to true only when actually verified; the engine checks the
attestations, not the underlying provenance independently.
For a study-level holdout, add the same `--holdout-study study_b`
and `--seed` options to the audit-template, preflight and train commands.
Use a truly independent study for scientific validation.

```bash
python src/yamanaka_state_v2.py preflight --input data/yamanaka/adult_brain.csv --audit audit.json
python src/yamanaka_state_v2.py train --input data/yamanaka/adult_brain.csv --audit audit.json --out model/yamanaka-state-v0.2
python src/yamanaka_state_v2.py verify --run model/yamanaka-state-v0.2 --input data/yamanaka/adult_brain.csv
```

The training command automatically runs a synthetic smoke gate,
then validates the audit and data. Run the full unit suite separately
before starting a real-data run. At least 12 training, 5 calibration and
5 outer test donors are required overall, and each modeled cell type
needs at least 12 training donors. Those minima are engineering
thresholds, not adequate sample size for every research question.

Do not repeatedly tune against the outer test, publish private donor
metadata, or compare scores from different splits as if they were
the same benchmark. A failed scientific hypothesis is a result, not
an engineering failure.

## Deferred

Actual cohort acquisition/compatibility, published-clock benchmarking,
independent replication, covariate-aware inference, formal multiple-test
correction, robust cross-study harmonization and a locked external
evaluation service are pending. A knowledge graph, neural networks,
cell identity/function targets and other biological modalities need
additional measured data and validation. No therapeutic simulator or
clinical prediction is implemented. No real-data results are claimed.

The original protein model, Sinclair and v0.1 commands remain intact.
