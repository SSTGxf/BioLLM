"""Yamanaka State v0.2: reproducible observational brain-aging research.

Only adult donor-level age association is modeled. No treatment, clinical,
cellular function, or causal prediction. Run with Python 3.10+.
"""
import argparse
import csv
import hashlib
import json
import platform
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from yamanaka_state import load_table, split_donors, conformal, scores, META

VERSION = "0.2.0"
AUDIT_FIELDS = ("authorized_data", "donor_overlap_checked", "adult_brain_region_checked",
                "cell_labels_harmonized", "gene_ids_harmonized", "qc_documented",
                "features_fixed_without_test", "confounders_documented",
                "external_test_not_previously_used")
MIN_TRAIN = 12
MIN_CAL = 5
MIN_TEST = 5


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")


def strict_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if any(not g.strip() or g != g.strip() for g in header):
            raise ValueError("Blank or whitespace-padded headers")
        if any(g.startswith("gene:") and not g[5:].strip() for g in header):
            raise ValueError("Empty gene identifier")
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Invalid CSV width at line {line}")
    genes, x, donor, study, age, cell = load_table(path)
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1e6:
        raise ValueError("Invalid expression scale")
    if len(genes) < 2:
        raise ValueError("At least two features required")
    order = np.lexsort((cell, donor))
    return genes, x[order], donor[order], study[order], age[order], cell[order]


def validate_audit(audit, fingerprint, seed, holdout):
    if not isinstance(audit, dict) or audit.get("input_sha256") != fingerprint:
        raise ValueError("Audit must match the exact SHA256 of the input CSV")
    if audit.get("seed") != seed or "holdout_study" not in audit or audit["holdout_study"] != holdout:
        raise ValueError("Audit must lock seed and held-out study")
    missing = [k for k in AUDIT_FIELDS if audit.get(k) is not True]
    if missing:
        raise ValueError("Unconfirmed audit items: " + ", ".join(missing))
    for key in ("source_reference", "qc_notes", "confounder_notes", "evaluation_plan"):
        if not isinstance(audit.get(key), str) or not audit[key].strip():
            raise ValueError("Audit requires nonempty " + key)


def preflight(path, seed=42, holdout=None, audit=None, synthetic=False):
    fingerprint = digest(path)
    if not synthetic:
        if audit is None:
            raise ValueError("Real data require a completed --audit JSON")
        validate_audit(audit, fingerprint, seed, holdout)
    data = strict_table(path)
    if digest(path) != fingerprint:
        raise ValueError("Input changed during preflight")
    genes, x, donor, study, age, cell = data
    train, cal, test = split_donors(donor, study, seed, holdout)
    parts = [set(p.tolist()) for p in (train, cal, test)]
    if any(parts[i] & parts[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("Donor leakage")
    if min(len(train) / MIN_TRAIN, len(cal) / MIN_CAL, len(test) / MIN_TEST) < 1:
        raise ValueError("Need at least 12 training, 5 calibration and 5 test donors")
    if holdout and (np.any(study[np.isin(donor, train)] == holdout) or
                    np.any(study[np.isin(donor, cal)] == holdout)):
        raise RuntimeError("Study leakage")
    eligible = {}
    tr = np.isin(donor, train)
    for c in sorted(set(cell[tr])):
        m = tr & (cell == c)
        if m.sum() < MIN_TRAIN:
            eligible[str(c)] = "insufficient_training_donors"
        elif len(np.unique(age[m])) < 4:
            eligible[str(c)] = "insufficient_age_variation"
        elif not np.any(np.ptp(x[m], axis=0) > 1e-10):
            eligible[str(c)] = "constant_training_features"
        else:
            eligible[str(c)] = "eligible"
    if "eligible" not in eligible.values():
        raise ValueError("No eligible cell types")
    report = {"input_sha256": fingerprint, "n_features": len(genes),
              "n_rows": len(x), "split_counts": dict(zip(
                  ("train", "calibration", "test"), map(len, (train, cal, test)))),
              "held_out_study": holdout, "training_cell_types": eligible,
              "synthetic": synthetic, "seed": seed,
              "audit_status": "synthetic" if synthetic else "user_attested",
              "audit_sha256": None if synthetic else hashlib.sha256(
                  json.dumps(audit, sort_keys=True).encode()).hexdigest()}
    return data, (train, cal, test), report


class SelectGenes(BaseEstimator, TransformerMixin):
    """Rank absolute training-fold correlation; never inspect other folds."""
    def __init__(self, k=64):
        self.k = k

    def fit(self, X, y):
        z = X - X.mean(axis=0)
        target = y - np.mean(y)
        denom = np.linalg.norm(z, axis=0) * np.linalg.norm(target)
        score = np.divide(np.abs(z.T @ target), denom,
                          out=np.zeros(X.shape[1]), where=denom > 1e-12)
        self.indices_ = np.argsort(-score, kind="stable")[:min(self.k, X.shape[1])]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count mismatch")
        return X[:, self.indices_]


def candidates(n):
    out = [("median", 1, None)]
    for k in (16, 64, 256):
        for alpha in (1., 10., 100.):
            out.append(("ridge", k, alpha))
        for alpha in (.1, 1.):
            out.append(("elasticnet", k, alpha))
    # Nonlinear model is deliberately disabled for very small cohorts.
    if n >= 60:
        for k in (16, 64):
            out.append(("hist_gradient_boosting", k, None))
    return out


def make_model(spec, seed):
    name, k, alpha = spec
    if name == "median":
        return Pipeline([("model", DummyRegressor(strategy="median"))])
    if name == "ridge":
        model = Ridge(alpha=alpha, solver="svd")
    elif name == "elasticnet":
        model = ElasticNet(alpha=alpha, l1_ratio=.5, max_iter=50000,
                           tol=1e-5, selection="cyclic")
    elif name == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7,
                     min_samples_leaf=5, l2_regularization=1.,
                     early_stopping=False, random_state=seed)
    else:
        raise ValueError("Unknown architecture")
    return Pipeline([("select", SelectGenes(k)), ("scale", StandardScaler()),
                     ("model", model)])


def fit_checked(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)
    return model


def finite_prediction(model, X):
    p = np.asarray(model.predict(X), dtype=np.float64)
    if p.shape != (len(X),) or not np.isfinite(p).all():
        raise ValueError("Invalid model output")
    return p


def select_model(X, y, seed):
    """All model and feature selection is confined to the outer training set."""
    folds = list(KFold(n_splits=4, shuffle=True, random_state=seed).split(X))
    results = []
    for spec in candidates(len(y)):
        try:
            pred = np.empty(len(y))
            for a, b in folds:
                m = fit_checked(make_model(spec, seed), X[a], y[a])
                pred[b] = finite_prediction(m, X[b])
            mae = float(np.mean(np.abs(pred - y)))
            if not np.isfinite(mae):
                raise ValueError("Nonfinite CV loss")
            results.append({"spec": list(spec), "mae": mae})
        except (ValueError, FloatingPointError, ConvergenceWarning,
                np.linalg.LinAlgError) as exc:
            results.append({"spec": list(spec), "mae": None,
                            "failure": type(exc).__name__})
    valid = sorted((r for r in results if r["mae"] is not None),
                   key=lambda r: r["mae"])
    if not valid:
        raise RuntimeError("All candidate models failed")
    # Confirm the winner can fit the complete outer training partition.
    for row in valid:
        try:
            model = fit_checked(make_model(row["spec"], seed), X, y)
            finite_prediction(model, X)
            return model, row, results
        except (ValueError, FloatingPointError, ConvergenceWarning,
                np.linalg.LinAlgError) as exc:
            row["refit_failure"] = type(exc).__name__
    raise RuntimeError("All candidate refits failed")


def explain(model, genes):
    if "select" not in model.named_steps:
        return {"kind": "baseline", "features": []}
    idx = model.named_steps["select"].indices_
    estimator = model.named_steps["model"]
    if hasattr(estimator, "coef_"):
        coef = np.ravel(estimator.coef_)
        rank = np.argsort(-np.abs(coef), kind="stable")[:20]
        return {"kind": "standardized_association_not_causal",
                "features": [{"gene": genes[idx[i]], "coefficient": float(coef[i])}
                             for i in rank]}
    return {"kind": "selected_features_not_importance",
            "features": [genes[i] for i in idx[:20]]}


def permute_donor_ages(donor, age, seed):
    ids, first = np.unique(donor, return_index=True)
    values = np.random.default_rng(seed).permutation(age[first])
    lookup = dict(zip(ids, values))
    return np.array([lookup[d] for d in donor])


def negative_control(X, y, seed, permutations):
    """Repeat the entire selection procedure with permuted training labels."""
    if permutations == 0:
        return None
    gains = []
    for i in range(permutations):
        perm = np.random.default_rng(seed + 1000 + i).permutation(y)
        _, winner, rows = select_model(X, perm, seed)
        baseline = rows[0]["mae"]
        gains.append(float(baseline - winner["mae"]))
    return gains


def age_adjusted_pairs(donor, age, cell, ca, te, predictions):
    """Fit age-bias correction on calibration donors, evaluate on test donors."""
    corrected, notes = {}, {}
    for c in sorted(set(cell[ca])):
        m = ca & (cell == c) & np.isfinite(predictions)
        if m.sum() < 8 or np.ptp(age[m]) < 10:
            notes[str(c)] = "insufficient_calibration_age_span"
            continue
        design = np.column_stack((np.ones(m.sum()), age[m] / 100.))
        beta = np.linalg.lstsq(design, predictions[m] - age[m], rcond=None)[0]
        v = te & (cell == c) & np.isfinite(predictions)
        residual = predictions[v] - age[v] - beta[0] - beta[1] * age[v] / 100.
        corrected[str(c)] = dict(zip(donor[v], residual))
    pairs = []
    types = sorted(corrected)
    for i, a in enumerate(types):
        for b in types[i+1:]:
            common = sorted(corrected[a].keys() & corrected[b].keys())
            if len(common) < 10:
                continue
            u = np.array([corrected[a][d] for d in common])
            v = np.array([corrected[b][d] for d in common])
            r = float(np.corrcoef(u, v)[0, 1]) if min(u.std(), v.std()) > 1e-10 else None
            pairs.append({"cell_types": [a, b], "n": len(common),
                          "age_adjusted_residual_r": r})
    return {"pairs": pairs, "skipped": notes,
            "warning": "Exploratory linear age adjustment only; technical and "
                       "biological confounders remain. Not evidence of causation."}


def run(path, out, seed=42, holdout=None, audit=None, synthetic=False,
        permutations=5):
    if not 0 <= permutations <= 100:
        raise ValueError("Permutations must be in [0,100]")
    if not synthetic and permutations < 5:
        raise ValueError("Real runs require at least five negative-control permutations")
    out = Path(out)
    if out.exists():
        raise FileExistsError("Output directory exists; use a new run directory")
    data, splits, report = preflight(path, seed, holdout, audit, synthetic)
    genes, X, donor, study, age, cell = data
    train, cal, test = splits
    tr, ca, te = [np.isin(donor, d) for d in splits]
    predictions = np.full(len(age), np.nan)
    baseline = np.full(len(age), np.nan)
    models, details = {}, {}
    with threadpool_limits(limits=1):
        for c, status in report["training_cell_types"].items():
            if status != "eligible":
                continue
            t = tr & (cell == c)
            Xtr, ytr = X[t], age[t]
            m, winner, rows = select_model(Xtr, ytr, seed)
            models[c] = m
            median = float(np.median(ytr))
            # All controls and selection finish before scoring any outer test.
            null = negative_control(Xtr, ytr, seed, permutations)
            gain = rows[0]["mae"] - winner["mae"]
            details[c] = {"winner": winner, "cv_candidates": rows,
                          "train_donors": int(t.sum()), "baseline_median": median,
                          "explanation": explain(m, genes),
                          "cv_gain_over_median": gain, "permuted_cv_gains": null,
                          "permutation_diagnostic_p": (
                              (1 + sum(v >= gain for v in null)) / (1 + len(null))
                              if null else None)}
        # Calibration and outer test have not participated in selection.
        for c, m in models.items():
            v = (ca | te) & (cell == c)
            if v.any():
                predictions[v] = finite_prediction(m, X[v])
                baseline[v] = details[c]["baseline_median"]
    valid = np.isfinite(predictions)
    residuals = [float(np.max(np.abs(predictions[m] - age[m])))
                 for d in cal if (m := (ca & valid & (donor == d))).any()]
    radius = conformal(residuals, .90)
    per_type = {}
    for c in sorted(set(cell[te])):
        m = te & valid & (cell == c)
        per_type[str(c)] = (
            {"model": scores(age[m], predictions[m]),
             "median_baseline": scores(age[m], baseline[m])}
            if m.any() else {"status": "unmodeled"})
    errors, base_errors, covered = [], [], []
    for d in test:
        m = te & valid & (donor == d)
        if m.any():
            err = np.abs(predictions[m] - age[m])
            errors.append(float(err.mean()))
            base_errors.append(float(np.abs(baseline[m] - age[m]).mean()))
            if radius is not None:
                covered.append(bool(np.max(err) <= radius))
    if not errors:
        raise ValueError("No scorable outer test donors")
    report.update({"version": VERSION, "selection": details,
                   "test_by_cell_type": per_type, "permutations": permutations,
                   "test_donor_macro_mae": float(np.mean(errors)),
                   "test_donor_macro_baseline_mae": float(np.mean(base_errors)),
                   "test_donors_scored": len(errors),
                   "test_rows_scored": int((te & valid).sum()),
                   "test_rows_total": int(te.sum()),
                   "calibration_donors_scored": len(residuals),
                   "nominal_interval_coverage": .90,
                   "interval_radius_years": radius,
                   "test_joint_coverage": float(np.mean(covered)) if covered else None,
                   "age_adjusted_associations": age_adjusted_pairs(
                       donor, age, cell, ca, te, predictions),
                   "environment": {"python": platform.python_version(),
                       "numpy": np.__version__, "sklearn": sklearn.__version__,
                       "joblib": joblib.__version__},
                   "interpretation": "Age association only. No health, identity, "
                                     "rejuvenation, survival, or causal inference."})
    out.parent.mkdir(parents=True, exist_ok=True)
    # Stage outputs beside destination; publish only after verified reload.
    with tempfile.TemporaryDirectory(prefix=".yamanaka-", dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        checkpoint = stage / "models.joblib"
        joblib.dump({"models": models, "genes": genes, "version": VERSION,
                     "synthetic": synthetic}, checkpoint, compress=3)
        restored = joblib.load(checkpoint)
        for c, model in models.items():
            m = tr & (cell == c)
            np.testing.assert_allclose(finite_prediction(model, X[m]),
                                       finite_prediction(restored["models"][c], X[m]),
                                       rtol=0, atol=1e-10)
        report["checkpoint_sha256"] = digest(checkpoint)
        report["checkpoint_reload_verified"] = True
        write_json(stage / "report.json", report)
        if out.exists():
            raise FileExistsError("Output appeared during run")
        stage.rename(out)
    return report


def fixture(path, seed=7, shuffled=False, n=90):
    rng = np.random.default_rng(seed)
    ages = np.linspace(20, 90, n)
    labels = rng.permutation(ages) if shuffled else ages
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*META, "gene:signal1", "gene:signal2", "gene:noise"])
        for i, a in enumerate(ages):
            for j, c in enumerate(("neuron", "astrocyte", "microglia")):
                w.writerow([f"toy{i}", "toy_a" if i % 3 else "toy_b",
                            labels[i], c, a / 20 + j + rng.normal(0, .07),
                            -a / 30 + rng.normal(0, .10), rng.normal()])


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "toy.csv"
        fixture(path)
        r = run(path, Path(tmp) / "run", synthetic=True, permutations=1)
        if not r["test_donor_macro_mae"] < .5 * r["test_donor_macro_baseline_mae"]:
            raise RuntimeError("Synthetic learning gate failed")
        if not r["checkpoint_reload_verified"] or r["test_rows_scored"] != r["test_rows_total"]:
            raise RuntimeError("Checkpoint or coverage gate failed")
        return {"status": "passed", "synthetic": True,
                "mae": r["test_donor_macro_mae"],
                "baseline_mae": r["test_donor_macro_baseline_mae"]}


def verify(run_dir, input_path):
    """Reload a trusted local checkpoint and independently repeat outer scoring."""
    run_dir = Path(run_dir)
    report = read_json(run_dir / "report.json")
    if report["version"] != VERSION or digest(input_path) != report["input_sha256"]:
        raise ValueError("Report version or input fingerprint mismatch")
    path = run_dir / "models.joblib"
    if digest(path) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    if report["environment"]["sklearn"] != sklearn.__version__:
        raise ValueError("Restore using the original scikit-learn version")
    payload = joblib.load(path)  # Never load an untrusted joblib file.
    genes, X, donor, study, age, cell = strict_table(input_path)
    if genes != payload["genes"] or payload["version"] != VERSION:
        raise ValueError("Checkpoint feature schema mismatch")
    _, _, test = split_donors(donor, study, report["seed"], report["held_out_study"])
    errors = []
    for d in test:
        per_donor = []
        for c, model in payload["models"].items():
            m = (donor == d) & (cell == c)
            if m.any():
                per_donor.extend(np.abs(finite_prediction(model, X[m]) - age[m]))
        if per_donor:
            errors.append(float(np.mean(per_donor)))
    actual = float(np.mean(errors))
    if not np.isclose(actual, report["test_donor_macro_mae"], rtol=0, atol=1e-8):
        raise RuntimeError("Restored prediction metric does not match")
    return {"status": "verified", "test_donor_macro_mae": actual,
            "checkpoint_sha256": report["checkpoint_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke")
    a = sub.add_parser("audit-template")
    a.add_argument("--input", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--holdout-study")
    v = sub.add_parser("verify")
    v.add_argument("--run", required=True, help="Trusted locally generated run directory")
    v.add_argument("--input", required=True, help="Original input CSV")
    for command in ("preflight", "train"):
        a = sub.add_parser(command)
        a.add_argument("--input", required=True)
        a.add_argument("--audit", required=True)
        a.add_argument("--seed", type=int, default=42)
        a.add_argument("--holdout-study")
        if command == "train":
            a.add_argument("--out", required=True)
            a.add_argument("--permutations", type=int, default=5)
    args = parser.parse_args()
    if args.command == "smoke":
        result = smoke()
    elif args.command == "verify":
        result = verify(args.run, args.input)
    elif args.command == "audit-template":
        if Path(args.out).exists():
            raise FileExistsError(args.out)
        result = {"input_sha256": digest(args.input), "seed": args.seed,
                  "holdout_study": args.holdout_study,
                  **{k: False for k in AUDIT_FIELDS},
                  "source_reference": "", "qc_notes": "",
                  "confounder_notes": "", "evaluation_plan": ""}
        write_json(args.out, result)
    else:
        audit = read_json(args.audit)
        if args.command == "preflight":
            _, _, result = preflight(args.input, args.seed, args.holdout_study, audit)
        else:
            # Engineering gate runs before the real-data fit.
            smoke()
            result = run(args.input, args.out, args.seed, args.holdout_study,
                         audit, permutations=args.permutations)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    # Keep custom estimator import paths stable for cross-process joblib reloads.
    from yamanaka_state_v2 import main as entrypoint
    entrypoint()
