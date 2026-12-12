"""Yamanaka Cell State v0.1: observational brain aging baseline.

Train cell-type-specific ridge regressions on donor-level expression.
No intervention simulation, clinical inference, or causal interpretation.
Run: python src/yamanaka_state.py --help
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

META = ("donor_id", "study_id", "age", "cell_type")
VERSION = "0.1.0"


def load_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(META).issubset(fields):
            raise ValueError("CSV must have unique columns: " + ", ".join(META))
        genes = [x for x in fields if x.startswith("gene:")]
        if not genes or any(x not in META and x not in genes for x in fields):
            raise ValueError("Only metadata and gene:<stable_id> columns are permitted")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty data")
    donor = np.array([r["donor_id"].strip() for r in rows])
    study = np.array([r["study_id"].strip() for r in rows])
    cell = np.array([r["cell_type"].strip() for r in rows])
    age = np.array([float(r["age"]) for r in rows])
    x = np.array([[float(r[g]) for g in genes] for r in rows], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(age).all():
        raise ValueError("Nonfinite measurements")
    if np.any((age < 18) | (age > 120)):
        raise ValueError("v0.1 supports adult donor ages 18-120 only")
    seen, donor_meta = set(), {}
    for d, s, a, c in zip(donor, study, age, cell):
        if not d or not s or not c:
            raise ValueError("Missing metadata")
        if (d, c) in seen:
            raise ValueError("Duplicate donor/cell type; aggregate pseudobulk first")
        seen.add((d, c))
        if d in donor_meta and donor_meta[d] != (s, a):
            raise ValueError("Donor IDs must be globally unique and metadata consistent")
        donor_meta[d] = (s, a)
    return genes, x, donor, study, age, cell


def split_donors(donor, study, seed, holdout=None):
    rng = np.random.default_rng(seed)
    ids = np.unique(donor)
    if holdout:
        test = np.unique(donor[study == holdout])
        pool = np.setdiff1d(ids, test)
        if len(test) < 3 or len(pool) < 10:
            raise ValueError("Study holdout needs >=3 test and >=10 remaining donors")
        pool = rng.permutation(pool)
        cut = max(5, int(len(pool) * .65))
        train, cal = pool[:cut], pool[cut:]
    else:
        if len(ids) < 15:
            raise ValueError("Need at least 15 independent adult donors")
        ids = rng.permutation(ids)
        cut = int(len(ids) * .50)
        cut2 = int(len(ids) * .80)
        train, cal, test = ids[:cut], ids[cut:cut2], ids[cut2:]
    parts = [set(p.tolist()) for p in (train, cal, test)]
    assert not any(parts[i] & parts[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    return train, cal, test


def fit_ridge(x, y, alpha):
    """Train-only scaling, intercept and dual ridge for wide expression data."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = z.T @ np.linalg.solve(z @ z.T + alpha * np.eye(len(z)), y - intercept)
    return mean, scale, coef, intercept


def predict(x, model):
    mean, scale, coef, intercept = model
    return (x - mean) / scale @ coef + intercept


def scores(y, p):
    return {"n": int(len(y)), "mae_years": float(np.abs(y-p).mean()),
            "rmse_years": float(np.sqrt(np.mean((y-p)**2))),
            "bias_years": float((p-y).mean())}


def conformal(residuals, coverage=.90):
    """Finite-sample split-conformal radius; unavailable if too few donors."""
    values = sorted(residuals)
    k = math.ceil((len(values) + 1) * coverage)
    return float(values[k-1]) if 0 < k <= len(values) else None


def run(path, out, seed=42, alpha=10., holdout=None, synthetic=False):
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    genes, x, donor, study, age, cell = load_table(path)
    train, cal, test = split_donors(donor, study, seed, holdout)
    tr, ca, te = [np.isin(donor, part) for part in (train, cal, test)]
    preds = np.full(len(age), np.nan)
    baseline = np.full(len(age), np.nan)
    arrays = {}
    model_types, skipped = [], []
    for c in sorted(set(cell)):
        mask = tr & (cell == c)
        if mask.sum() < 5 or np.ptp(age[mask]) == 0:
            skipped.append(str(c))
            continue
        m = fit_ridge(x[mask], age[mask], alpha)
        key = "type_" + str(len(model_types))
        model_types.append({"cell_type": str(c), "key": key,
                            "n_train": int(mask.sum())})
        for suffix, value in zip(("mean", "scale", "coef", "intercept"), m):
            arrays[key + "_" + suffix] = np.asarray(value)
        evaluation = (ca | te) & (cell == c)
        preds[evaluation] = predict(x[evaluation], m)
        baseline[evaluation] = m[3]
    valid = np.isfinite(preds)
    # Each calibration donor contributes one maximum residual, not one per cell.
    residuals = [np.max(np.abs(preds[m] - age[m]))
                 for d in cal if (m := (ca & valid & (donor == d))).any()]
    radius = conformal(residuals)
    report = {
        "version": VERSION, "synthetic": bool(synthetic),
        "input_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "seed": seed, "alpha": alpha, "held_out_study": holdout,
        "split_counts": {"train": len(train), "calibration": len(cal), "test": len(test)},
        "n_features": len(genes), "modeled_cell_types": model_types,
        "skipped_cell_types": skipped, "calibration_donors": len(residuals),
        "nominal_coverage": .90, "interval_radius_years": radius,
        "test_by_cell_type": {},
        "interpretation": "Chronological age association, not biological health, "
                          "causation, rejuvenation, or neuronal survival."
    }
    for c in sorted(set(cell)):
        m = te & valid & (cell == c)
        if m.any():
            report["test_by_cell_type"][str(c)] = {
                "ridge": scores(age[m], preds[m]),
                "train_mean_baseline": scores(age[m], baseline[m])}
    # Macro-average by donor so donors with more cell types do not dominate.
    donor_mae, donor_baseline, joint_covered = [], [], []
    for d in test:
        m = te & valid & (donor == d)
        if m.any():
            err = np.abs(age[m] - preds[m])
            donor_mae.append(float(err.mean()))
            donor_baseline.append(float(np.abs(age[m] - baseline[m]).mean()))
            if radius is not None:
                joint_covered.append(bool(np.max(err) <= radius))
    if not donor_mae:
        raise ValueError("No evaluable test donors")
    report["test_donor_macro_mae_years"] = float(np.mean(donor_mae))
    report["test_donor_macro_baseline_mae_years"] = float(np.mean(donor_baseline))
    report["test_donors_scored"] = len(donor_mae)
    report["test_joint_interval_coverage"] = (
        float(np.mean(joint_covered)) if joint_covered else None)
    # Descriptive comparison of held-out age residuals across matched donors.
    # Correlation alone is NOT evidence of cell-to-cell influence.
    pairs = []
    for i, a in enumerate(model_types):
        for b in model_types[i+1:]:
            aa = {d: float(p-y) for d, p, y in zip(
                donor[te & valid & (cell == a["cell_type"])],
                preds[te & valid & (cell == a["cell_type"])],
                age[te & valid & (cell == a["cell_type"])])}
            bb = {d: float(p-y) for d, p, y in zip(
                donor[te & valid & (cell == b["cell_type"])],
                preds[te & valid & (cell == b["cell_type"])],
                age[te & valid & (cell == b["cell_type"])])}
            common = sorted(aa.keys() & bb.keys())
            if len(common) < 5:
                continue
            u, v = [aa[d] for d in common], [bb[d] for d in common]
            r = float(np.corrcoef(u, v)[0, 1]) if np.std(u) and np.std(v) else None
            pairs.append({"cell_types": [a["cell_type"], b["cell_type"]],
                          "n_matched_donors": len(common), "pearson_residual_r": r})
    report["descriptive_residual_pairs"] = pairs
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "weights.npz", **arrays)
    (out / "model.json").write_text(json.dumps({
        "version": VERSION, "features": genes, "cell_types": model_types,
        "synthetic": bool(synthetic), "interval_radius_years": radius
    }, indent=2), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                    encoding="utf-8")
    return report


def smoke(out):
    """Synthetic engineering test, never scientific evidence."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "synthetic.csv"
    rng = np.random.default_rng(7)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([*META, "gene:toy1", "gene:toy2", "gene:toy3"])
        for i, age in enumerate(np.linspace(20, 90, 80)):
            for j, cell in enumerate(("neuron", "astrocyte", "microglia")):
                writer.writerow([f"toy{i}", "synthetic", age, cell,
                                 age / 20 + rng.normal(0, .10) + j,
                                 -age / 30 + rng.normal(0, .12),
                                 rng.normal()])
    r = run(path, out, alpha=1., synthetic=True)
    assert r["test_donor_macro_mae_years"] < r["test_donor_macro_baseline_mae_years"]
    assert r["test_donors_scored"] == r["split_counts"]["test"]
    assert r["interval_radius_years"] is not None
    assert len(r["test_by_cell_type"]) == 3
    assert conformal([1, 2, 3]) is None
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--input", required=True)
    t.add_argument("--out", default="model/yamanaka-state-v0.1")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--alpha", type=float, default=10.)
    t.add_argument("--holdout-study")
    s = sub.add_parser("smoke")
    s.add_argument("--out", default="model/yamanaka-state-smoke")
    a = p.parse_args()
    r = smoke(a.out) if a.command == "smoke" else run(
        a.input, a.out, a.seed, a.alpha, a.holdout_study)
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
