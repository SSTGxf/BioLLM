"""Convert an annotated raw-count H5AD to the Yamanaka State CSV schema.

Requires anndata and scipy in addition to numpy. Dataset-specific column
names and mappings must be checked against the original study metadata.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--donor-column", required=True)
    p.add_argument("--age-column", required=True)
    p.add_argument("--cell-type-column", required=True)
    p.add_argument("--layer", required=True,
                   help="Raw counts layer name, or X if X contains raw counts")
    p.add_argument("--min-cells", type=int, default=30)
    a = p.parse_args()
    import anndata
    from scipy import sparse

    if a.min_cells < 1 or not a.study.strip():
        raise ValueError("Invalid study or minimum cell count")
    ad = anndata.read_h5ad(a.input)
    columns = [a.donor_column, a.age_column, a.cell_type_column]
    if not set(columns).issubset(ad.obs.columns):
        raise ValueError("Metadata column not found; inspect ad.obs.columns")
    matrix = ad.X if a.layer == "X" else ad.layers[a.layer]
    raw = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(raw).all() or (raw < 0).any() or not np.allclose(
            raw, np.rint(raw), atol=1e-5, rtol=0):
        raise ValueError("Expected finite nonnegative integer raw counts")
    genes = list(map(str, ad.var_names))
    if len(genes) != len(set(genes)):
        raise ValueError("Gene IDs must be unique; reconcile identifiers first")
    obs = ad.obs[columns]
    if obs.isna().any().any():
        raise ValueError("Missing metadata; resolve or exclude explicitly")
    groups, donor_ages = {}, {}
    for i, (donor, age, cell) in enumerate(obs.itertuples(index=False, name=None)):
        donor, cell, age = str(donor).strip(), str(cell).strip(), float(age)
        if not donor or not cell or not np.isfinite(age):
            raise ValueError("Invalid metadata")
        if donor in donor_ages and donor_ages[donor] != age:
            raise ValueError("Conflicting ages within donor")
        donor_ages[donor] = age
        if 18 <= age <= 120:
            groups.setdefault((donor, cell), []).append(i)
    if sparse.issparse(matrix):
        matrix = matrix.tocsr()
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["donor_id", "study_id", "age", "cell_type"] +
                        ["gene:" + g for g in genes])
        for (donor, cell), idx in sorted(groups.items()):
            if len(idx) < a.min_cells:
                continue
            totals = np.asarray(matrix[idx].sum(axis=0), dtype=np.float64).ravel()
            lib = totals.sum()
            if lib <= 0:
                continue
            expression = np.log1p(totals * 1e6 / lib)
            writer.writerow([a.study + ":" + donor, a.study, donor_ages[donor], cell]
                            + expression.tolist())
            count += 1
    if count == 0:
        path.unlink()
        raise ValueError("No eligible donor-cell-type groups")
    print(f"Wrote {count} adult donor-cell-type pseudobulks to {path}")


if __name__ == "__main__":
    main()
