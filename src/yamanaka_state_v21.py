"""Yamanaka v0.2.1: dataset contracts, reference benchmarking and evidence graphs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import yamanaka_state_v2 as base

VERSION = "0.2.1"
ROOT = Path(__file__).resolve().parents[1]


def harmonize(paths, feature_file, output, modality="rna"):
    """Align to a preregistered feature list; never infer missing values."""
    genes = [s.strip() for s in Path(feature_file).read_text().splitlines() if s.strip()]
    if len(genes) < 2 or len(genes) != len(set(genes)):
        raise ValueError("Feature list must have at least two unique identifiers")
    if any(not g.startswith("gene:") for g in genes):
        raise ValueError("Use gene:<stable_id> columns (gene:cg... for methylation)")
    if modality not in ("rna", "methylation"):
        raise ValueError("Unknown modality")
    if modality == "methylation" and any(not g.startswith("gene:cg") for g in genes):
        raise ValueError("Methylation requires explicit CpG probe IDs")
    output = Path(output)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(output)
    data, seen, fingerprints = [], set(), []
    for path in paths:
        source_genes, X, donor, study, age, cell = base.strict_table(path)
        index = {g:i for i,g in enumerate(source_genes)}
        if not set(genes) <= index.keys():
            raise ValueError("Missing preregistered features in " + str(path))
        selected = X[:, [index[g] for g in genes]]
        if modality == "methylation" and np.any((selected < 0) | (selected > 1)):
            raise ValueError("Expected measured beta values in [0,1]")
        for d,s,a,c,row in zip(donor, study, age, cell, selected):
            if (d,c) in seen:
                raise ValueError("Duplicate donor/cell across sources")
            seen.add((d,c))
            data.append([d,s,a,c,*row.tolist()])
        fingerprints.append(base.digest(path))
    if not data:
        raise ValueError("No samples")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([*base.META,*genes])
            w.writerows(sorted(data, key=lambda r:(r[0],r[3])))
        base.strict_table(output)
        manifest = {"version":VERSION,"modality":modality,
                    "input_sha256":fingerprints,"output_sha256":base.digest(output),
                    "feature_list_sha256":base.digest(feature_file),"rows":len(data),
                    "warning":"Cross-study donor identity, units, region, labels and batch "
                              "comparability require manual audit. Modalities must stay separate."}
        base.write_json(manifest_path, manifest)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return manifest


def neural(seed=42, k=16):
    """Small from-scratch CPU MLP, standardized inputs and targets."""
    return Pipeline([("select",base.SelectGenes(k)),("scale",StandardScaler()),
        ("model",TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=(8,), activation="tanh",
                 solver="lbfgs", alpha=10., max_iter=2000, max_fun=20000,
                 random_state=seed), transformer=StandardScaler()))])


def reference_benchmark(path, audit, seed=42, holdout=None, synthetic=False):
    """Compare locked reference-style ElasticNet, median and eligible MLP.

    This is a protocol-inspired comparison on identical donor folds, NOT
    a reproduction of the published Glmnet clock or its reported scores.
    No outer test donor enters the benchmark's development folds.
    """
    data, splits, info = base.preflight(path, seed, holdout, audit, synthetic)
    genes,X,donor,study,age,cell = data
    tr = np.isin(donor,splits[0])
    te = np.isin(donor,splits[2])
    rows = {}
    with threadpool_limits(limits=1):
        for c,status in info["training_cell_types"].items():
            if status != "eligible":
                continue
            t,v = tr & (cell==c),te & (cell==c)
            if not v.any():
                continue
            x,y = X[t],age[t]
            folds = list(KFold(5,shuffle=True,random_state=seed).split(x))
            # Fixed reference-style models; same folds for all candidates.
            factories = {"median":lambda:base.make_model(("median",1,None),seed),
                         "elasticnet_reference_style":lambda:base.make_model(
                             ("elasticnet",256,.1),seed)}
            if len(y)>=100:
                factories["small_mlp"] = lambda:neural(seed)
            result = {"train_donors":len(y),"test_donors":int(v.sum()),"models":{},
                      "mlp_eligible":len(y)>=100}
            fitted = {}
            for name,factory in factories.items():
                try:
                    pred = np.empty(len(y))
                    for a,b in folds:
                        m=base.fit_checked(factory(),x[a],y[a])
                        pred[b]=base.finite_prediction(m,x[b])
                    fitted[name]=base.fit_checked(factory(),x,y)
                    result["models"][name]={"development_cv":base.scores(y,pred)}
                except (ValueError, FloatingPointError, np.linalg.LinAlgError,
                        base.ConvergenceWarning) as exc:
                    result["models"][name]={"failure":type(exc).__name__}
            for name,m in fitted.items():
                result["models"][name]["outer_test"]=base.scores(
                    age[v],base.finite_prediction(m,X[v]))
            rows[c]=result
    if not rows:
        raise ValueError("No evaluable types")
    return {"version":VERSION,"synthetic":synthetic,"input_sha256":info["input_sha256"],
            "seed":seed,"holdout":holdout,"reference":json.loads(
                (ROOT/"data/yamanaka/reference_clock.json").read_text()),
            "comparison":"same Yamanaka folds, not published-cohort replication",
            "cell_types":rows}


def evidence_graph(report_path):
    """Build a typed, undirected association graph from v0.2 results."""
    report=base.read_json(report_path)
    if report.get("version")!="0.2.0":
        raise ValueError("Expected a v0.2 state report")
    nodes,edges={},[]
    for cell,detail in report["selection"].items():
        cid="cell:"+cell
        nodes[cid]={"id":cid,"kind":"cell_type","label":cell}
        explanation=detail["explanation"]
        if explanation["kind"]!="standardized_association_not_causal":
            continue
        for f in explanation["features"]:
            gid=f["gene"]
            nodes[gid]={"id":gid,"kind":"feature","label":gid}
            edges.append({"source":gid,"target":cid,"kind":"age_model_coefficient",
                          "weight":f["coefficient"],"directed":False,
                          "evidence":"training_model_association"})
    for p in report["age_adjusted_associations"]["pairs"]:
        if p["age_adjusted_residual_r"] is not None:
            a,b=p["cell_types"]
            edges.append({"source":"cell:"+a,"target":"cell:"+b,
                          "kind":"age_adjusted_residual_correlation",
                          "weight":p["age_adjusted_residual_r"],"n":p["n"],
                          "directed":False,"evidence":"held_out_observational"})
    return {"version":VERSION,"synthetic":report["synthetic"],
            "report_sha256":base.digest(report_path),"nodes":list(nodes.values()),
            "edges":edges,"warning":"Statistical associations, not molecular interactions "
                                      "or causal relationships. No health simulation."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    h=sub.add_parser("harmonize")
    h.add_argument("--input",nargs="+",required=True)
    h.add_argument("--features",required=True)
    h.add_argument("--out",required=True)
    h.add_argument("--modality",choices=["rna","methylation"],default="rna")
    b=sub.add_parser("benchmark")
    b.add_argument("--input",required=True)
    b.add_argument("--audit",required=True)
    b.add_argument("--seed",type=int,default=42)
    b.add_argument("--holdout-study")
    b.add_argument("--out",required=True)
    g=sub.add_parser("graph")
    g.add_argument("--report",required=True)
    g.add_argument("--out",required=True)
    a=p.parse_args()
    if a.command=="harmonize":
        result=harmonize(a.input,a.features,a.out,a.modality)
    else:
        if Path(a.out).exists():
            raise FileExistsError(a.out)
        result=(reference_benchmark(a.input,base.read_json(a.audit),a.seed,a.holdout_study)
                if a.command=="benchmark" else evidence_graph(a.report))
        base.write_json(a.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
