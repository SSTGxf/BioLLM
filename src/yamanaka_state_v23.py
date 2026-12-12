"""Yamanaka v0.2.3: development-only confounding diagnostics for observational age.

No clinical, intervention or causal inference. One row per donor and cell
type; metadata sidecar contains one row per donor. Reports stay local.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

import yamanaka_state_v2 as base

VERSION = "0.2.3"
FIELDS = ("donor_id", "batch", "region", "sex", "disease")
FACTORS = FIELDS[1:]
MIN_TRAIN = 12
MIN_DONORS = 15
MODELS = ("median", "metadata_only", "expression_only", "metadata_plus_expression",
          "metadata_adjusted_expression")


def read_metadata(path, expected):
    records = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(FIELDS) or set(reader.fieldnames) != set(FIELDS):
            raise ValueError("Metadata must contain exactly: " + ", ".join(FIELDS))
        for row in reader:
            if None in row or any(v is None or not v.strip() for v in row.values()):
                raise ValueError("Missing or malformed metadata")
            row = {k: v.strip() for k,v in row.items()}
            d = row.pop("donor_id")
            if d in records:
                raise ValueError("Duplicate donor in metadata")
            if row["disease"] not in {"negative", "positive"}:
                raise ValueError("Disease must be explicitly mapped to negative/positive")
            if any(row[k].lower() in {"na","n/a","unknown","null","nan","none","."} for k in FACTORS):
                raise ValueError("Unresolved metadata value")
            records[d] = row
    if set(records) != set(expected):
        raise ValueError("Metadata donor IDs must match expression donors exactly")
    return records


def load(expression, metadata):
    hashes = (base.digest(expression),base.digest(metadata))
    genes,X,donor,study,age,cell = base.strict_table(expression)
    if len(set(study)) != 1:
        raise ValueError("v0.2.3 diagnostics require one development cohort; keep external test sealed")
    records = read_metadata(metadata, donor)
    M = np.array([[records[d][k] for k in FACTORS] for d in donor])
    if (base.digest(expression),base.digest(metadata)) != hashes:
        raise ValueError("Inputs changed during read")
    return genes,X,donor,study,age,cell,M,hashes


def audit_template(expression, metadata, region, seed=42):
    return {"version":VERSION,"input_sha256":base.digest(expression),
            "metadata_sha256":base.digest(metadata),"seed":seed,"holdout_study":None,
            "sensitivity_region":region,"development_only":False,
            "metadata_mapping_verified":False,
            **{k:False for k in base.AUDIT_FIELDS},
            "source_reference":"","qc_notes":"","confounder_notes":"","evaluation_plan":""}


def validate_audit(audit, hashes, region, seed):
    base.validate_audit(audit,hashes[0],seed,None)
    if (audit.get("version")!=VERSION or audit.get("metadata_sha256")!=hashes[1]
            or audit.get("sensitivity_region")!=region
            or audit.get("development_only") is not True
            or audit.get("metadata_mapping_verified") is not True):
        raise ValueError("Audit must lock metadata, region and development-only protocol")


def factor_summary(y, M):
    """Donor-level descriptive eta-squared; no individual ages or IDs."""
    total = float(np.sum((y-y.mean())**2))
    out = {}
    for j,k in enumerate(FACTORS):
        groups = np.unique(M[:,j])
        counts = [int(np.sum(M[:,j]==g)) for g in groups]
        between = sum(int(m.sum())*float((y[m].mean()-y.mean())**2)
                      for g in groups if (m:=M[:,j]==g).any())
        out[k] = {"levels":len(groups),"largest_group_fraction":max(counts)/len(y),
                  "eta_squared_age":float(np.clip(between/total,0,1)) if total>0 else None,
                  "small_groups":sum(n<5 for n in counts),
                  "groups":[{"level":str(g),"n":n,
                             "mean_age":float(y[M[:,j]==g].mean()) if n>=5 else None}
                            for g,n in zip(groups,counts)]}
    return out


def fold_predictions(Xtr,ytr,Mtr,Xte,Mte,seed):
    """All encoders, residualizers, selectors and scalers fit on training only."""
    enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    A=enc.fit_transform(Mtr)
    B=enc.transform(Mte)
    meta=Ridge(alpha=10.,solver="svd").fit(A,ytr)
    pm=meta.predict(B)
    expr=base.fit_checked(base.make_model(("ridge",64,10.),seed),Xtr,ytr)
    pe=base.finite_prediction(expr,Xte)
    selector=base.SelectGenes(64).fit(Xtr,ytr)
    scaler=StandardScaler().fit(selector.transform(Xtr))
    U=scaler.transform(selector.transform(Xtr))
    V=scaler.transform(selector.transform(Xte))
    combined=Ridge(alpha=10.,solver="svd").fit(np.column_stack([A,U]),ytr)
    pc=combined.predict(np.column_stack([B,V]))
    # Penalized residualization is descriptive; it cannot establish causality.
    nuisance=Ridge(alpha=10.,solver="svd").fit(A,Xtr)
    Rtr=Xtr-nuisance.predict(A)
    Rte=Xte-nuisance.predict(B)
    # Regress residual age on residual expression, then add metadata prediction.
    residual=base.fit_checked(base.make_model(("ridge",64,10.),seed),
                              Rtr,ytr-meta.predict(A))
    pa=pm+base.finite_prediction(residual,Rte)
    preds={"median":np.full(len(Xte),np.median(ytr)),"metadata_only":pm,
           "expression_only":pe,"metadata_plus_expression":pc,
           "metadata_adjusted_expression":pa}
    if any(not np.isfinite(p).all() for p in preds.values()):
        raise ValueError("Nonfinite model prediction")
    unknown=int(sum(any(row[j] not in enc.categories_[j] for j in range(len(FACTORS)))
                    for row in Mte))
    return preds,unknown


def batch_resampling(y, preds, batches, seed):
    """Descriptive cluster resampling of fixed OOF errors, not formal CIs."""
    levels = np.unique(batches)
    if len(levels) < 5:
        return {"status":"insufficient_batches","batches":len(levels)}
    names = ("expression_only","metadata_plus_expression","metadata_adjusted_expression")
    gains = np.column_stack([abs(preds["metadata_only"]-y)-abs(preds[k]-y) for k in names])
    sums = np.array([gains[batches==b].sum(axis=0) for b in levels])
    counts = np.array([np.sum(batches==b) for b in levels])
    draw = np.random.default_rng(seed).integers(0,len(levels),size=(1000,len(levels)))
    samples = sums[draw].sum(axis=1)/counts[draw].sum(axis=1)[:,None]
    return {"status":"descriptive_only","batches":len(levels),"replicates":1000,
            "gain_percentiles_years":{k:np.percentile(samples[:,i],[2.5,50,97.5]).tolist()
                                       for i,k in enumerate(names)},
            "warning":"Fixed out-of-fold errors resampled by batch; shared fitted models, "
                      "few clusters and selection prevent formal confidence coverage claims."}


def evaluate(X,y,M,seed,mode):
    if len(y)<MIN_DONORS or np.unique(y).size<4:
        return {"status":"insufficient_donors_or_age_variation","donors":len(y)}
    batches=M[:,0]
    if mode=="leave_batch_out":
        if len(set(batches))<2:
            return {"status":"insufficient_batches","donors":len(y)}
        folds=LeaveOneGroupOut().split(X,y,batches)
    else:
        folds=KFold(5,shuffle=True,random_state=seed).split(X)
    preds={k:np.full(len(y),np.nan) for k in MODELS}
    fold_reports=[]
    unknown=0
    for tr,te in folds:
        if mode=="leave_batch_out" and set(batches[tr]) & set(batches[te]):
            raise RuntimeError("Batch leakage")
        if set(tr)&set(te):
            raise RuntimeError("Donor leakage")
        if len(tr)<MIN_TRAIN or np.unique(y[tr]).size<4:
            fold_reports.append({"train":len(tr),"test":len(te),"status":"ineligible_training_fold"})
            continue
        if np.any(np.isfinite(preds["median"][te])):
            raise RuntimeError("Test fold repeated")
        p,u=fold_predictions(X[tr],y[tr],M[tr],X[te],M[te],seed)
        unknown+=u
        for k in MODELS:
            preds[k][te]=p[k]
        fold_reports.append({"train":len(tr),"test":len(te),"status":"scored",
                             "unseen_category_donors":u})
    valid=np.isfinite(preds["median"])
    if not valid.any():
        return {"status":"no_eligible_folds","donors":len(y),"folds":fold_reports}
    metrics={k:base.scores(y[valid],p[valid]) for k,p in preds.items()}
    gain=float(metrics["metadata_only"]["mae_years"]-metrics["expression_only"]["mae_years"])
    incremental=float(metrics["metadata_only"]["mae_years"]-metrics["metadata_plus_expression"]["mae_years"])
    # Batch-level sensitivity summary, not an IID donor confidence interval.
    per_batch=[]
    for b in sorted(set(batches[valid])):
        m=valid & (batches==b)
        per_batch.append({"batch":str(b),"n":int(m.sum()),
                          "mae":{k:float(np.mean(abs(p[m]-y[m]))) for k,p in preds.items()}
                          if m.sum()>=3 else None})
    warnings=[]
    if valid.sum()!=len(y):
        warnings.append("Partial fold coverage; results are not a complete cohort estimate")
    if gain<=0:
        warnings.append("Expression-only did not beat metadata-only")
    if incremental<=0:
        warnings.append("Adding expression did not improve metadata-only")
    if unknown:
        warnings.append("Unseen metadata categories were encoded as zeros")
    if mode=="leave_batch_out" and len(set(batches))<5:
        warnings.append("Fewer than five batches; generalization estimate is unstable")
    return {"status":"exploratory","donors":len(y),"scored_donors":int(valid.sum()),
            "metrics":metrics,"expression_gain_over_metadata_years":gain,
            "combined_gain_over_metadata_years":incremental,
            "folds":fold_reports,"batch_sensitivity":per_batch,
            "batch_resampling":batch_resampling(y[valid],{k:p[valid] for k,p in preds.items()},
                                               batches[valid],seed),"warnings":warnings}


def run(expression,metadata,region,audit=None,seed=42,synthetic=False):
    genes,X,donor,study,age,cell,M,hashes=load(expression,metadata)
    if not synthetic:
        validate_audit(audit,hashes,region,seed)
    if region not in M[:,1]:
        raise ValueError("Locked sensitivity region not present")
    ids,first=np.unique(donor,return_index=True)
    confounds=factor_summary(age[first],M[first])
    cautions=[]
    for name,info in confounds.items():
        if info["eta_squared_age"] is not None and info["eta_squared_age"]>=.30:
            cautions.append(name+": substantial descriptive age association")
        if info["small_groups"]:
            cautions.append(name+": sparse levels; effects may not be identifiable")
    if confounds["batch"]["largest_group_fraction"]>=.40:
        cautions.append("One sequencing batch contains at least 40% of donors")
    subsets={"all_development":np.ones(len(age),dtype=bool),
             "locked_region":M[:,1]==region,"disease_negative_only":M[:,3]=="negative"}
    results={}
    with threadpool_limits(limits=1):
        for c in sorted(set(cell)):
            results[str(c)]={}
            for name,mask in subsets.items():
                m=mask & (cell==c)
                if len(set(donor[m]))!=int(m.sum()):
                    raise RuntimeError("Expected one row per donor per cell type")
                results[str(c)][name]={mode:evaluate(X[m],age[m],M[m],seed,mode)
                    for mode in ("donor_random","leave_batch_out")}
    complete=[r["all_development"]["leave_batch_out"] for r in results.values()
              if r["all_development"]["leave_batch_out"].get("scored_donors",0)==r["all_development"]["leave_batch_out"].get("donors",-1)
              and r["all_development"]["leave_batch_out"]["status"]=="exploratory"]
    if not complete:
        cautions.append("No fully scored leave-batch-out cell type; batch robustness unestablished")
    if len(complete)<len(results):
        cautions.append("Some cell types lack full batch-held-out coverage")
    if any(r["expression_gain_over_metadata_years"]<=0 or
           r["combined_gain_over_metadata_years"]<=0 for r in complete):
        cautions.append("At least one cell type fails a metadata comparison")
    if any(r["status"]!="exploratory" for by_type in results.values()
           for subset in by_type.values() for r in subset.values()):
        cautions.append("Some prespecified sensitivity analyses were not evaluable")
    return {"version":VERSION,"synthetic":synthetic,"input_sha256":hashes[0],
            "metadata_sha256":hashes[1],"seed":seed,"sensitivity_region":region,
            "development_donors":len(ids),"confounding":confounds,"cell_types":results,
            "cautions":cautions,"status":"development_diagnostics_only",
            "interpretation":"Not an independent test. Fixed-model out-of-fold metrics are "
            "descriptive. Sparse, collinear or unseen factors cannot be fully adjusted. "
            "No causal, health or therapeutic predictions. External replication required."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for command in ("audit-template","diagnose"):
        a=sub.add_parser(command)
        a.add_argument("--input",required=True)
        a.add_argument("--metadata",required=True)
        a.add_argument("--region",required=True)
        a.add_argument("--seed",type=int,default=42)
        a.add_argument("--out",required=True)
        if command=="diagnose":
            a.add_argument("--audit",required=True)
    a=p.parse_args()
    out=Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    if a.command=="audit-template":
        result=audit_template(a.input,a.metadata,a.region,a.seed)
    else:
        result=run(a.input,a.metadata,a.region,base.read_json(a.audit),a.seed)
    base.write_json(out,result)
    print(json.dumps({"version":VERSION,"status":result.get("status","audit_template"),
                      "output":str(out)},indent=2))


if __name__=="__main__":
    main()
