"""Observational one-step forecast for a measured longitudinal endpoint.

Input: donor_id, time, value. Use one endpoint, one consistent time unit,
and one comparable cohort per file. No interventions or synthetic health
scores. A forecast is not a causal, therapeutic or clinical simulation.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import yamanaka_state_v2 as base


def load(path):
    groups={}
    with open(path,newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        if reader.fieldnames != ["donor_id","time","value"]:
            raise ValueError("Expected donor_id,time,value")
        for r in reader:
            if None in r or any(v is None for v in r.values()):
                raise ValueError("Malformed row")
            d=r["donor_id"].strip()
            t,y=float(r["time"]),float(r["value"])
            if not d or not np.isfinite([t,y]).all():
                raise ValueError("Invalid observation")
            groups.setdefault(d,[]).append((t,y))
    pairs={}
    for d,rows in groups.items():
        rows.sort()
        if len({t for t,y in rows}) != len(rows):
            raise ValueError("Duplicate times per donor")
        if len(rows)>=2:
            pairs[d]=[(a[1],b[0]-a[0],b[1]) for a,b in zip(rows,rows[1:])]
    return pairs


def forecast(path, seed=42, audit=None, synthetic=False):
    sha=base.digest(path)
    if not synthetic:
        if (not isinstance(audit,dict) or audit.get("input_sha256")!=sha
            or audit.get("seed")!=seed
            or audit.get("observational_only") is not True
            or audit.get("endpoint_verified") is not True
            or audit.get("donor_overlap_checked") is not True
            or not all(isinstance(audit.get(k),str) and audit[k].strip()
                for k in ("endpoint","time_unit","source","evaluation_plan"))):
            raise ValueError("Measured endpoint and locked observational audit required")
    pairs=load(path)
    if base.digest(path)!=sha:
        raise ValueError("Input changed")
    ids=np.array(sorted(pairs))
    if len(ids)<30:
        raise ValueError("At least 30 independent longitudinal donors required")
    ids=np.random.default_rng(seed).permutation(ids)
    train,test=ids[:int(.7*len(ids))],ids[int(.7*len(ids)):]
    x=np.array([p[:2] for d in train for p in pairs[d]])
    y=np.array([p[2] for d in train for p in pairs[d]])
    w=np.array([1/len(pairs[d]) for d in train for p in pairs[d]])
    # Model observed change rather than assuming arbitrary biological dynamics.
    m=make_pipeline(StandardScaler(),Ridge(alpha=10.))
    m.fit(x,y-x[:,0],ridge__sample_weight=w)
    errors,baseline=[],[]
    horizons=[]
    for d in test:
        z=np.array(pairs[d],dtype=float)
        predicted=z[:,0]+m.predict(z[:,:2])
        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite prediction")
        errors.append(float(np.mean(abs(predicted-z[:,2]))))
        baseline.append(float(np.mean(abs(z[:,0]-z[:,2]))))
        horizons.extend(z[:,1].tolist())
    return {"version":"0.2.1","synthetic":synthetic,"input_sha256":sha,"seed":seed,
            "training_donors":len(train),"test_donors":len(test),
            "endpoint":"synthetic" if synthetic else audit["endpoint"],
            "time_unit":"toy" if synthetic else audit["time_unit"],
            "test_horizon_range":[min(horizons),max(horizons)],
            "donor_macro_mae":float(np.mean(errors)),
            "persistence_baseline_mae":float(np.mean(baseline)),
            "warning":"One-step observational forecast using measured endpoints only; "
                      "not a biological health score or intervention simulator."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True)
    p.add_argument("--audit",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    r=forecast(a.input,a.seed,base.read_json(a.audit))
    base.write_json(a.out,r)
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
