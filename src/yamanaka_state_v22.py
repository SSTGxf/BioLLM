"""Yamanaka State v0.2.2: acquire and inspect observational cohort inputs.

Training is explicit and guarded by readiness and synthetic smoke checks.
Dataset audits are attestations,
not automatic proof of data rights, donor independence or scientific validity.
"""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np
import yamanaka_state_v2 as base

VERSION = "0.2.2"
RECORD = 15188642
API = f"https://zenodo.org/api/records/{RECORD}"
MAX_METADATA = 4 * 1024**2
MAX_BYTES = 30 * 1024**3
CHUNK = 1024**2


def open_url(url):
    # This release only downloads the paper's public Zenodo record.
    p = urlsplit(url)
    if p.scheme != "https" or p.hostname != "zenodo.org" or p.username or p.password:
        raise ValueError("Only HTTPS Zenodo URLs are supported")
    req = urllib.request.Request(url, headers={"User-Agent": "BioLLM-Yamanaka/0.2.2"})
    response = urllib.request.urlopen(req, timeout=60)
    final = urlsplit(response.geturl())
    if final.scheme != "https" or final.hostname != "zenodo.org":
        response.close()
        raise ValueError("Unexpected download redirect")
    return response


def parse_record(obj):
    if obj.get("id") != RECORD:
        raise ValueError("Unexpected Zenodo record")
    files = []
    seen = set()
    for f in obj.get("files", []):
        key = f["key"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,199}", key) or key.endswith((".", " ")):
            raise ValueError("Unsafe file name")
        if key.split(".")[0].upper() in {"CON","PRN","AUX","NUL", *("COM"+str(i) for i in range(1,10)), *("LPT"+str(i) for i in range(1,10))}:
            raise ValueError("Reserved Windows filename")
        if key.casefold() in seen:
            raise ValueError("Duplicate file name")
        seen.add(key.casefold())
        checksum = f.get("checksum", "")
        if not re.fullmatch(r"md5:[0-9a-fA-F]{32}|sha256:[0-9a-fA-F]{64}", checksum):
            raise ValueError("Missing or unsupported repository checksum")
        size = f["size"]
        if type(size) is not int or size <= 0 or size > MAX_BYTES:
            raise ValueError("Invalid or excessive file size")
        files.append({"name":key,"bytes":size,"repository_checksum":checksum.lower()})
    if not files:
        raise ValueError("No downloadable files")
    return {"version":VERSION,"record":RECORD,"source":API,"files":files,
            "license_metadata":obj.get("metadata",{}).get("license"),
            "note":"Repository metadata only; confirm data rights before download."}


def inventory():
    with open_url(API) as response:
        raw = response.read(MAX_METADATA+1)
    if len(raw)>MAX_METADATA:
        raise ValueError("Metadata response too large")
    return parse_record(json.loads(raw))


def download_verified(record_file, destination, opener=open_url):
    name = record_file["name"]
    # Revalidate even when called independently of the inventory parser.
    parse_record({"id":RECORD,"files":[{"key":name,"size":record_file["bytes"],
                                      "checksum":record_file["repository_checksum"]}]})
    root = Path(destination)
    root.mkdir(parents=True,exist_ok=True)
    target = root/name
    manifest = root/(name+".manifest.json")
    if target.exists() or manifest.exists():
        raise FileExistsError(target)
    expected = record_file["bytes"]
    if shutil.disk_usage(root).free < 2*expected+64*CHUNK:
        raise OSError("Insufficient free space")
    algo, checksum = record_file["repository_checksum"].split(":",1)
    remote_hash, local_hash = hashlib.new(algo),hashlib.sha256()
    url=f"https://zenodo.org/records/{RECORD}/files/{quote(name)}?download=1"
    size=0
    with tempfile.TemporaryDirectory(dir=root,prefix=".download-") as tmp:
        partial=Path(tmp)/"payload"
        with opener(url) as response,partial.open("wb") as out:
            while block := response.read(CHUNK):
                size+=len(block)
                if size>expected:
                    raise ValueError("Download exceeds registered size")
                remote_hash.update(block)
                local_hash.update(block)
                out.write(block)
        if size!=expected or remote_hash.hexdigest()!=checksum.lower():
            raise ValueError("Download size or repository checksum mismatch")
        result={"version":VERSION,"record":RECORD,"name":name,"bytes":size,
                "repository_checksum":record_file["repository_checksum"],
                "sha256":local_hash.hexdigest(),"url":url}
        staged=Path(tmp)/"manifest.json"
        base.write_json(staged,result)
        # Exclusive destination creation prevents overwriting an existing cohort.
        created=False
        manifest_created=False
        try:
            with target.open("xb") as out,partial.open("rb") as inp:
                created=True
                shutil.copyfileobj(inp,out)
            with manifest.open("x",encoding="utf-8") as out:
                manifest_created=True
                out.write(staged.read_text(encoding="utf-8"))
        except Exception:
            if created:
                target.unlink(missing_ok=True)
            if manifest_created:
                manifest.unlink(missing_ok=True)
            raise
    return result


def inspect_csv(path):
    sha=base.digest(path)
    genes,X,donor,study,age,cell=base.strict_table(path)
    if base.digest(path)!=sha:
        raise ValueError("Input changed during inspection")
    return {"version":VERSION,"input_sha256":sha,
            "rows":len(X),"features":len(genes),"donors":len(set(donor)),
            "studies":{str(s):len(set(donor[study==s])) for s in sorted(set(study))},
            "cell_types":{str(c):len(set(donor[cell==c])) for c in sorted(set(cell))},
            "age_range_years":[float(age.min()),float(age.max())],
            "all_zero_rows":int(np.sum(np.all(X==0,axis=1))),
            "constant_features":int(np.sum(np.ptp(X,axis=0)<1e-10)),
            "note":"Aggregate inspection only; no individual identifiers exported."}


def readiness(path,audit,seed=42,holdout=None,synthetic=False):
    # Preflight uses train-only feature/age variation. No outer labels or
    # predictions are exported by readiness, and no real model is fit.
    data,splits,info=base.preflight(path,seed,holdout,audit,synthetic)
    genes,X,donor,study,age,cell=data
    tr,ca,te=[np.isin(donor,d) for d in splits]
    eligible={}
    for c,status in info["training_cell_types"].items():
        counts=[int(np.sum(m & (cell==c))) for m in (tr,ca,te)]
        eligible[c]={"status":status,"train":counts[0],"calibration":counts[1],
                     "test":counts[2],"interval_possible":counts[1]>=9,
                     "mlp_eligible":counts[0]>=100}
    blockers=[]
    if not any(v["status"]=="eligible" and v["test"]>=5 for v in eligible.values()):
        blockers.append("No eligible cell type with at least five test donors")
    if np.any(np.all(X[tr]==0,axis=1)):
        blockers.append("All-zero training pseudobulk row")
    if not any(v["status"]=="eligible" and v["calibration"]>=5 for v in eligible.values()):
        blockers.append("No eligible cell type with at least five calibration donors")
    # A single-cohort run is exploratory, not independent replication.
    cautions=[]
    if holdout is None:
        cautions.append("Within-cohort evaluation only; external replication pending")
    if len(splits[1])<9:
        cautions.append("Too few calibration donors for finite 90% conformal radius")
    if not any(v["mlp_eligible"] for v in eligible.values()):
        cautions.append("Neural candidate ineligible; use classical models")
    return {"version":VERSION,"synthetic":synthetic,"input_sha256":info["input_sha256"],
            "audit_sha256":info["audit_sha256"],"seed":seed,"holdout_study":holdout,
            "split_counts":info["split_counts"],"cell_types":eligible,
            "blockers":blockers,"cautions":cautions,
            "status":"blocked" if blockers else "ready_for_exploratory_training",
            "note":"No real model fitted and no outer-test accuracy measured. "
                   "Audit claims require independent review."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("inventory")
    d=sub.add_parser("download")
    d.add_argument("--file",required=True)
    d.add_argument("--out-dir",required=True)
    d.add_argument("--confirm-data-rights",action="store_true",required=True)
    i=sub.add_parser("inspect")
    i.add_argument("--input",required=True)
    for command in ("ready","train"):
        r=sub.add_parser(command)
        r.add_argument("--input",required=True)
        r.add_argument("--audit",required=True)
        r.add_argument("--seed",type=int,default=42)
        r.add_argument("--holdout-study")
        r.add_argument("--out",required=command=="train")
        if command=="train":
            r.add_argument("--permutations",type=int,default=5)
    a=p.parse_args()
    if a.command=="inventory":
        result=inventory()
    elif a.command=="download":
        records=inventory()["files"]
        selected=[f for f in records if f["name"]==a.file]
        if len(selected)!=1:
            raise ValueError("Choose an exact filename from inventory")
        result=download_verified(selected[0],a.out_dir)
    elif a.command=="inspect":
        result=inspect_csv(a.input)
    else:
        audit=base.read_json(a.audit)
        result=readiness(a.input,audit,a.seed,a.holdout_study)
        if a.command=="train" and not result["blockers"]:
            if Path(a.out).exists():
                raise FileExistsError(a.out)
            base.smoke()
            result=base.run(a.input,a.out,a.seed,a.holdout_study,audit,
                            permutations=a.permutations)
        elif a.command=="ready" and a.out:
            if Path(a.out).exists():
                raise FileExistsError(a.out)
            base.write_json(a.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))
    if result.get("status")=="blocked":
        raise SystemExit(2)


if __name__=="__main__":
    main()
