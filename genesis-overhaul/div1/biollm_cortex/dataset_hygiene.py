"""Dataset hygiene: license gate, exact/near dedup, split leakage. Offline text only."""
from __future__ import annotations
import hashlib, re
COMMERCIAL_SAFE={"public-domain","cc0","cc-by","mit","apache-2.0","bsd"}
# OpenStax etc: requires written permission flag, otherwise excluded
PERMISSION_REQUIRED={"openstax"}

def normalize(text): return re.sub(r"\s+"," ",text.strip().lower())
def fingerprint(text): return hashlib.sha256(normalize(text).encode()).hexdigest()
def shingles(text,k=5):
    w=normalize(text).split()
    return {" ".join(w[i:i+k]) for i in range(max(0,len(w)-k+1))} or ({normalize(text)} if w else set())
def jaccard(a,b): return len(a&b)/len(a|b) if a|b else 1.0

def check_record(rec, commercial_safe_only=True):
    e=[]
    lic=str(rec.get("license","")).lower()
    if not rec.get("text","").strip(): e.append("empty_text")
    if not rec.get("source"): e.append("missing_source")
    if lic in PERMISSION_REQUIRED and not rec.get("written_permission"): e.append("written_permission_required")
    elif commercial_safe_only and lic not in COMMERCIAL_SAFE and lic not in PERMISSION_REQUIRED:
        e.append(f"license_not_commercial_safe:{lic or 'missing'}")
    return e

def hygiene_report(records, near_dup_threshold=0.9):
    kept=[]; rejected=[]; seen={}
    for i,rec in enumerate(records):
        errs=check_record(rec)
        fp=fingerprint(rec.get("text",""))
        if fp in seen: errs.append(f"exact_duplicate_of:{seen[fp]}")
        else:
            for j,other in enumerate(kept):
                if jaccard(shingles(rec.get("text","")),shingles(other.get("text","")))>=near_dup_threshold:
                    errs.append(f"near_duplicate_of_kept:{j}"); break
        if errs: rejected.append({"index":i,"errors":errs})
        else: seen[fp]=i; kept.append(rec)
    # split leakage among kept
    leakage=[]
    for i,a in enumerate(kept):
        for b in kept[i+1:]:
            if a.get("split")!=b.get("split") and fingerprint(a["text"])==fingerprint(b["text"]):
                leakage.append((a.get("split"),b.get("split")))
    return {"kept":kept,"rejected":rejected,"kept_count":len(kept),
            "rejected_count":len(rejected),"split_leakage":leakage}
