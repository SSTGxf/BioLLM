"""Lightweight exact normalized sentence overlap and source fingerprint report."""
import hashlib,json,re
from pathlib import Path
def audit(train,val,benchmark):
    def read(p):return Path(p).read_text(encoding="utf-8")
    def norm(s):return " ".join(re.findall(r"\w+",s.casefold()))
    a,b=read(train),read(val)
    def sentences(s):return {n for x in re.split(r"[.!?\n]+",s) if len(n:=norm(x))>=100}
    overlap=sentences(a)&sentences(b)
    combined=" "+norm(a+" "+b)+" "
    leaked=[q["id"] for q in json.loads(read(benchmark))["questions"] if " "+norm(q["question"])+" " in combined]
    return {"shared_long_sentences":len(overlap),"sealed_prompt_ids":leaked,
      "sha256":{k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in {"train":train,"val":val,"benchmark":benchmark}.items()},
      "qualification":"Exact-text overlap only; semantic and source-level independence are not established."}
