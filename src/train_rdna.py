"""Sinclair native Vulkan training orchestration, separate from PyTorch.

Run from any working directory with an explicit trusted BioCompute source/build.
No PyTorch or CUDA dependency except for checkpoint conversion/export.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.native_checkpoint import inspect_checkpoint, parameter_count, export_torch
from src.tokenizer import BPETokenizer

SUPPORTED = {"0.9.6", "0.9.7.1", "0.9.7.1-cortex"}
CORTEX_PROFILES = ("cortex-fp32","cortex-mixed","cortex-offload","cortex-mixed-offload")
DEFAULT_CONFIG = ROOT / "configs/sinclair-v0.5.yaml"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def put_json(path, data):
    path = Path(path)
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")

def resolve_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

def rootpath(path):
    return (ROOT / path).resolve()

def validate_config(cfg):
    if cfg["name"]!="sinclair" or cfg["tokenizer"]["type"]!="bpe":
        raise ValueError("Native backend supports Sinclair BPE only")
    if cfg.get("seed",42)!=42:
        raise ValueError("BioCompute native runtime currently fixes seed=42")
    m=cfg["model"]
    for k,lo,hi in (("n_embd",1,1024 if cfg.get("native_cortex") else 640),("n_layer",1,12 if cfg.get("native_cortex") else 10),("n_head",1,32),("block_size",1,128)):
        if type(m[k]) is not int or not lo<=m[k]<=hi:
            raise ValueError(f"Native runtime limit: {k} must be {lo}..{hi}; use PyTorch for 150M")
    if m["n_embd"]%m["n_head"]:
        raise ValueError("Embedding width must divide evenly by heads")
    v=cfg["tokenizer"]["vocab_size"]
    if type(v) is not int or not 200<=v<=8000:
        raise ValueError("BPE vocabulary target must be 200..8000")
    for k in ("train_corpus","val_corpus"):
        if not cfg["data"].get(k):
            raise ValueError("Independent train_corpus and val_corpus required; no legacy tail split")

def normalize(text):
    return re.sub(r"[^a-z0-9]+"," ",text.lower()).strip()

def audit_split(train,val):
    """Exact-text guard, not a proof against semantic/source contamination."""
    a,b=normalize(train),normalize(val)
    if not a or not b or a==b or b in a or a in b:
        raise ValueError("Empty or overlapping train/validation text")
    paragraphs={normalize(x) for x in re.split(r"\n\s*\n",val)}
    if any(len(p)>=120 and p in a for p in paragraphs):
        raise ValueError("Verbatim validation paragraph appears in training")
    # Detect literal sealed prompts independent of answer vocabulary overlap.
    for path in (ROOT/"data/benchmark/biology_qa_benchmark_v04.json",):
        for q in read_json(path)["questions"]:
            pattern=re.escape(q["question"].strip().rstrip("?"))+r"\s*\?"
            if re.search(pattern,train,re.I) or re.search(pattern,val,re.I):
                raise ValueError(f"Sealed benchmark prompt {q['id']} occurs in corpus")
    return {"exact_split_guard":"passed","sealed_prompt_check":"passed",
            "semantic_contamination":"not established"}

def write_ids(path,ids):
    import array
    a=array.array("I",ids)
    if a.itemsize!=4: raise RuntimeError("uint32 unavailable")
    if sys.byteorder!="little": a.byteswap()
    with Path(path).open("xb") as f: a.tofile(f)

def prepare(config,run,tokenizer=None):
    cfg=resolve_config(config)
    validate_config(cfg)
    train,val=(rootpath(cfg["data"][k]) for k in ("train_corpus","val_corpus"))
    if not train.is_file() or not val.is_file():
        raise FileNotFoundError("Missing independent corpora. See docs/BIOLLM-V1-PREVIEW.md for E002 preparation.")
    if train.samefile(val):
        raise ValueError("Train and validation must be different files")
    text,validation=train.read_text(encoding="utf-8"),val.read_text(encoding="utf-8")
    audit=audit_split(text,validation)
    from src.dataset_audit import audit as detailed_audit
    audit.update(detailed_audit(train,val,ROOT/"data/benchmark/biology_qa_benchmark_v04.json"))
    if audit["sealed_prompt_ids"]:raise ValueError("Normalized sealed benchmark prompt detected")
    tok=BPETokenizer.load(tokenizer) if tokenizer else BPETokenizer.train(text,cfg["tokenizer"]["vocab_size"])
    if set(tok.vocab.values())!=set(range(len(tok.vocab))) or not 2<=tok.vocab_size<=cfg["tokenizer"]["vocab_size"]:
        raise ValueError("Tokenizer has invalid/noncontiguous vocabulary IDs")
    train_ids,val_ids=tok.encode(text),tok.encode(validation)
    if min(len(train_ids),len(val_ids))<=cfg["model"]["block_size"] or train_ids==val_ids:
        raise ValueError("Token streams must be distinct and longer than context")
    run=Path(run).resolve()
    run.mkdir(parents=True,exist_ok=False)
    cfg["model"]["vocab_size"]=tok.vocab_size
    cfg["output_dir"]=str(run)
    tok.save(run/"tokenizer.json")
    write_ids(run/"train.u32",train_ids); write_ids(run/"val.u32",val_ids)
    (run/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    manifest={"format":1,"backend":"biocompute-vulkan","parameters":parameter_count(cfg["model"]),
              "tokenizer_origin":"operator-supplied; training provenance not established" if tokenizer else "trained on training split only",
              "sources":{"train":{"path":str(train),"sha256":sha(train),"tokens":len(train_ids)},
                         "val":{"path":str(val),"sha256":sha(val),"tokens":len(val_ids)}},
              "audit":audit,"files":{k:sha(run/k) for k in ("config.yaml","tokenizer.json","train.u32","val.u32")}}
    put_json(run/"manifest.json",manifest)
    return manifest

def load_run(run):
    run=Path(run).resolve()
    manifest=read_json(run/"manifest.json")
    expected={"config.yaml","tokenizer.json","train.u32","val.u32"}
    if manifest.get("format")!=1 or set(manifest["files"])!=expected:
        raise ValueError("Unknown run manifest")
    for name,digest in manifest["files"].items():
        if sha(run/name)!=digest:
            raise ValueError(f"Prepared artifact changed: {name}")
    return run,resolve_config(run/"config.yaml"),manifest

def load_backend(source):
    path=Path(source).resolve()/"tools/biocompute_cli.py"
    spec=importlib.util.spec_from_file_location("_biocompute_native",path)
    if spec is None or spec.loader is None or not path.is_file():
        raise FileNotFoundError(f"Native CLI missing: {path}")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    if mod.VERSION not in SUPPORTED:
        raise ValueError(f"Untested BioCompute CLI version {mod.VERSION}; expected {sorted(SUPPORTED)}")
    return mod,path

def inventory(backend,build):
    executable=backend.exe(backend.Settings(build=str(build)),"biocompute_info")
    result=subprocess.run([executable],capture_output=True,text=True,timeout=30,check=True)
    devices=[]
    for line in result.stdout.splitlines():
        match=re.match(r"adapter_index=(\d+) device=(.+?) vendor=(\d+) device_id=(\d+) driver=(\d+).*?native_fp16_available=(\d+)",line)
        if match:
            i,name,vendor,device,driver,half=match.groups()
            devices.append({"index":int(i),"name":name,"vendor":int(vendor),"device_id":int(device),"driver":int(driver),"native_fp16":bool(int(half))})
    if not devices:
        raise RuntimeError("No Vulkan adapters parsed from biocompute_info")
    for line in result.stdout.splitlines():
        m=re.match(r"adapter_index=(\d+).*?device_uuid=([0-9a-f]+) driver_uuid=([0-9a-f]+)",line)
        if m:
            for d in devices:
                if d["index"]==int(m[1]):d.update(device_uuid=m[2],driver_uuid=m[3])
    return devices

def select_device(devices, device="auto", allow_other=False):
    def target(d):
        return d["vendor"]==0x1002 and (d["device_id"]==0x731f or "5700 xt" in d["name"].lower())
    matches=[d for d in devices if target(d)] if device=="auto" else [d for d in devices if d["index"]==int(device)]
    if len(matches)!=1:
        raise ValueError(f"Expected exactly one selected Navi 10 adapter; choose explicit --device. Found {devices}")
    chosen=matches[0]
    if not target(chosen) and not allow_other:
        raise ValueError("Selected adapter is not RX 5700-class Navi 10; no CPU/software fallback")
    return chosen

def settings_for(backend,cfg,build,device,profile,microbatch,budget,interval,steps=None):
    m,t=cfg["model"],cfg["training"]
    target=t["steps"] if steps is None else steps
    if not 1<=target<=t["steps"]:
        raise ValueError("Target step must be within the fixed config schedule")
    if microbatch<=0 or t["batch_size"]%microbatch:
        raise ValueError("Microbatch must divide config batch_size exactly")
    s=backend.Settings(build=str(Path(build).resolve()),device=device["index"],batch=microbatch,
        context=m["block_size"],width=m["n_embd"],heads=m["n_head"],layers=m["n_layer"],
        vocab=m["vocab_size"],steps=target,dropout=m.get("dropout",0),lr=t["lr"],
        min_lr=t.get("min_lr",0),warmup=t.get("warmup_steps",0),schedule=t["steps"],
        accumulation=t["batch_size"]//microbatch,decay=t.get("weight_decay",.01),
        clip=t.get("grad_clip",1),interval=interval,budget_mib=budget)
    if cfg.get("native_cortex") and backend.VERSION!="0.9.7.1-cortex":
        raise ValueError("Large native config requires patched Cortex backend")
    if cfg.get("native_cortex") and profile not in CORTEX_PROFILES:
        raise ValueError("Large native config requires an explicit Cortex profile")
    if profile in CORTEX_PROFILES:
        if backend.VERSION!="0.9.7.1-cortex":
            raise ValueError("Cortex profile requires the patched backend")
        s.recompute=True
        s.cpu_offload=profile.endswith("offload")
        s.mixed="mixed" in profile
        s.dynamic_scale=s.mixed
    if profile!="reference":
        s.fast_path=s.v22=s.deep_v22=True
        s.fused_qkv=True
    if profile in ("mixed","v31-mixed"):
        s.mixed=s.dynamic_scale=True  # packed inputs, FP32 accumulation
    if profile.startswith("v31"):
        if backend.VERSION not in ("0.9.7.1","0.9.7.1-cortex"):
            raise ValueError("V3.1 profile requires BioCompute 0.9.7.1")
        s.apex_v31=True
    if not 256<=budget<=6144:
        raise ValueError("RX 5700 XT run budget must be 256..6144 MiB")
    return s.validate()

def backend_identity(backend,cli,settings):
    shaders={p.name:sha(p) for p in sorted(Path(settings.build).glob("*.spv"))}
    if not shaders:
        raise FileNotFoundError("No compiled Vulkan shaders in build directory")
    return {"version":backend.VERSION,"cli_sha256":sha(cli),
            "exe_sha256":sha(backend.exe(settings,"biocompute_apex_v2")),"shaders":shaders}

def parse_metrics(log):
    fields={}
    fallbacks=[]
    steps=[]
    for line in Path(log).read_text(encoding="utf-8",errors="replace").splitlines():
        if line.startswith(("precision_fallback=","loss_scale_retry=")):
            fallbacks.append(line)
        for key,value in re.findall(r"\b([a-z][a-z0-9_]+)=([^\s]+)",line):
            if key in {"step","loss","lr","tokens_per_second","validation_loss","validation_batches","training_tokens",
                       "training_wall_seconds","training_wall_seconds_including_validation","end_to_end_tokens_per_second","final_loss","allocated_bytes_including_staging","vram_process_usage_peak_bytes","host_moment_bytes"}:
                if value=="unavailable":continue
                v=float(value)
                if not math.isfinite(v): raise ValueError(f"Nonfinite reported {key}")
                fields[key]=v
        if line.startswith("step="):
            steps.append({k:fields[k] for k in ("step","loss","lr","tokens_per_second") if k in fields})
    return {"metrics":fields,"step_records":steps,"precision_events":fallbacks}

def check_model(cfg, expected):
    if expected is None:
        return
    name = {"54M":"sinclair-v0.5.yaml","147M":"sinclair-150m-cortex.yaml"}[expected]
    template = resolve_config(ROOT/"configs"/name)["model"]
    if any(cfg["model"][k] != template[k] for k in ("n_layer","n_head","n_embd","block_size")):
        raise ValueError(f"Selected {expected} conflicts with prepared run ({cfg['model']['n_layer']} layers, width {cfg['model']['n_embd']}). Choose a matching run or start a new offline starter.")


def train(run,backend,cli,build,device,profile,microbatch,budget,interval,steps,resume=None,initial_pt=None,expected_model=None):
    run,cfg,manifest=load_run(run)
    check_model(cfg,expected_model)
    s=settings_for(backend,cfg,build,device,profile,microbatch,budget,interval,steps)
    identity=backend_identity(backend,cli,s)
    invariant={"settings":{k:v for k,v in asdict(s).items() if k not in ("steps","interval","build","device")},
               "backend":identity,"adapter":device,"manifest_sha256":sha(run/"manifest.json")}
    if resume and initial_pt: raise ValueError("Choose resume OR initial PyTorch weights")
    if resume:
        resume=Path(resume).resolve()
        if resume.parent.parent!=run or not resume.parent.name.startswith("attempt-"):
            raise ValueError("Resume only a checkpoint from this prepared run")
        previous=read_json(resume.parent/"attempt.json")
        if previous["invariant"]!=invariant:
            raise ValueError("Resume settings, backend binaries, device or data changed")
        old=inspect_checkpoint(resume,cfg["model"])
        if old["step"]>=s.steps: raise ValueError("Resume target must exceed checkpoint step")
    attempt=Path(tempfile.mkdtemp(prefix="attempt-",dir=run)).resolve()
    checkpoint=attempt/"checkpoint.bin"
    initial=""
    if initial_pt:
        source=Path(initial_pt).resolve()
        if sha(source.parent/"tokenizer.json")!=sha(run/"tokenizer.json"):
            raise ValueError("Initial PyTorch checkpoint tokenizer differs from run tokenizer")
        # Verify architecture before conversion, not merely equal parameter count.
        import torch
        obj=torch.load(source,map_location="cpu",weights_only=True)
        if any(obj["config"]["model"][k]!=cfg["model"][k] for k in ("n_embd","n_layer","n_head","block_size","vocab_size")):
            raise ValueError("Initial PyTorch checkpoint architecture mismatch")
        del obj
        initial=str(attempt/"initial.bin")
        backend.convert_checkpoint(source,initial)
    put_json(attempt/"attempt.json",{"invariant":invariant,"target_step":s.steps,
             "resume":str(resume or ""),"initial":str(initial_pt or ""), "profile":profile})
    cmd=backend.train_command(s,run/"train.u32",run/"val.u32",checkpoint,attempt/"options.txt",
                              str(resume or ""),initial,str(attempt/"stop"))
    print(f"Training on {device['name']} | {manifest['parameters']:,} parameters | stop file: {attempt/'stop'}",flush=True)
    print(f"Log: {attempt/'train.log'}",flush=True)
    with (attempt/"train.log").open("x",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,cwd=str(attempt),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
        try:
            for line in proc.stdout:
                log.write(line);log.flush();print(line,end="",flush=True)
            code=proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate();proc.wait()
            if proc.stdout is not None:proc.stdout.close()
    if code:
        raise RuntimeError(f"Native trainer failed ({code}); logs/periodic checkpoints retained at {attempt}")
    info=inspect_checkpoint(checkpoint,cfg["model"])
    report=parse_metrics(attempt/"train.log")
    metrics=report["metrics"]
    if metrics.get("step")!=info["step"] or "validation_loss" not in metrics:
        raise RuntimeError("Checkpoint exists but complete native metric evidence is missing")
    summary={**report,"checkpoint":str(checkpoint),"checkpoint_sha256":sha(checkpoint),
             "step":info["step"],"target_step":s.steps,"status":"completed" if info["step"]==s.steps else "stopped",
             "adapter":device,"profile":profile,"native_version":backend.VERSION,"parameters":info["parameters"],
             "validation_scope":"4 sampled native batches; sealed benchmark not evaluated"}
    put_json(attempt/"summary.json",summary)
    temp=attempt/"latest.tmp"
    temp.write_text(json.dumps({"attempt":attempt.name},indent=2),encoding="utf-8")
    os.replace(temp,run/"latest.json")
    return summary

def latest_checkpoint(run,cfg):
    name=read_json(run/"latest.json")["attempt"]
    if Path(name).name!=name or not name.startswith("attempt-"):raise ValueError("Invalid attempt name")
    attempt=run/name
    report=read_json(attempt/"summary.json")
    checkpoint=attempt/"checkpoint.bin"
    inspect_checkpoint(checkpoint,cfg["model"])
    if sha(checkpoint)!=report["checkpoint_sha256"]:
        raise ValueError("Latest checkpoint checksum mismatch")
    return checkpoint,report

def generate(run,backend,build,device,prompt,count):
    run,cfg,_=load_run(run)
    checkpoint,_=latest_checkpoint(run,cfg)
    tok=BPETokenizer.load(run/"tokenizer.json")
    ids=tok.encode(prompt)
    if not ids:raise ValueError("Prompt is empty")
    s=settings_for(backend,cfg,build,device,"cortex-fp32" if cfg.get("native_cortex") else "reference",1,5120,0,1)
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)
        write_ids(work/"prompt.u32",ids)
        cmd=backend.generate_command(s,checkpoint,work/"prompt.u32",work/"out.u32",count,work/"options.txt")
        p=subprocess.run(cmd,capture_output=True,text=True,cwd=work,check=False)
        if p.returncode:raise RuntimeError(p.stderr or p.stdout)
        output=backend.read_ids(work/"out.u32")
        if len(output)!=count or any(x not in tok.itos for x in output):
            raise ValueError("Invalid native generation output")
        return tok.decode(output)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="action",required=True)
    q=subs.add_parser("prepare");q.add_argument("--config",default=DEFAULT_CONFIG);q.add_argument("--run",required=True);q.add_argument("--tokenizer")
    for action in ("info","train","generate"):
        q=subs.add_parser(action)
        q.add_argument("--biocompute",default=os.getenv("BIOCOMPUTE_ROOT"));q.add_argument("--build",default=os.getenv("BIOCOMPUTE_BUILD"))
        q.add_argument("--device",default="auto");q.add_argument("--allow-other-device",action="store_true")
        if action!="info": q.add_argument("--run",required=True)
        if action=="train":
            q.add_argument("--profile",choices=("reference","fp32","mixed","v31-fp32","v31-mixed")+CORTEX_PROFILES,default="fp32")
            q.add_argument("--microbatch",type=int,default=2);q.add_argument("--budget-mib",type=int,default=5120)
            q.add_argument("--interval",type=int,default=250);q.add_argument("--steps",type=int)
            q.add_argument("--expected-model",choices=["54M","147M"])
            q.add_argument("--resume");q.add_argument("--initial-pt")
        elif action=="generate":
            q.add_argument("--prompt",required=True);q.add_argument("--tokens",type=int,default=32)
    q=subs.add_parser("export");q.add_argument("--run",required=True);q.add_argument("--output")
    a=p.parse_args()
    if a.action=="prepare":
        print(json.dumps(prepare(a.config,a.run,a.tokenizer),indent=2));return
    if a.action=="export":
        run,cfg,_=load_run(a.run);checkpoint,report=latest_checkpoint(run,cfg)
        print(export_torch(checkpoint,cfg,a.output or run/"checkpoint.pt",report["metrics"]["validation_loss"]));return
    if not a.biocompute or not a.build:p.error("Set --biocompute and --build (or BIOCOMPUTE_ROOT and BIOCOMPUTE_BUILD)")
    backend,cli=load_backend(a.biocompute)
    devices=inventory(backend,a.build)
    if a.action=="info": print(json.dumps(devices,indent=2));return
    device=select_device(devices,a.device,a.allow_other_device)
    if a.action=="train":
        result=train(a.run,backend,cli,a.build,device,a.profile,a.microbatch,a.budget_mib,a.interval,a.steps,a.resume,a.initial_pt,a.expected_model)
        print(json.dumps({k:v for k,v in result.items() if k!="step_records"},indent=2))
    else:
        print(generate(a.run,backend,a.build,device,a.prompt,a.tokens))

if __name__=="__main__":
    try: main()
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as e:
        print(f"ERROR: {e}",file=sys.stderr);raise SystemExit(1)
