"""Cortex tensor payload estimate, not actual VRAM telemetry or a fit guarantee."""
import argparse,json,math
from pathlib import Path
import yaml
from src.native_checkpoint import layout
def plan(cfg, microbatch=1, mixed=False, offload=False):
    m=dict(cfg["model"]);m.setdefault("vocab_size",cfg["tokenizer"]["vocab_size"])
    t=cfg["training"];b=int(microbatch)
    if b<1 or b>8 or t["batch_size"]%b:raise ValueError("Microbatch must divide effective batch")
    sizes=[math.prod(shape) for _,shape in layout(m)]
    p=sum(sizes);d=m["n_embd"];r=b*m["block_size"];v=m["vocab_size"];h=4*d;att=b*m["n_head"]*m["block_size"]**2
    accumulation=t["batch_size"]//b
    # master, next, gradient, optionally accum ping/pong, and FP32 moments.
    allocation={"weights_and_gradients":p*12,"accumulation":p*8 if accumulation>1 else 0,
      "moment_storage":sum(set(sizes))*8 if offload else p*8,
      "packed_weights":sum((n+1)//2*4 for n in sizes if n>=d*d) if mixed else 0,
      "activation_working_set_estimate":4*(m["n_layer"]*r*d+40*r*d+8*r*h+8*att+2*r*v+v*d+3*d*d),
      "staging_estimate":max(v*d,h*d,r*v,r*h,att)*8,
      "mixed_scratch":8*((max(v*d,h*d,r*v,r*h,att)+1)//2) if mixed else 0}
    return {"parameters":p,"effective_batch":t["batch_size"],"microbatch":b,"accumulation":accumulation,
      "gpu_and_staging_payload_bytes":sum(allocation.values()),"cpu_moment_bytes":p*8 if offload else 0,
      "components":allocation,"qualification":"Estimate excludes arena padding, driver overhead, caches and transient allocations. Measure actual usage."}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("config");ap.add_argument("--microbatch",type=int,default=1);ap.add_argument("--mixed",action="store_true");ap.add_argument("--offload",action="store_true")
    a=ap.parse_args();print(json.dumps(plan(yaml.safe_load(Path(a.config).read_text()),a.microbatch,a.mixed,a.offload),indent=2))
if __name__=="__main__":main()
