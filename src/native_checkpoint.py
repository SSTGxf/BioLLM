"""Read the BioCompute BTC2 checkpoint format (v0.9.6/v0.9.7.1).

Native AdamW state is kept in the binary. Export is inference/weights only.
"""
import math
import struct
from pathlib import Path

MAGIC = 0x32435442

def layout(model):
    v, d, t, n = (model[k] for k in ("vocab_size", "n_embd", "block_size", "n_layer"))
    yield "token_emb.weight", (v, d)
    yield "pos_emb.weight", (t, d)
    for i in range(n):
        for k, shape in (
            ("ln1.weight", (d,)), ("ln1.bias", (d,)),
            ("attn.query.weight", (d,d)), ("attn.key.weight", (d,d)),
            ("attn.value.weight", (d,d)), ("attn.proj.weight", (d,d)),
            ("attn.proj.bias", (d,)), ("ln2.weight", (d,)), ("ln2.bias", (d,)),
            ("mlp.0.weight", (4*d,d)), ("mlp.0.bias", (4*d,)),
            ("mlp.2.weight", (d,4*d)), ("mlp.2.bias", (d,)),
        ):
            yield f"blocks.{i}.{k}", shape
    yield "ln_f.weight", (d,)
    yield "ln_f.bias", (d,)

def parameter_count(model):
    return sum(math.prod(shape) for _, shape in layout(model))

def inspect_checkpoint(path, model):
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(56)
    if len(header) != 56:
        raise ValueError("Truncated native checkpoint header")
    magic, version, batch, t, d, h, n, v, drop, lr, step, count = struct.unpack("<12I", header[:48])
    expected = tuple(model[k] for k in ("block_size", "n_embd", "n_head", "n_layer", "vocab_size"))
    if magic != MAGIC or version not in (1,2) or (t,d,h,n,v) != expected:
        raise ValueError("Native checkpoint format/architecture mismatch")
    if count != len(list(layout(model))) or not 1 <= batch <= 8 or step < 1:
        raise ValueError("Invalid native checkpoint metadata")
    expected_bytes = 56 + parameter_count(model)*12 + (16 if version == 2 else 0)
    if path.stat().st_size != expected_bytes:
        raise ValueError("Truncated or oversized native checkpoint")
    if version == 2:
        with path.open("rb") as f:
            f.seek(-16,2)
            marker, scale, good, mixed = struct.unpack("<IfII",f.read(16))
        if marker != 0x53434c32 or not math.isfinite(scale) or not 1 <= scale <= 32768 or math.frexp(scale)[0] != .5 or good >= 128 or mixed not in (0,1) or (not mixed and scale != 1):
            raise ValueError("Invalid dynamic scaling trailer")
    return {"format":version,"batch":batch,"step":step,"parameters":parameter_count(model)}

def export_torch(path, config, output, val_loss=None):
    import numpy as np
    import torch
    info = inspect_checkpoint(path, config["model"])
    state = {}
    with open(path, "rb") as f:
        f.seek(56)
        for key, shape in layout(config["model"]):
            n=math.prod(shape)
            weights=np.frombuffer(f.read(n*4), dtype="<f4").copy()
            if len(weights)!=n or not np.isfinite(weights).all():
                raise ValueError(f"Invalid native weights: {key}")
            state[key]=torch.from_numpy(weights.astype(np.float32,copy=False).reshape(shape))
            f.seek(n*8,1)  # skip native first and second moments
    state["head.weight"] = state["token_emb.weight"]
    with Path(output).open("xb") as f:
        torch.save({"model_state":state,"config":config,"step":info["step"],
                    "val_loss":val_loss,"native_weights_only":True},f)
    return info
