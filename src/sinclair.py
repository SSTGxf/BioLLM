"""Local Sinclair inference. No GPU, trainer, optimizer or original corpus required."""
import json
import math
import tempfile
from pathlib import Path
import numpy as np
from src.native_checkpoint import layout, parameter_count
from src.tokenizer import BPETokenizer
from src import train_rdna as rdna


def validate(model):
    d, h, n, t, v = (model[k] for k in ('n_embd','n_head','n_layer','block_size','vocab_size'))
    if not all(type(x) is int and 1 <= x <= limit for x,limit in
               zip((d,h,n,t,v),(1024,32,12,128,8000))) or d % h:
        raise ValueError("Invalid Sinclair architecture")


def weights(path, model, native):
    validate(model)
    result = {}
    with path.open('rb') as f:
        if native:
            f.seek(56)
        for key, shape in layout(model):
            count = math.prod(shape)
            a = np.fromfile(f, dtype='<f4', count=count).reshape(shape)
            if not np.isfinite(a).all():
                raise ValueError(f"Invalid tensor {key}")
            result[key] = a
            if native:
                f.seek(count*8, 1)
        if not native and f.read(1):
            raise ValueError("Unexpected weights suffix")
    return result


def load(folder):
    folder = Path(folder)
    if (folder/'sinclair.json').exists():
        card = rdna.read_json(folder/'sinclair.json')
        if card['format'] != 'sinclair-f32-v1':
            raise ValueError("Unsupported model format")
        for name in ['weights.f32','tokenizer.json']:
            if rdna.sha(folder/name) != card['files'][name]:
                raise ValueError(f"Damaged {name}")
        w = weights(folder/'weights.f32',card['model'],False)
    else:
        folder,cfg,_ = rdna.load_run(folder)
        path,report = rdna.latest_checkpoint(folder,cfg)
        card = dict(model=cfg['model'],step=report['step'],source_sha256=report['checkpoint_sha256'])
        w = weights(path,card['model'],True)
    tok = BPETokenizer.load(folder/'tokenizer.json')
    if set(tok.itos) != set(range(card['model']['vocab_size'])):
        raise ValueError("Tokenizer does not match vocabulary")
    return card,tok,w


def export(folder, destination):
    target = Path(destination).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    card, tok, w = load(folder)
    # Stage on the same filesystem so readers only see complete exports.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".sinclair-") as tmp:
        out = Path(tmp) / "model"
        out.mkdir()
        tok.save(out/'tokenizer.json')
        with (out/'weights.f32').open('xb') as f:
            for tensor in w.values():
                tensor.tofile(f)
        files = {name:rdna.sha(out/name) for name in ('weights.f32','tokenizer.json')}
        rdna.put_json(out/'sinclair.json',dict(card,format='sinclair-f32-v1',files=files))
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        out.rename(target)


def softmax(x):
    y = np.exp(x-x.max(axis=-1,keepdims=True))
    return y/y.sum(axis=-1,keepdims=True)


def logits(m,w,ids):
    length = len(ids)
    heads = m['n_head']
    x = w['token_emb.weight'][ids]+w['pos_emb.weight'][:length]
    def norm(x,key):
        return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*w[key+'.weight']+w[key+'.bias']
    mask = np.triu(np.full((length,length),-np.inf,dtype=np.float32),1)
    for i in range(m['n_layer']):
        p = f'blocks.{i}.'
        z = norm(x,p+'ln1')
        q,k,v = [(z@w[p+'attn.'+name+'.weight'].T).reshape(length,heads,-1).transpose(1,0,2)
                 for name in ('query','key','value')]
        att = softmax(q@k.transpose(0,2,1)/math.sqrt(q.shape[-1])+mask)
        a = (att@v).transpose(1,0,2).reshape(length,-1)
        x = x + a@w[p+'attn.proj.weight'].T + w[p+'attn.proj.bias']
        z = norm(x,p+'ln2')@w[p+'mlp.0.weight'].T + w[p+'mlp.0.bias']
        z = .5*z*(1+np.tanh(.7978845608*(z+.044715*z**3)))
        x = x + z@w[p+'mlp.2.weight'].T + w[p+'mlp.2.bias']
    return norm(x,'ln_f')@w['token_emb.weight'].T


def run(folder, mode, prompt, count, temperature, seed):
    card,tok,w = load(folder)
    m = card['model']
    ids = tok.encode(prompt)
    if not ids or not prompt.strip():
        raise ValueError("Enter text to evaluate or continue")
    print(f"Sinclair · {parameter_count(m):,} parameters · step {card['step']} · CPU",flush=True)
    if mode == 'score':
        if not 2 <= len(ids) <= m['block_size']+1:
            raise ValueError(f"Score between 2 and {m['block_size']+1} tokens")
        y = logits(m,w,ids[:-1]).astype(float)
        y -= y.max(1,keepdims=True)
        loss = (np.log(np.exp(y).sum(1))-y[np.arange(len(y)),ids[1:]]).mean()
        print(f"Targets {len(y)} · Mean loss {loss:.5f} · Perplexity {math.exp(loss):.3f}")
        return
    if not 1 <= count <= 256 or not 0 <= temperature <= 2:
        raise ValueError("Use 1–256 tokens and temperature 0–2")
    rng = np.random.default_rng(seed)
    for _ in range(count):
        y = logits(m,w,ids[-m['block_size']:])[-1].astype(float)
        token = int(rng.choice(len(y),p=softmax(y/temperature))) if temperature else int(y.argmax())
        ids.append(token)
        print(tok.decode([token]),end='',flush=True)
    print()
