"""Yamanaka protein tokenizer + State config.
GATE: no extraction, no training, no clinical claims. Tokenizer/config plumbing only."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib, json

AMINO_ACIDS="ACDEFGHIKLMNPQRSTVWY"  # 20 standard
SPECIALS=["<pad>","<bos>","<eos>","<unk>","<mask>"]
VOCAB=SPECIALS+list(AMINO_ACIDS)+["X","U","O","B","Z","J","-"]
STOI={t:i for i,t in enumerate(VOCAB)}

class ExtractionGateError(RuntimeError): pass
def assert_no_extraction_or_training(action:str):
    if action.lower() in ("extract","extraction","train","training","clinical","diagnose","treat"):
        raise ExtractionGateError(f"Yamanaka gate: '{action}' not authorized in Div1; extraction unverified, no clinical claims")
    return True

@dataclass(frozen=True)
class StateConfig:
    """Deterministic State config (architecture plumbing only, not a trained model)."""
    vocab_size:int=len(VOCAB); d_model:int=256; n_layers:int=6; n_heads:int=8
    max_len:int=1024; seed:int=0; dropout:float=0.0
    def validate(self):
        if self.vocab_size!=len(VOCAB): raise ValueError("vocab_size must match tokenizer")
        if self.d_model%self.n_heads: raise ValueError("d_model must divide by n_heads")
        if self.dropout!=0.0: raise ValueError("deterministic replay requires dropout=0")
        return self
    def canonical(self): return json.dumps(asdict(self.validate()),sort_keys=True,separators=(",",":"))
    def config_hash(self): return "state1:"+hashlib.sha256(self.canonical().encode()).hexdigest()

class ProteinTokenizer:
    vocab=VOCAB
    def encode(self,seq:str,add_bos_eos=True,strict=False):
        ids=[STOI["<bos>"]] if add_bos_eos else []
        for ch in seq.upper().strip():
            if ch.isspace(): continue
            if ch not in STOI:
                if strict: raise ValueError(f"invalid residue: {ch!r}")
                ids.append(STOI["<unk>"])
            else: ids.append(STOI[ch])
        if add_bos_eos: ids.append(STOI["<eos>"])
        return ids
    def decode(self,ids,skip_specials=True):
        out=[]
        for i in ids:
            if not (0<=i<len(VOCAB)): raise ValueError(f"id out of range: {i}")
            t=VOCAB[i]
            if skip_specials and t in SPECIALS: continue
            out.append(t)
        return "".join(out)
