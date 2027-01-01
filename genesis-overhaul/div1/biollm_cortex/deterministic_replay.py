"""Deterministic replay: hash-chained event log, seed/config binding."""
from __future__ import annotations
import hashlib, json, random

def _h(s): return hashlib.sha256(s.encode()).hexdigest()
def canonical(obj): return json.dumps(obj,sort_keys=True,separators=(",",":"),default=str)

class ReplayLog:
    def __init__(self,config:dict,seed:int=0):
        self.config=config; self.seed=seed
        self.genesis=_h(canonical({"config":config,"seed":seed}))
        self.events=[]; self._prev=self.genesis
    def append(self,kind:str,payload:dict):
        entry={"seq":len(self.events),"kind":kind,"payload":payload,"prev":self._prev}
        entry["hash"]=_h(canonical(entry)); self._prev=entry["hash"]; self.events.append(entry)
        return entry
    def verify(self):
        prev=self.genesis
        for i,e in enumerate(self.events):
            if e["seq"]!=i or e["prev"]!=prev: return False
            body={k:e[k] for k in ("seq","kind","payload","prev")}
            if _h(canonical(body))!=e["hash"]: return False
            prev=e["hash"]
        return prev==self._prev
    def export(self): return {"genesis":self.genesis,"config":self.config,"seed":self.seed,"events":self.events}

def deterministic_sample(seed:int,n:int,population):
    """Same seed+population => same sample, independent of global RNG state."""
    return random.Random(seed).sample(list(population),n)
