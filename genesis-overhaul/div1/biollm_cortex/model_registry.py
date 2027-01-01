"""Sinclair model registry. Balanced benchmark is primary; no winner without reevaluation."""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class ModelEntry:
    name:str; version:str; context_tokens:int; status:str="candidate"
    balanced_score:float|None=None; heuristic_baseline:float|None=None
    gate_percent:float|None=None; notes:str=""
    def validate(self):
        if self.name not in ("Sinclair","Yamanaka"): raise ValueError("unknown model family")
        if self.context_tokens<=0: raise ValueError("context>0")
        if self.status not in ("candidate","frozen","evaluated","winner","blocked"): raise ValueError("bad status")
        # Sinclair context is 128 tokens, not 128k (guard against unit error)
        if self.name=="Sinclair" and self.context_tokens>100000: raise ValueError("Sinclair context unit error suspected")
        return self

class ModelRegistry:
    def __init__(self): self._e={}
    def register(self,e:ModelEntry):
        e.validate(); key=(e.name,e.version)
        if key in self._e: raise ValueError(f"duplicate {key}")
        self._e[key]=e; return e
    def get(self,name,version): return self._e.get((name,version))
    def declare_winner(self,name,version,reevaluated_versions):
        """Winner only if every listed version has a balanced score + baseline."""
        missing=[v for v in reevaluated_versions
                 if not (self.get(name,v) and self.get(name,v).balanced_score is not None
                         and self.get(name,v).heuristic_baseline is not None)]
        if missing: raise ValueError(f"balanced reevaluation incomplete: {missing}")
        best=max((self.get(name,v) for v in reevaluated_versions),key=lambda x:x.balanced_score)
        if best.version!=version: raise ValueError(f"not best balanced: {best.version}")
        best.status="winner"; return best
    def list(self): return [self._e[k] for k in sorted(self._e)]

def seed_registry():
    r=ModelRegistry()
    r.register(ModelEntry("Sinclair","v0.3",128,status="evaluated",gate_percent=45.0,
                          notes="Passed 45% gate (historical record); balanced reevaluation v0.1-v0.4 still required for winner."))
    r.register(ModelEntry("Yamanaka","v0.2.3",128,status="frozen",
                          notes="Frozen pre-evaluation; extraction unverified; no extraction/training authorized here."))
    return r
