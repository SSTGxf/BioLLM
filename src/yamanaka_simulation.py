"""Yamanaka V2 numerical teaching model; not fitted to biological data.

A generic closed two-state population illustrates reversible state transitions.
The user supplies dimensionless rates and time; no clinical or experimental
parameters are inferred, recommended, or optimized.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

@dataclass(frozen=True)
class Scenario:
    fraction_a: float = .8
    a_to_b: float = .1
    b_to_a: float = .05
    duration: float = 10.
    samples: int = 21

    def validate(self):
        for name, upper in (("fraction_a",1),("a_to_b",10),("b_to_a",10),("duration",100)):
            v=getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=upper:
                raise ValueError(f"{name} must be finite in 0..{upper}")
        if type(self.samples)!=int or not 2<=self.samples<=1001:
            raise ValueError("samples must be 2..1001")
        return self

def simulate(scenario):
    s=scenario.validate()
    # dA/dt = -k_ab*A + k_ba*(1-A), with A+B=1.
    total=s.a_to_b+s.b_to_a
    equilibrium=s.b_to_a/total if total else s.fraction_a
    points=[]
    for i in range(s.samples):
        time=s.duration*i/(s.samples-1)
        a=equilibrium+(s.fraction_a-equilibrium)*math.exp(-total*time) if total else s.fraction_a
        points.append({"time":time,"state_a":a,"state_b":1-a})
    return {"model":"yamanaka-two-state-educational-v2","time_unit":"dimensionless",
            "scenario":asdict(s),"trajectory":points,"equilibrium_a":equilibrium,
            "validation":{"mass_conserved":all(abs(x["state_a"]+x["state_b"]-1)<1e-12 for x in points),
                          "bounded":all(0<=x["state_a"]<=1 and 0<=x["state_b"]<=1 for x in points)},
            "limitations":"Synthetic closed two-state model; not a calibrated cellular aging, intervention, or patient prediction."}

def research_prompt(question,result):
    if not isinstance(question,str) or not question.strip() or len(question)>1000:
        raise ValueError("Research question must contain 1..1000 characters")
    first,last=result["trajectory"][0],result["trajectory"][-1]
    return (f"Synthetic two-state demonstration, not biological evidence. "
            f"State A: {first['state_a']:.3f} to {last['state_a']:.3f}; "
            f"dimensionless duration {last['time']:.3g}. Q: {question.strip()}\nA:")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario",type=Path,help="JSON Scenario; defaults to a synthetic demo")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    scenario=Scenario(**json.loads(args.scenario.read_text(encoding="utf-8"))) if args.scenario else Scenario()
    result=simulate(scenario)
    data=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:f.write(data+"\n")
    print(data)

if __name__=="__main__":main()
