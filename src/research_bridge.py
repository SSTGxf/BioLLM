"""Sinclair + Yamanaka: explicit typed simulation, optional local narrative."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.yamanaka_simulation import Scenario,simulate,research_prompt

def research(question,scenario,narrator=None):
    result=simulate(scenario)
    prompt=research_prompt(question,result)
    return {"question":question,"simulation":result,
            "sinclair_narrative":narrator(prompt) if narrator else None,
            "narrative_status":"unverified model-generated interpretation" if narrator else "not requested",
            "evidence_status":"synthetic numerical demonstration only; not biological evidence"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--question",required=True);p.add_argument("--scenario",type=Path)
    p.add_argument("--run");p.add_argument("--biocompute");p.add_argument("--build")
    p.add_argument("--device",default="auto");p.add_argument("--tokens",type=int,default=32)
    a=p.parse_args()
    scenario=Scenario(**json.loads(a.scenario.read_text(encoding="utf-8"))) if a.scenario else Scenario()
    narrator=None
    if a.run:
        if not a.biocompute or not a.build:p.error("--run requires --biocompute and --build")
        from src.train_rdna import load_backend,inventory,select_device,generate
        backend,_=load_backend(a.biocompute)
        device=select_device(inventory(backend,a.build),a.device)
        narrator=lambda prompt:generate(a.run,backend,a.build,device,prompt,a.tokens)
    print(json.dumps(research(a.question,scenario,narrator),indent=2,allow_nan=False))

if __name__=="__main__":main()
