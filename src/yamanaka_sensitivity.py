"""Bounded sensitivity of synthetic dimensionless teaching dynamics."""
from dataclasses import replace
from src.yamanaka_simulation import Scenario,simulate
def sensitivity(scenario=Scenario(),fraction=.1):
    if not 0<fraction<=.5:raise ValueError("fraction must be in (0, .5]")
    base=simulate(scenario);rows=[]
    for field in ("a_to_b","b_to_a"):
        value=getattr(scenario,field)
        for factor in (1-fraction,1+fraction):
            new=min(10,value*factor)
            r=simulate(replace(scenario,**{field:new}))
            rows.append({"parameter":field,"value":new,"end_state_a":r["trajectory"][-1]["state_a"],
                         "delta":r["trajectory"][-1]["state_a"]-base["trajectory"][-1]["state_a"]})
    return {"base":base,"sensitivity":rows,"qualification":"Deterministic synthetic sensitivity, not experimental or clinical uncertainty."}
