"""Create a review-only Trinity local allowlist snippet for independent jobs.

Does not edit worker configs, expose tokens, or execute commands on remote nodes.
Trinity v0.2.1 enforces fixed absolute argv and timeouts <= 3600s.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]

def profiles(python, *, scenario=None, run=None, biocompute=None, build=None, steps=100, device="auto", profile="fp32", microbatch=1, studio_exe=None):
    python=Path(python).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Python executable not found: {python}")
    if studio_exe:
        exe=Path(studio_exe).resolve()
        if not exe.is_file() or scenario:raise ValueError("Packaged Studio supports the built-in demonstration only")
        yama=[str(exe),"--worker","studio-yamanaka"]
        native=[str(exe),"--worker","train"]
    else:
        yama=[str(python),str(ROOT/"src/yamanaka_simulation.py")]
        native=[str(python),str(ROOT/"src/train_rdna.py"),"train"]
    result={"yamanaka_demo":{"argv":yama,"timeout":60}}
    if scenario:
        scenario=Path(scenario).resolve()
        if not scenario.is_file(): raise FileNotFoundError(scenario)
        result["yamanaka_demo"]["argv"]+=["--scenario",str(scenario)]
    if any((run,biocompute,build)):
        if not all((run,biocompute,build)) or not 1<=steps<=1000:
            raise ValueError("Native training job needs run/backend/build and 1..1000 target steps")
        run,biocompute,build=map(lambda p:Path(p).resolve(),(run,biocompute,build))
        if not (run/"manifest.json").is_file() or not (biocompute/"tools/biocompute_cli.py").is_file() or not build.is_dir():
            raise ValueError("Prepare the run and build BioCompute locally on the approved worker")
        result["sinclair_rdna"]={"argv":[*native,
            "--run",str(run),"--biocompute",str(biocompute),"--build",str(build),"--device",str(device),
            "--steps",str(steps),"--profile",profile,"--microbatch",str(microbatch),"--interval","25"],"timeout":3600}
    return {"profiles":result}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--scenario");p.add_argument("--run");p.add_argument("--biocompute");p.add_argument("--build")
    p.add_argument("--steps",type=int,default=100);p.add_argument("--device",default="auto")
    p.add_argument("--profile",default="fp32");p.add_argument("--microbatch",type=int,default=1);p.add_argument("--studio-exe")
    a=p.parse_args()
    print(json.dumps(profiles(a.python,scenario=a.scenario,run=a.run,biocompute=a.biocompute,build=a.build,steps=a.steps,device=a.device,profile=a.profile,microbatch=a.microbatch,studio_exe=a.studio_exe),indent=2))

if __name__=="__main__":main()
