"""Apply the pinned Cortex patch to an explicitly nominated BioCompute checkout."""
import argparse, subprocess
from pathlib import Path
PIN="2c641a1f40bd9e10b5a096b8ef1c9cd161480d92"
PATCH=Path(__file__).with_name("cortex-vulkan.patch")
def apply(root):
    root=Path(root).resolve()
    def git(*args,check=True):
        return subprocess.run(["git","-C",str(root),*map(str,args)],check=check,capture_output=True,text=True)
    if git("rev-parse","HEAD").stdout.strip()!=PIN:
        raise ValueError("Cortex requires the exact pinned Apex V3.1 revision")
    if git("apply","--reverse","--check",PATCH,check=False).returncode==0:
        return "Already patched"
    if git("status","--porcelain","--untracked-files=no").stdout.strip():
        raise ValueError("Refusing to patch a modified tracked checkout")
    git("apply","--check",PATCH)
    git("apply",PATCH)
    return "Cortex Vulkan patch applied; rebuild the native executable"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source");a=p.parse_args();print(apply(a.source))
