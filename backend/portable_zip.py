"""Build a portable offline distribution with the exact tracked source files."""
from pathlib import Path
import subprocess,zipfile,hashlib
def tracked(root):
    names=subprocess.check_output(["git","-C",str(root),"ls-files","-z"]).decode().split("\0")
    return [Path(p) for p in names if p]
def main():
    output=Path("BioLLM-Studio-Unified-RC1-Windows-x64.zip")
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED) as z:
        z.write("dist/BioLLM-Studio.exe","BioLLM-Studio.exe")
        z.write("docs/UNIFIED-RC1.md","START-HERE.txt")
        for name in ("biocompute_info.exe","biocompute_apex_v2.exe"):
            z.write(Path("native-build/Release")/name,"runtime/"+name)
        for p in Path("native-build").glob("*.spv"):z.write(p,"runtime/"+p.name)
        z.write("BioCompute-RDNA/tools/biocompute_cli.py","runtime/tools/biocompute_cli.py")
        for root,name in [(Path("."),"BioLLM"),(Path("BioCompute-RDNA"),"BioCompute-RDNA")]:
            for p in tracked(root):z.write(root/p,"source/"+name+"/"+p.as_posix())
    output.with_suffix(".sha256").write_text(hashlib.sha256(output.read_bytes()).hexdigest()+"  "+output.name+"\n")
if __name__=="__main__":main()
