"""BioLLM Studio entry point, including packaged worker mode."""
import sys,json
def main():
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        del sys.argv[1]
        if sys.argv[1]=="studio-yamanaka":
            from src.yamanaka_sensitivity import sensitivity
            print(json.dumps(sensitivity(),indent=2));return
        if sys.argv[1]=="studio-trinity":
            del sys.argv[1]
            from src.trinity_jobs import main as trinity
            if getattr(sys,"frozen",False):sys.argv.extend(["--studio-exe",sys.executable])
            trinity();return
        from src.train_rdna import main as rdna
        rdna();return
    if "--self-check" in sys.argv:
        from src.studio import ROOT
        from src.train_rdna import resolve_config
        resolve_config(ROOT/"configs/sinclair-150m-cortex.yaml")
        return
    from src.studio import Studio,tk
    win=tk.Tk();Studio(win);win.mainloop()
if __name__=="__main__":main()
