"""BioLLM Studio entry point, including packaged worker mode."""
import sys,json
def main():
    if "--portable-check" in sys.argv:
        from src.portable import check
        check();return
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        del sys.argv[1]
        if sys.argv[1]=="sinclair":
            from src.sinclair import export,run
            mode,folder,*options=sys.argv[2:]
            if mode=="export":
                export(folder,options[0])
                print("Saved standalone model in",options[0])
            else:
                prompt,count,temp,seed=options
                run(folder,mode,prompt,int(count),float(temp),int(seed))
            return
        if sys.argv[1]=="starter":
            from src.portable import prepare_starter
            from src import train_rdna as rdna
            from pathlib import Path
            run=Path(sys.argv[2]);large=sys.argv[3]=="147M"
            del sys.argv[1:4]
            backend,_=rdna.load_backend(sys.argv[sys.argv.index("--biocompute")+1])
            device=rdna.select_device(rdna.inventory(backend,sys.argv[sys.argv.index("--build")+1]))
            print("Selected",device["name"],flush=True)
            print("Preparing offline starter in",run,flush=True)
            prepare_starter(run,large)
            rdna.main();return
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
