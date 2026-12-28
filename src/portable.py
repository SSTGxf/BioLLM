"""Portable Studio paths and offline starter training."""
from pathlib import Path
import sys, tempfile, yaml, shutil
from src import train_rdna as rdna

HOME=Path(sys.executable).resolve().parent if getattr(sys,"frozen",False) else rdna.ROOT
RUNTIME=HOME/"runtime"
SOURCE=HOME/"source"/"BioLLM" if getattr(sys,"frozen",False) else rdna.ROOT

def prepare_starter(run,large=False):
    cfg=rdna.resolve_config(SOURCE/"configs"/("sinclair-150m-cortex.yaml" if large else "sinclair-v0.5.yaml"))
    cfg["data"]={"train_corpus":str(SOURCE/"data/qa_pairs.txt"),"val_corpus":str(SOURCE/"data/qa_mechanisms.txt")}
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"starter.yaml"
        p.write_text(yaml.safe_dump(cfg),encoding="utf-8")
        return rdna.prepare(p,run,SOURCE/"model/sinclair-v0.1/tokenizer.json")

def check():
    from src.studio import Studio,tk
    backend,_=rdna.load_backend(RUNTIME)
    assert backend.VERSION=="0.9.7.1-cortex"
    for name in ("biocompute_info","biocompute_apex_v2"):
        backend.exe(backend.Settings(build=str(RUNTIME)),name)
    for name in ("apex_v2_ops","apex_v2_attention","apex_v2_gemm","apex_v22_norm_grad"):
        assert (RUNTIME/(name+".spv")).stat().st_size>0
    with tempfile.TemporaryDirectory() as tmp:
        for large in (False,True):
            run=Path(tmp)/str(large)
            data=prepare_starter(run,large)
            assert data["parameters"]==(146849792 if large else 54419200)
            _,cfg,_=rdna.load_run(run)
            s=rdna.settings_for(backend,cfg,RUNTIME,{"index":0},"cortex-fp32",1,5120,25,10)
            backend.train_command(s,run/"train.u32",run/"val.u32",run/"result.bin",run/"options.txt")
    win=tk.Tk();win.withdraw();app=Studio(win);win.update_idletasks()
    assert Path(app.val("backend"))==RUNTIME and Path(app.val("build"))==RUNTIME
    assert app.tabs.select()==str(app.training_tab)
    assert app.val("model")=="54M" and app.val("profile")=="v31-fp32"
    assert app.val("device")=="auto"
    app.loss=[8.5,7.3]
    app.draw()
    assert any(app.chart.type(item)=="line" for item in app.chart.find_all())
    app.vars["model"].set("147M")
    assert app.val("profile")=="cortex-fp32" and app.val("microbatch")=="1"
    app.vars["model"].set("54M")
    assert app.val("profile")=="v31-fp32"
    app.yamanaka()
    win.destroy()
    print("Extracted Studio UI, backend, shaders and both starter datasets checked")
