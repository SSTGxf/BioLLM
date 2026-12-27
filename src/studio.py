"""BioLLM Studio desktop controller. All training actions use the real native CLI."""
import json,os,queue,re,subprocess,sys,threading,tempfile
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import yaml
from src import train_rdna as rdna
from src.memory_plan import plan
from src.portable import RUNTIME
from datetime import datetime

ROOT=rdna.ROOT
def worker_command(args):
    if getattr(sys,"frozen",False):return [sys.executable,"--worker",*map(str,args)]
    return [sys.executable,str(ROOT/"studio.py"),"--worker",*map(str,args)]

class Job:
    def __init__(self,events):
        self.events=events;self.active=False;self.stop_path=None;self.stop_pending=False
    def start(self,args):
        if self.active:raise RuntimeError("A job is already running")
        self.active=True;self.training=args[0] in ("train","starter");self.stop_path=None;self.stop_pending=False
        def run():
            try:
                p=subprocess.Popen(worker_command(args),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                  text=True,encoding="utf-8",errors="replace",env={**os.environ,"PYTHONIOENCODING":"utf-8"},
                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                with p.stdout:
                    for line in p.stdout:self.events.put(("line",line))
                self.events.put(("done",p.wait()))
            except Exception as exc:self.events.put(("line",f"ERROR: {exc}\n"));self.events.put(("done",1))
        threading.Thread(target=run,daemon=True).start()
    def stop(self):
        self.stop_pending=True
        if self.stop_path:self.stop_path.touch(exist_ok=True)
    def observe(self,line):
        match=re.search(r"\| stop file: (.+)",line)
        if match:
            self.stop_path=Path(match[1].strip())
            if self.stop_pending:self.stop()

class Studio:
    def __init__(self,window):
        self.window=window;window.title("BioLLM Studio · Cortex RC2");window.geometry("1170x800");window.minsize(900,650)
        window.configure(bg="#111421")
        style=ttk.Style(window);style.theme_use("clam")
        style.configure(".",background="#171b2b",foreground="#e8eaf3",fieldbackground="#252b3f",font=("Segoe UI",10))
        style.configure("TButton",background="#303952",padding=7)
        style.configure("TNotebook.Tab",padding=10)
        style.configure("Header.TLabel",font=("Segoe UI",20,"bold"),foreground="#c9b9ff")
        style.configure("Metric.TLabel",font=("Segoe UI",15,"bold"),foreground="#b6a2ff")
        style.map("TCombobox",fieldbackground=[("readonly","#252b3f")],foreground=[("readonly","#ffffff")])
        style.map("TNotebook.Tab",background=[("selected","#6647ae"),("!selected","#272d45")],foreground=[("selected","white"),("!selected","#dcdff5")])
        style.map("TButton",background=[("active","#58438a")])
        window.option_add("*TCombobox*Listbox.foreground","#111421")
        window.option_add("*TCombobox*Listbox.background","white")
        self.events=queue.Queue();self.job=Job(self.events);self.loss=[]
        self.vars={k:tk.StringVar(value=v) for k,v in {
          "backend":os.getenv("BIOCOMPUTE_ROOT",""),"build":os.getenv("BIOCOMPUTE_BUILD",""),
          "run":str(Path.home()/"BioLLM"/"runs"/"sinclair"),"train":"","val":"",
          "model":"54M","profile":"fp32","device":"auto","steps":"100","microbatch":"1","budget":"5120","interval":"25",
          "resume":"","prompt":"What is a cell?"}.items()}
        self.bundled=(RUNTIME/"tools/biocompute_cli.py").is_file()
        if self.bundled:
            for key in ("backend","build"):self.vars[key].set(str(RUNTIME))
            self.vars["steps"].set("10")
        top=ttk.Frame(window,padding=16);top.pack(fill="x")
        ttk.Label(top,text="BioLLM Studio",style="Header.TLabel").pack(side="left")
        self.status=tk.StringVar(value="Bundled Cortex · Ready for GPU check" if self.bundled else "Select a runtime")
        ttk.Label(top,textvariable=self.status).pack(side="right")
        tabs=ttk.Notebook(window);tabs.pack(fill="both",expand=True,padx=14)
        train=ttk.Frame(tabs,padding=12);tabs.add(train,text="Training")
        shortcut=ttk.Frame(train);shortcut.pack(fill="x",pady=8)
        ttk.Button(shortcut,text="Train offline starter",command=lambda:self.safe(self.starter)).pack(side="left")
        ttk.Label(shortcut,text="  New run · Included biology Q&A · Automatic Navi 10 detection").pack(side="left")
        config=ttk.Frame(train)
        if not self.bundled:config.pack(fill="x")
        def toggle():
            if config.winfo_manager():config.pack_forget()
            else:config.pack(after=shortcut,fill="x")
        ttk.Button(shortcut,text="Custom data / paths",command=toggle).pack(side="right")
        entries=[("BioCompute source","backend",True),("Vulkan build directory","build",True),("Prepared run folder","run",True),
                 ("Training text","train",False),("Validation text","val",False),("Resume checkpoint (optional)","resume",False)]
        for i,(label,key,folder) in enumerate(entries):
            ttk.Label(config,text=label).grid(row=i,column=0,sticky="w",pady=2)
            ttk.Entry(config,textvariable=self.vars[key]).grid(row=i,column=1,sticky="ew",padx=10,pady=2)
            ttk.Button(config,text="Browse",command=lambda k=key,f=folder:self.browse(k,f)).grid(row=i,column=2,pady=2)
        config.columnconfigure(1,weight=1)
        settings=ttk.Frame(train);settings.pack(fill="x",pady=8)
        for i,(label,key,options) in enumerate([("Model","model",("54M","147M")),("Profile","profile",("reference","fp32","mixed","v31-fp32","v31-mixed",*rdna.CORTEX_PROFILES)),("Adapter","device",None),("Steps","steps",None),("Microbatch","microbatch",None),("Budget MiB","budget",None),("Save interval","interval",None)]):
            ttk.Label(settings,text=label).grid(row=0,column=i,sticky="w")
            widget=ttk.Combobox(settings,textvariable=self.vars[key],values=options,state="readonly",width=20 if key=="profile" else 8) if options else ttk.Entry(settings,textvariable=self.vars[key],width=10)
            widget.grid(row=1,column=i,padx=(0,6),sticky="ew")
        self.vars["model"].trace_add("write",lambda *_:self.vars["profile"].set("cortex-fp32" if self.val("model")=="147M" else "fp32"))
        actions=ttk.Frame(train);actions.pack(fill="x",pady=5)
        for label,cmd in [("Detect GPU",self.detect),("Memory estimate",self.estimate),("Prepare dataset",self.prepare),("Start / Resume",self.train),("Pause safely",self.pause),("Use latest checkpoint",self.latest)]:
            ttk.Button(actions,text=label,command=lambda c=cmd:self.safe(c)).pack(side="left",padx=3)
        self.metric=tk.StringVar(value="Step —   Loss —   Tokens/s —   Allocated —")
        ttk.Label(train,textvariable=self.metric,style="Metric.TLabel").pack(anchor="w",pady=5)
        self.chart=tk.Canvas(train,height=115,bg="#111421",highlightthickness=0);self.chart.pack(fill="x");self.chart.bind("<Configure>",lambda e:self.draw())
        self.log=tk.Text(train,height=10,bg="#111421",fg="#d5d8e5",insertbackground="white",font=("Consolas",10),wrap="word");self.log.pack(fill="both",expand=True,pady=5)
        chat=ttk.Frame(tabs,padding=14);tabs.add(chat,text="Sinclair")
        ttk.Entry(chat,textvariable=self.vars["prompt"]).pack(fill="x")
        ttk.Button(chat,text="Generate from latest checkpoint",command=lambda:self.safe(self.generate)).pack(anchor="w",pady=10)
        ttk.Label(chat,text="Generated text is unverified and not medical advice. Output appears below.").pack(anchor="w")
        self.chat=tk.Text(chat,bg="#111421",fg="#ddddeb",wrap="word");self.chat.pack(fill="both",expand=True)
        research=ttk.Frame(tabs,padding=14);tabs.add(research,text="Yamanaka / Trinity")
        ttk.Label(research,text="Synthetic model demonstration and local allowlisted job profiles.").pack(anchor="w")
        ttk.Button(research,text="Run Yamanaka numerical demonstration",command=lambda:self.safe(self.yamanaka)).pack(anchor="w",pady=6)
        ttk.Button(research,text="Generate Trinity worker profiles",command=lambda:self.safe(self.trinity)).pack(anchor="w")
        self.research=tk.Text(research,bg="#111421",fg="#ddddeb",wrap="word");self.research.pack(fill="both",expand=True,pady=8)
        self.output=self.log;self.metrics={};self.window.after(100,self.poll);window.protocol("WM_DELETE_WINDOW",self.close)
    def val(self,key):return self.vars[key].get().strip()
    def browse(self,key,folder):
        p=filedialog.askdirectory() if folder else filedialog.askopenfilename()
        if p:self.vars[key].set(p)
    def safe(self,fn):
        try:fn()
        except Exception as exc:messagebox.showerror("BioLLM Studio",str(exc))
    def config(self):
        return rdna.resolve_config(ROOT/"configs"/("sinclair-150m-cortex.yaml" if self.val("model")=="147M" else "sinclair-v0.5.yaml"))
    def runtime(self):
        if not self.val("backend") or not self.val("build"):raise ValueError("Select BioCompute source and build directories")
        return ["--biocompute",self.val("backend"),"--build",self.val("build"),"--device",self.val("device")]
    def launch(self,args,output=None):
        if self.job.active:raise RuntimeError("Wait for the active job")
        self.output=output or self.log;self.output.delete("1.0","end")
        self.job.start(args);self.status.set("Running")
    def detect(self):self.launch(["info",*self.runtime()])
    def estimate(self):
        p=plan(self.config(),int(self.val("microbatch")),"mixed" in self.val("profile"),self.val("profile").endswith("offload"))
        self.log.insert("end",json.dumps(p,indent=2)+"\n")
    def prepare(self):
        if not self.val("train") or not self.val("val"):raise ValueError("Choose separate training and validation text files")
        cfg=self.config();cfg["data"]={"train_corpus":str(Path(self.val("train")).resolve()),"val_corpus":str(Path(self.val("val")).resolve())}
        # Temp config maintained until prepare process reads it.
        f=tempfile.NamedTemporaryFile(mode="w",suffix=".yaml",delete=False,encoding="utf-8")
        with f:yaml.safe_dump(cfg,f)
        self.prepare_temp=Path(f.name)
        self.launch(["prepare","--config",f.name,"--run",self.val("run")])
    def starter(self):
        if self.job.active:raise RuntimeError("Wait for the current job")
        if self.val("device")!="auto":raise ValueError("Use auto for the offline starter")
        steps=int(self.val("steps"))
        if not 1<=steps<=100:raise ValueError("Choose 1–100 starter steps. Continue using Resume after that.")
        if self.val("model")=="147M" and self.val("profile") not in rdna.CORTEX_PROFILES:
            raise ValueError("Choose a cortex profile for 147M")
        run=Path.home()/"BioLLM"/"runs"/(self.val("model")+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        self.vars["run"].set(str(run));self.vars["resume"].set("")
        self.train(True)
    def train(self,starter=False):
        args=["train","--run",self.val("run"),*self.runtime(),"--profile",self.val("profile"),"--steps",self.val("steps"),
              "--microbatch",self.val("microbatch"),"--budget-mib",self.val("budget"),"--interval",self.val("interval")]
        if self.val("resume"):args+=["--resume",self.val("resume")]
        if starter:args=["starter",self.val("run"),self.val("model"),*args]
        self.loss=[];self.metrics={};self.launch(args)
    def latest(self):
        run,cfg,_=rdna.load_run(self.val("run"));p,report=rdna.latest_checkpoint(run,cfg)
        self.vars["resume"].set(str(p));self.log.insert("end",f"Checkpoint step {report['step']} selected. Keep original profile and batch.\n")
    def pause(self):
        if not self.job.active or not self.job.training:raise ValueError("No active training job")
        self.job.stop();self.status.set("Pause requested at next training step")
    def generate(self):self.launch(["generate","--run",self.val("run"),*self.runtime(),"--prompt",f"Q: {self.val('prompt')}\nA:","--tokens","32"],self.chat)
    def yamanaka(self):self.launch(["studio-yamanaka"],self.research)
    def trinity(self):
        self.launch(["studio-trinity","--run",self.val("run"),*self.runtime(),"--steps",self.val("steps"),"--profile",self.val("profile"),"--microbatch",self.val("microbatch")],self.research)
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="line":
                    self.output.insert("end",value);self.output.see("end");self.job.observe(value)
                    for k,v in re.findall(r"(step|loss|tokens_per_second|allocated_bytes_including_staging)=([0-9.eE+\-]+)",value):
                        self.metrics[k]=float(v)
                    if value.startswith("step=") and "loss" in self.metrics:self.loss.append(self.metrics["loss"]);self.draw()
                    m=self.metrics;self.metric.set(f"Step {m.get('step','—')}   Loss {m.get('loss','—')}   Tokens/s {m.get('tokens_per_second','—')}   Allocated {round(m['allocated_bytes_including_staging']/2**20) if 'allocated_bytes_including_staging' in m else '—'} MiB")
                else:
                    self.job.active=False;self.status.set("Completed" if value==0 else f"Failed (exit {value})")
                    if hasattr(self,"prepare_temp"):self.prepare_temp.unlink(missing_ok=True);del self.prepare_temp
        except queue.Empty:pass
        self.window.after(100,self.poll)
    def draw(self):
        c=self.chart;c.delete("all");w=c.winfo_width();h=c.winfo_height()
        c.create_text(10,12,text="Training loss (observed)",anchor="w",fill="#b6a2ff")
        if len(self.loss)<2:return
        data=self.loss[-300:];lo=min(data);span=max(max(data)-lo,1e-8)
        points=[(10+i*(w-20)/(len(data)-1),h-10-(x-lo)*(h-35)/span) for i,x in enumerate(data)]
        c.create_line(*[q for p in points for q in p],fill="#a98aff",width=2)
    def close(self):
        if self.job.active:
            messagebox.showinfo("Active job","Pause safely and wait for checkpoint completion before closing.");return
        self.window.destroy()
