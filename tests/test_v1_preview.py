import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from dataclasses import dataclass, make_dataclass
from unittest.mock import patch

import yaml

from src import train_rdna as rdna
from src.native_checkpoint import inspect_checkpoint,layout,parameter_count,MAGIC
from src.yamanaka_simulation import Scenario,simulate
from src.research_bridge import research
from src.trinity_jobs import profiles
from data.build_corpus import sample_slices

class FakeBackend:
    VERSION="0.9.6"

    @staticmethod
    def Settings(**kw):
        class S:
            def __init__(self,**kw): self.__dict__.update(kw)
            def validate(self): return self
        return S(**kw)

class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.config=yaml.safe_load((rdna.ROOT/"configs/sinclair-v0.5.yaml").read_text())
        self.config["model"].update(block_size=4,n_embd=8,n_head=2,n_layer=2)
        self.config["tokenizer"]["vocab_size"]=200
        self.config["training"].update(steps=10,batch_size=2,warmup_steps=2)
        train=self.root/"train.txt";val=self.root/"val.txt"
        train.write_text("Green leaves capture sunlight. Chlorophyll absorbs light. "*30)
        val.write_text("A nucleus contains inherited genetic information. "*20)
        self.config["data"]={"train_corpus":str(train),"val_corpus":str(val)}
        self.cfg=self.root/"config.yaml"
        self.cfg.write_text(yaml.safe_dump(self.config))
        self.run=self.root/"run"

    def prepare(self):
        return rdna.prepare(self.cfg,self.run)

    def test_prepare_and_integrity(self):
        result=self.prepare()
        self.assertGreater(result["sources"]["train"]["tokens"],4)
        _,cfg,manifest=rdna.load_run(self.run)
        self.assertEqual(manifest["parameters"],parameter_count(cfg["model"]))
        self.assertEqual(result["tokenizer_origin"],"trained on training split only")
        with self.assertRaises(FileExistsError):self.prepare()
        with (self.run/"train.u32").open("ab") as f:f.write(b"bad")
        with self.assertRaisesRegex(ValueError,"artifact changed"):rdna.load_run(self.run)

    def test_overlap_and_sealed(self):
        for a,b in (("same text","same text"),("long sentence here","sentence here")):
            with self.assertRaises(ValueError):rdna.audit_split(a,b)
        q=rdna.read_json(rdna.ROOT/"data/benchmark/biology_qa_benchmark_v04.json")["questions"][0]["question"]
        with self.assertRaisesRegex(ValueError,"Sealed"):rdna.audit_split(q,"independent different text")

    def test_native_limits_and_parameter_count(self):
        small=yaml.safe_load((rdna.ROOT/"configs/sinclair-v0.5.yaml").read_text())
        small["model"]["vocab_size"]=8000
        self.assertEqual(parameter_count(small["model"]),54419200)
        large=yaml.safe_load((rdna.ROOT/"configs/sinclair-150m.yaml").read_text())
        large["model"]["vocab_size"]=8000
        self.assertTrue(145_000_000<parameter_count(large["model"])<150_000_000)
        with self.assertRaisesRegex(ValueError,"PyTorch"):rdna.validate_config(large)

    def test_device_selection(self):
        gpu={"index":1,"name":"AMD Radeon RX 5700 XT","vendor":4098,"device_id":0x731f}
        cpu={"index":0,"name":"llvmpipe","vendor":65541,"device_id":0}
        self.assertEqual(rdna.select_device([cpu,gpu]),gpu)
        with self.assertRaises(ValueError):rdna.select_device([cpu])
        with self.assertRaises(ValueError):rdna.select_device([cpu,gpu],"0")
        self.assertEqual(rdna.select_device([cpu],"0",True),cpu)
        with self.assertRaises(ValueError):rdna.select_device([gpu,dict(gpu,index=2)])

    def test_settings_preserve_schedule(self):
        self.prepare()
        _,cfg,_=rdna.load_run(self.run)
        device={"index":1}
        s=rdna.settings_for(FakeBackend,cfg,self.root,device,"fp32",1,1024,5,3)
        self.assertEqual((s.steps,s.schedule,s.accumulation),(3,10,2))
        with self.assertRaisesRegex(ValueError,"divide"):rdna.settings_for(FakeBackend,cfg,self.root,device,"fp32",3,1024,5,3)
        with self.assertRaisesRegex(ValueError,"V3.1"):rdna.settings_for(FakeBackend,cfg,self.root,device,"v31-fp32",1,1024,5,3)

    def test_checkpoint_format(self):
        self.prepare()
        _,cfg,_=rdna.load_run(self.run)
        m=cfg["model"];count=len(list(layout(m)))
        f=self.root/"checkpoint.bin"
        with f.open("wb") as out:
            out.write(struct.pack("<12IQ",MAGIC,1,1,4,8,2,2,m["vocab_size"],0,0,3,count,42))
            out.write(bytes(parameter_count(m)*12))
        self.assertEqual(inspect_checkpoint(f,m)["step"],3)
        with f.open("ab") as out:out.write(b"bad")
        with self.assertRaisesRegex(ValueError,"oversized"):inspect_checkpoint(f,m)

    def test_report(self):
        f=self.root/"log"
        f.write_text("step=1 loss=8.1 lr=0.001 tokens_per_second=10\nprecision_fallback=fp32 reason=numeric\nvalidation_loss=7.2 validation_batches=4\n")
        report=rdna.parse_metrics(f)
        self.assertEqual(report["metrics"]["validation_loss"],7.2)
        self.assertEqual(len(report["step_records"]),1)
        self.assertEqual(len(report["precision_events"]),1)

    def test_process_resume_contract(self):
        self.prepare()
        fixture=Path(__file__).with_name("rdna_contract_fixture.py")
        class ProcessBackend:
            VERSION="0.9.6"
            @staticmethod
            def Settings(**kw):
                cls=make_dataclass("Settings",[(k,object) for k in kw],
                                   namespace={"validate":lambda s:s})
                return cls(**kw)
            @staticmethod
            def exe(settings,name):return str(fixture)
            @staticmethod
            def train_command(s,train,val,output,options,resume,initial,stop):
                return [sys.executable,str(fixture),"train",str(output),*map(str,
                    (s.steps,s.batch,s.context,s.width,s.heads,s.layers,s.vocab))]
        build=self.root/"build";build.mkdir();(build/"fake.spv").write_bytes(b"FAKE")
        device={"index":0,"name":"TEST FIXTURE"}
        # Reference settings leave the fake dataclass field layout unchanged.
        first=rdna.train(self.run,ProcessBackend,fixture,build,device,"reference",1,256,0,1)
        second=rdna.train(self.run,ProcessBackend,fixture,build,device,"reference",1,256,0,3,resume=first["checkpoint"])
        self.assertEqual(second["step"],3)
        self.assertTrue(Path(first["checkpoint"]).exists())
        _,cfg,_=rdna.load_run(self.run)
        self.assertTrue(rdna.latest_checkpoint(self.run,cfg)[0].samefile(second["checkpoint"]))
        (build/"fake.spv").write_bytes(b"CHANGED")
        with self.assertRaisesRegex(ValueError,"Resume settings"):
            rdna.train(self.run,ProcessBackend,fixture,build,device,"reference",1,256,0,4,resume=second["checkpoint"])

    def test_yamanaka_conservation_and_bridge(self):
        r=simulate(Scenario())
        self.assertTrue(all(r["validation"].values()))
        self.assertAlmostEqual(r["trajectory"][-1]["state_a"],1/3+(.8-1/3)*math.exp(-1.5))
        self.assertAlmostEqual(simulate(Scenario(a_to_b=0,b_to_a=0))["trajectory"][-1]["state_a"],.8)
        with self.assertRaises(ValueError):simulate(Scenario(fraction_a=float("nan")))
        answer=research("What changed?",Scenario(),lambda prompt: "example narrative")
        self.assertEqual(answer["sinclair_narrative"],"example narrative")
        self.assertIn("not biological evidence",answer["evidence_status"])

    def test_short_source_split(self):
        text="x"*9600
        chunks=sample_slices(text,10000)
        self.assertEqual(len(chunks),48)
        self.assertEqual(sum(map(len,chunks)),len(text))
        with self.assertRaises(ValueError):sample_slices("short",10000)

    def test_trinity_fixed_profile(self):
        p=profiles(sys.executable)
        self.assertEqual(p["profiles"]["yamanaka_demo"]["timeout"],60)
        self.assertTrue(Path(p["profiles"]["yamanaka_demo"]["argv"][0]).is_absolute())
        with self.assertRaises(ValueError):profiles(sys.executable,run=self.run)

if __name__=="__main__":unittest.main()
