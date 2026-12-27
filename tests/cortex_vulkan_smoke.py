"""Real numerical regression on software Vulkan, not physical RX 5700 XT evidence."""
import argparse,math,struct,sys,tempfile
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src import train_rdna as rdna
def main():
    p=argparse.ArgumentParser();p.add_argument("--biocompute",required=True);p.add_argument("--build",required=True);a=p.parse_args()
    backend,cli=rdna.load_backend(a.biocompute)
    device=rdna.select_device(rdna.inventory(backend,a.build),"0",True)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);train=root/"train.txt";val=root/"val.txt"
        train.write_text("Leaves absorb sunlight. Roots absorb water. "*40,encoding="utf-8")
        val.write_text("Cells contain inherited information. "*40,encoding="utf-8")
        cfg={"name":"sinclair","native_cortex":True,"version":"smoke","seed":42,
          "model":{"block_size":4,"n_embd":8,"n_head":2,"n_layer":2,"dropout":0.0},
          "tokenizer":{"type":"bpe","vocab_size":200},"data":{"train_corpus":str(train),"val_corpus":str(val)},
          "training":{"steps":3,"batch_size":2,"lr":.001,"min_lr":.0001,"warmup_steps":1}}
        config=root/"config.yaml";config.write_text(yaml.safe_dump(cfg),encoding="utf-8")
        run=root/"run";rdna.prepare(config,run)
        def train_to(profile,steps,resume=None):return rdna.train(run,backend,cli,a.build,device,profile,1,512,0,steps,resume=resume)
        resident=train_to("cortex-fp32",3)
        offload=train_to("cortex-offload",3)
        partial=train_to("cortex-offload",1)
        resumed=train_to("cortex-offload",3,partial["checkpoint"])
        def compare(x,y):
            a=Path(x["checkpoint"]).read_bytes();b=Path(y["checkpoint"]).read_bytes()
            assert len(a)==len(b)
            for (v,),(w,) in zip(struct.iter_unpack("<f",a[56:]),struct.iter_unpack("<f",b[56:])):
                assert math.isfinite(v) and abs(v-w)<=1e-6+abs(v)*1e-5,(v,w)
        compare(resident,offload);compare(offload,resumed)
        mixed=train_to("cortex-mixed-offload",3)
        assert math.isfinite(mixed["metrics"]["validation_loss"])
        assert rdna.generate(run,backend,a.build,device,"Leaves",2)
        from src import sinclair
        sinclair.export(run,root/"portable")
        sinclair.run(root/"portable","continue","Leaves",2,0,42)
        print("CORTEX_PARITY_PASS software Vulkan; resident/offload/resume, mixed finite, inference")
if __name__=="__main__":main()
