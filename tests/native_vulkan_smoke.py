"""Real Vulkan integration smoke runner (requires a built BioCompute checkout).

CI uses software Vulkan explicitly; never reports that as physical GPU testing.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import train_rdna as rdna

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--biocompute",required=True);p.add_argument("--build",required=True)
    p.add_argument("--device",default="0")
    p.add_argument("--allow-other-device",action="store_true")
    a=p.parse_args()
    backend,cli=rdna.load_backend(a.biocompute)
    chosen=rdna.select_device(rdna.inventory(backend,a.build),a.device,a.allow_other_device)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        train=root/"train.txt";val=root/"val.txt"
        train.write_text("Leaves use light. Roots take up water. "*40,encoding="utf-8")
        val.write_text("Cells contain genetic information. "*30,encoding="utf-8")
        cfg={"name":"sinclair","version":"native-smoke","seed":42,
             "model":{"block_size":4,"n_embd":8,"n_head":2,"n_layer":1,"dropout":0.0},
             "tokenizer":{"type":"bpe","vocab_size":200},
             "data":{"train_corpus":str(train),"val_corpus":str(val)},
             "training":{"steps":3,"batch_size":2,"lr":.001,"min_lr":.0001,"warmup_steps":1}}
        config=root/"config.yaml";config.write_text(yaml.safe_dump(cfg),encoding="utf-8")
        run=root/"run";rdna.prepare(config,run)
        first=rdna.train(run,backend,cli,a.build,chosen,"reference",1,256,0,1)
        second=rdna.train(run,backend,cli,a.build,chosen,"reference",1,256,0,3,resume=first["checkpoint"])
        assert first["step"]==1 and second["step"]==3
        answer=rdna.generate(run,backend,a.build,chosen,"Leaves",2)
        assert isinstance(answer,str) and answer
        print(json.dumps({"status":"PASS","device":chosen,"training_steps":second["step"],
                          "validation_loss":second["metrics"]["validation_loss"],"generation":answer}))
if __name__=="__main__":main()
