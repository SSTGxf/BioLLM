import json, tempfile, unittest
from pathlib import Path
from src.memory_plan import plan
from src.train_rdna import resolve_config, ROOT,validate_config
from src.yamanaka_sensitivity import sensitivity
from src.dataset_audit import audit
from src.trinity_jobs import profiles
import sys
class CortexTests(unittest.TestCase):
    def test_memory(self):
        cfg=resolve_config(ROOT/"configs/sinclair-150m-cortex.yaml");validate_config(cfg)
        x=plan(cfg,1,True,False);y=plan(cfg,1,True,True)
        self.assertEqual(x["parameters"],146849792)
        self.assertEqual(y["cpu_moment_bytes"],146849792*8)
        self.assertLess(y["gpu_and_staging_payload_bytes"],x["gpu_and_staging_payload_bytes"])
        self.assertEqual(y["accumulation"],4)
        with self.assertRaises(ValueError):plan(cfg,3)
    def test_sensitivity(self):
        r=sensitivity()
        self.assertEqual(len(r["sensitivity"]),4)
        self.assertTrue(all(r["base"]["validation"].values()))
    def test_dataset_audit(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=p/"a";b=p/"b";c=p/"c"
            a.write_text("What is, a cell?");b.write_text("Other text")
            c.write_text(json.dumps({"questions":[{"question":"What is a cell?","id":7}]}))
            self.assertEqual(audit(a,b,c)["sealed_prompt_ids"],[7])
    def test_packaged_trinity(self):
        p=profiles(sys.executable,studio_exe=sys.executable)
        self.assertEqual(p["profiles"]["yamanaka_demo"]["argv"][1:],["--worker","studio-yamanaka"])
if __name__=="__main__":unittest.main()
