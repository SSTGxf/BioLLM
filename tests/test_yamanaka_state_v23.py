import csv
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import yamanaka_state_v23 as v
import yamanaka_state_v2 as base


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.expr=self.root/"expression.csv"
        self.meta=self.root/"metadata.csv"
        rng=np.random.default_rng(19)
        with self.expr.open("w",newline="") as ef,self.meta.open("w",newline="") as mf:
            e,m=csv.writer(ef),csv.writer(mf)
            e.writerow([*base.META,"gene:a","gene:b","gene:c"])
            m.writerow(v.FIELDS)
            for i in range(90):
                age=20.+(i*17%71)
                m.writerow([str(i),"b"+str(i%6),"region_a" if i%3 else "region_b",
                            "F" if i%2 else "M","positive" if i%13==0 else "negative"])
                for cell in ("neuron","astrocyte"):
                    e.writerow([str(i),"development",age,cell,age/10+rng.normal(0,.1),
                                -age/20+rng.normal(0,.1),rng.normal()])

    def tearDown(self):
        self.tmp.cleanup()

    def test_join_and_audit(self):
        a=v.audit_template(self.expr,self.meta,"region_a")
        with self.assertRaises(ValueError):
            v.run(self.expr,self.meta,"region_a",a)
        a.update({k:True for k in base.AUDIT_FIELDS})
        a.update(development_only=True,metadata_mapping_verified=True)
        a.update({k:"synthetic fixture" for k in ("source_reference","qc_notes",
                                                "confounder_notes","evaluation_plan")})
        hashes=(base.digest(self.expr),base.digest(self.meta))
        v.validate_audit(a,hashes,"region_a",42)
        with self.assertRaises(ValueError):
            v.validate_audit(a,hashes,"region_b",42)
        with self.meta.open("a",newline="") as f:
            csv.writer(f).writerow(["extra","b1","region_a","M","negative"])
        with self.assertRaises(ValueError):
            v.load(self.expr,self.meta)

    def test_diagnostics(self):
        r=v.run(self.expr,self.meta,"region_a",synthetic=True)
        self.assertEqual(r["development_donors"],90)
        self.assertEqual(r["confounding"]["batch"]["levels"],6)
        self.assertEqual(r["status"],"development_diagnostics_only")
        for c,subsets in r["cell_types"].items():
            for name,metrics in subsets.items():
                for mode,result in metrics.items():
                    self.assertEqual(result["status"],"exploratory")
                    self.assertEqual(result["scored_donors"],result["donors"])
                    self.assertEqual(set(result["metrics"]),set(v.MODELS))
            b=subsets["all_development"]["leave_batch_out"]
            self.assertGreater(b["expression_gain_over_metadata_years"],5)
            self.assertEqual(b["batch_resampling"]["status"],"descriptive_only")
            self.assertTrue(all(f["unseen_category_donors"]==f["test"] for f in b["folds"]))
        self.assertEqual(r["cell_types"]["neuron"]["locked_region"]["donor_random"]["donors"],60)

    def test_batch_confounding_trap(self):
        rng=np.random.default_rng(4)
        batches=np.repeat(np.arange(6),10)
        age=25+12*batches+rng.normal(0,1,len(batches))
        X=np.column_stack([np.eye(6)[batches],rng.normal(0,.02,(len(batches),2))])
        M=np.array([["b"+str(b),"r","M","negative"] for b in batches])
        with threadpool_limits(limits=1):
            random=v.evaluate(X,age,M,42,"donor_random")
            blocked=v.evaluate(X,age,M,42,"leave_batch_out")
        self.assertGreater(blocked["metrics"]["expression_only"]["mae_years"],
                           random["metrics"]["expression_only"]["mae_years"]+5)
        self.assertGreater(v.factor_summary(age,M)["batch"]["eta_squared_age"],.95)

    def test_insufficient_groups_and_partial_coverage(self):
        age=np.arange(30.)+20
        X=np.column_stack([age,age**2])
        M=np.array([["one","r","M","negative"]]*30)
        self.assertEqual(v.evaluate(X,age,M,42,"leave_batch_out")["status"],"insufficient_batches")
        M[:20,0]="big"
        with threadpool_limits(limits=1):
            r=v.evaluate(X,age,M,42,"leave_batch_out")
        self.assertEqual(r["scored_donors"],10)
        self.assertTrue(any("Partial" in s for s in r["warnings"]))


if __name__=="__main__":
    unittest.main()
