import hashlib
import io
import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import yamanaka_state_v22 as v
import yamanaka_state_v2 as base


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.payload=b"synthetic download fixture"
        self.entry={"key":"fixture.rds","size":len(self.payload),
                    "checksum":"md5:"+hashlib.md5(self.payload).hexdigest()}
        self.record={"id":v.RECORD,"files":[self.entry]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_inventory(self):
        r=v.parse_record(self.record)
        self.assertEqual(r["record"],v.RECORD)
        self.assertEqual(r["files"][0]["bytes"],len(self.payload))
        for name in ("../bad.rds","a/b.rds","CON.rds","file."):
            with self.assertRaises(ValueError):
                v.parse_record({"id":v.RECORD,"files":[{**self.entry,"key":name}]})
        with self.assertRaises(ValueError):
            v.parse_record({"id":123,"files":[self.entry]})
        with self.assertRaises(ValueError):
            v.parse_record({"id":v.RECORD,"files":[self.entry,self.entry]})

    def test_verified_download(self):
        entry=v.parse_record(self.record)["files"][0]
        result=v.download_verified(entry,self.root,lambda url:io.BytesIO(self.payload))
        self.assertEqual(result["sha256"],hashlib.sha256(self.payload).hexdigest())
        self.assertEqual((self.root/"fixture.rds").read_bytes(),self.payload)
        self.assertTrue((self.root/"fixture.rds.manifest.json").exists())
        with self.assertRaises(FileExistsError):
            v.download_verified(entry,self.root,lambda url:io.BytesIO(self.payload))

    def test_download_rejects_mismatch(self):
        entry=v.parse_record(self.record)["files"][0]
        for payload in (b"short",b"x"*len(self.payload),self.payload+b"extra"):
            with self.assertRaises(ValueError):
                v.download_verified(entry,self.root,lambda url:io.BytesIO(payload))
            self.assertFalse((self.root/"fixture.rds").exists())
            self.assertFalse((self.root/"fixture.rds.manifest.json").exists())

    def test_inspection_readiness(self):
        p=self.root/"toy.csv"
        base.fixture(p)
        summary=v.inspect_csv(p)
        self.assertEqual(summary["donors"],90)
        self.assertEqual(summary["rows"],270)
        self.assertNotIn("donor_id",summary)
        r=v.readiness(p,None,synthetic=True)
        self.assertEqual(r["status"],"ready_for_exploratory_training")
        self.assertFalse(r["cell_types"]["neuron"]["mlp_eligible"])
        self.assertTrue(r["cautions"])
        with self.assertRaises(ValueError):
            v.readiness(p,None)
        external=v.readiness(p,None,holdout="toy_b",synthetic=True)
        self.assertEqual(external["holdout_study"],"toy_b")
        self.assertEqual(external["split_counts"]["test"],30)

    def test_no_eligible_cohort(self):
        p=self.root/"tiny.csv"
        base.fixture(p,n=10)
        with self.assertRaises(ValueError):
            v.readiness(p,None,synthetic=True)


if __name__=="__main__":
    unittest.main()
