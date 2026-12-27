import tempfile,unittest
from pathlib import Path
from src.portable import prepare_starter
from src.train_rdna import load_run
class PortableTests(unittest.TestCase):
    def test_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            for large,n in [(False,54419200),(True,146849792)]:
                run=Path(tmp)/("starter "+str(n))
                prepare_starter(run,large)
                _,cfg,m=load_run(run)
                self.assertEqual(m["parameters"],n)
                self.assertGreater(m["sources"]["val"]["tokens"],128)
                self.assertNotEqual(m["sources"]["val"]["sha256"],m["sources"]["train"]["sha256"])
                with self.assertRaises(FileExistsError):prepare_starter(run,large)
