import contextlib, io, struct, tempfile, unittest
from pathlib import Path
import numpy as np
import yaml
from src import sinclair as ai, train_rdna as rdna
from src.native_checkpoint import MAGIC, layout


class Models(unittest.TestCase):
    def test_selection(self):
        for name, selected, wrong in [('sinclair-v0.5.yaml','54M','147M'),('sinclair-150m-cortex.yaml','147M','54M')]:
            cfg=rdna.resolve_config(rdna.ROOT/'configs'/name)
            rdna.check_model(cfg,selected)
            with self.assertRaisesRegex(ValueError,'conflicts'):
                rdna.check_model(cfg,wrong)

    def test_inference(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            model=dict(n_embd=4,n_layer=2,n_head=2,vocab_size=6,block_size=8)
            (folder/'config.yaml').write_text(yaml.safe_dump(dict(model=model)))
            ai.BPETokenizer(dict(zip(['<pad>','<bos>','<eos>','<sep>','<unk>','a'],range(6)))).save(folder/'tokenizer.json')
            for name in ['train.u32','val.u32']:
                (folder/name).touch()
            rdna.put_json(folder/'manifest.json',dict(format=1,files={p.name:rdna.sha(p) for p in folder.iterdir()}))
            attempt=folder/'attempt-1'
            attempt.mkdir()
            rdna.put_json(folder/'latest.json',dict(attempt=attempt.name))
            path=attempt/'checkpoint.bin'
            rng=np.random.default_rng(42)
            with path.open('wb') as f:
                f.write(struct.pack('<14I',MAGIC,1,1,8,4,2,2,6,0,0,1,len(list(layout(model))),0,0))
                for key,shape in layout(model):
                    x=rng.normal(size=shape).astype('<f4')
                    x.tofile(f)
                    f.write(bytes(x.nbytes*2))
            rdna.put_json(attempt/'summary.json',dict(step=1,checkpoint_sha256=rdna.sha(path)))
            _,_,w=ai.load(folder)
            y=ai.logits(model,w,[5,5,4])
            np.testing.assert_allclose(y[:2],ai.logits(model,w,[5,5]),atol=1e-5)
            out=folder/'export'
            ai.export(folder,out)
            self.assertEqual(set(p.name for p in out.iterdir()),{'sinclair.json','tokenizer.json','weights.f32'})
            path.unlink()
            _,_,w2=ai.load(out)
            np.testing.assert_array_equal(y,ai.logits(model,w2,[5,5,4]))
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                ai.run(out,'score','aaa',3,0,42)
                ai.run(out,'continue','aa',3,.7,42)
            self.assertIn('Perplexity',buf.getvalue())
            (out/'weights.f32').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'Damaged'):
                ai.load(out)
