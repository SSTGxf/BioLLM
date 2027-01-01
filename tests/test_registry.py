#!/usr/bin/env python3
"""Offline synthetic tests for src/registry.py. No torch, no training,
no extraction. Run: python tests/test_registry.py"""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.registry import (BioLLMRegistry, CheckpointEntry, DatasetEntry,
    ModelEntry, RegistryGateError, assert_training_allowed, license_verdict,
    registry_check, seed_registry)

class RegistryTest(unittest.TestCase):
    def test_license_verdicts(self):
        self.assertTrue(license_verdict("CC BY-SA 4.0")["ok"])
        self.assertIn("share-alike", license_verdict("CC BY-SA 4.0")["obligations"])
        self.assertFalse(license_verdict("openstax")["ok"])
        self.assertTrue(license_verdict("openstax", written_permission=True)["ok"])
        self.assertFalse(license_verdict("CC BY-NC-SA 4.0")["ok"])
        self.assertFalse(license_verdict("")["ok"])
        self.assertFalse(license_verdict("some-unknown-license")["ok"])
    def test_yamanaka_gate(self):
        with self.assertRaises(RegistryGateError):
            assert_training_allowed({"name": "yamanaka", "model": {"block_size": 128}})
        self.assertTrue(assert_training_allowed(
            {"name": "sinclair", "model": {"block_size": 128}}))
        with self.assertRaises(RegistryGateError):
            assert_training_allowed({"name": "sinclair", "model": {"block_size": 128000}})
    def test_dataset_and_checkpoint_registration(self):
        with tempfile.TemporaryDirectory() as td:
            reg = BioLLMRegistry(os.path.join(td, "registry.json"))
            entry = DatasetEntry(name="sinclair", version="0.4", sources=[
                {"name": "wikipedia", "license": "CC BY-SA 4.0"},
                {"name": "notes", "license": "own-writing"}],
                train_corpus="data/corpus_train_v04.txt",
                val_corpus="data/corpus_val_v04.txt")
            record = reg.register_dataset(entry)
            self.assertEqual(record["gate"], "passed")
            blocked = DatasetEntry(name="sinclair", version="0.3", sources=[
                {"name": "openstax", "license": "openstax"}])
            with self.assertRaises(RegistryGateError):
                reg.register_dataset(blocked)
            ckpt = os.path.join(td, "checkpoint.pt")
            with open(ckpt, "wb") as f: f.write(b"synthetic-checkpoint")
            rec = reg.register_checkpoint(CheckpointEntry(
                model="sinclair", version="0.4", step=10, path=ckpt, val_loss=1.5))
            self.assertEqual(len(rec["sha256"]), 64)
            self.assertEqual(rec["size_bytes"], len(b"synthetic-checkpoint"))
            with self.assertRaises(RegistryGateError):
                reg.register_checkpoint(CheckpointEntry(
                    model="yamanaka", version="0.2.3", step=1, path=ckpt))
            with open(os.path.join(td, "registry.json")) as f:
                saved = json.load(f)
            self.assertIn("sinclair@0.4", saved["datasets"])
    def test_seed_and_winner_gate(self):
        reg = seed_registry()
        self.assertEqual(reg.models["Yamanaka@v0.2.3"]["status"], "frozen")
        self.assertEqual(reg.models["Sinclair@v0.3"]["context_tokens"], 128)
        with self.assertRaises(RegistryGateError):
            reg.declare_winner("Sinclair", "v0.3", ["v0.1", "v0.2", "v0.3", "v0.4"])
        for v, score in (("v0.1", .30), ("v0.2", .35), ("v0.4", .40)):
            reg.register_model(ModelEntry("Sinclair", v, 128, balanced_score=score,
                                          heuristic_baseline=.25))
        reg.models["Sinclair@v0.3"]["balanced_score"] = .45
        reg.models["Sinclair@v0.3"]["heuristic_baseline"] = .25
        winner = reg.declare_winner("Sinclair", "v0.3", ["v0.1", "v0.2", "v0.3", "v0.4"])
        self.assertEqual(winner["status"], "winner")
    def test_registry_check_synthetic_config(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "data"))
            with open(os.path.join(td, "data", "sources_manifest.json"), "w") as f:
                json.dump({"sources": [{"name": "wikipedia", "license": "CC BY-SA 4.0"}]}, f)
            for name in ("train.txt", "val.txt"):
                with open(os.path.join(td, "data", name), "w") as f: f.write("synthetic")
            cfg = {"name": "sinclair", "version": "0.4",
                   "model": {"block_size": 128},
                   "data": {"train_corpus": "data/train.txt", "val_corpus": "data/val.txt"}}
            report = registry_check(cfg, td)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["missing_corpus_files"], [])
            self.assertTrue(report["dataset"]["train_sha256"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
