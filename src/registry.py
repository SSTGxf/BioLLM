"""Genesis Phase II Div I BioLLM dataset / checkpoint / model registry.

Stdlib only, no torch, no training, no extraction. Wired into src/train.py
(--registry-check offline gate, --registry checkpoint registration) and
data/build_corpus.py (dataset registry entry beside the split manifest).

Gates, fail closed:
- Yamanaka: extraction/training/clinical use is blocked here. v0.2.3 stays
  frozen, extraction unverified. Registering a Yamanaka training run raises.
- Licenses: commercial use must be allowed. CC BY / CC BY-SA / CC0 / MIT /
  Apache / BSD / own-writing pass with their obligations recorded
  (attribution, share-alike). Non-commercial (NC) fails. OpenStax fails
  without an explicit written_permission flag, matching the v0.4 decision
  to exclude it from the commercial corpus.
- Sinclair context is 128 tokens, not 128k; winner needs balanced
  reevaluation of every listed version with a heuristic baseline beside it.
"""
from __future__ import annotations
import hashlib, json, os, re
from dataclasses import dataclass, field

class RegistryGateError(RuntimeError):
    pass

# license -> (commercial_use, obligations)
LICENSES = {
    "cc0": (True, []), "public-domain": (True, []),
    "cc by 4.0": (True, ["attribution"]), "cc-by": (True, ["attribution"]),
    "cc by-sa 4.0": (True, ["attribution", "share-alike"]), "cc-by-sa": (True, ["attribution", "share-alike"]),
    "mit": (True, ["notice"]), "apache-2.0": (True, ["notice"]), "bsd": (True, ["notice"]),
    "own-writing": (True, []), "proprietary-own": (True, []),
}
PERMISSION_REQUIRED = {"openstax", "openstax biology 2e"}

def license_verdict(license_name, written_permission=False):
    lic = str(license_name or "").strip().lower()
    if lic in PERMISSION_REQUIRED or lic.startswith("openstax"):
        if written_permission:
            return {"ok": True, "commercial_use": True, "obligations": ["written-permission-on-file"]}
        return {"ok": False, "commercial_use": False,
                "errors": ["written_permission_required:openstax"]}
    if "nc" in lic.replace("-", " ").split() or "noncommercial" in lic.replace("-", "") or "non-commercial" in lic:
        return {"ok": False, "commercial_use": False, "errors": [f"noncommercial_license:{lic}"]}
    if lic in LICENSES:
        commercial, obligations = LICENSES[lic]
        return {"ok": commercial, "commercial_use": commercial, "obligations": list(obligations)}
    return {"ok": False, "commercial_use": False,
            "errors": [f"license_not_recognised_commercial_safe:{lic or 'missing'}"]}

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

def config_hash(cfg):
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return "cfg1:" + hashlib.sha256(canonical.encode()).hexdigest()

@dataclass
class DatasetEntry:
    name: str; version: str; sources: list = field(default_factory=list)
    train_corpus: str = ""; val_corpus: str = ""
    train_sha256: str = ""; val_sha256: str = ""
    split_manifest: str = ""; contamination_checked: bool = False
    def validate(self, commercial=True):
        errors, obligations = [], []
        if not self.sources:
            errors.append("no_sources_registered")
        for src in self.sources:
            verdict = license_verdict(src.get("license"), src.get("written_permission", False))
            obligations += verdict.get("obligations", [])
            if commercial and not verdict["ok"]:
                errors += [f"{src.get('name','?')}:{e}" for e in verdict.get("errors", ["license_blocked"])]
        if self.train_corpus and self.val_corpus and self.train_corpus == self.val_corpus:
            errors.append("train_val_same_file")
        return {"ok": not errors, "errors": errors, "obligations": sorted(set(obligations))}

@dataclass
class CheckpointEntry:
    model: str; version: str; step: int; path: str
    sha256: str = ""; size_bytes: int = 0; val_loss: float | None = None
    dataset: str = ""; config_hash: str = ""; classification: str = "candidate"
    def validate(self):
        errors = []
        if self.model.lower() == "yamanaka":
            errors.append("yamanaka_gate:no_training_or_extraction_authorized")
        if self.step < 0: errors.append("bad_step")
        if self.sha256 and not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            errors.append("bad_sha256")
        if self.classification not in ("candidate", "evaluated", "winner", "frozen", "blocked"):
            errors.append("bad_classification")
        return {"ok": not errors, "errors": errors}

@dataclass
class ModelEntry:
    name: str; version: str; context_tokens: int; status: str = "candidate"
    balanced_score: float | None = None; heuristic_baseline: float | None = None
    gate_percent: float | None = None; notes: str = ""
    def validate(self):
        if self.name not in ("Sinclair", "Yamanaka"): raise RegistryGateError("unknown model family")
        if self.context_tokens <= 0: raise RegistryGateError("context>0")
        if self.name == "Sinclair" and self.context_tokens > 100000:
            raise RegistryGateError("Sinclair context unit error suspected (128 tokens, not 128k)")
        return self

class BioLLMRegistry:
    """JSON-persisted registry: datasets, checkpoints, models."""
    def __init__(self, path=None):
        self.path = path
        self.datasets, self.checkpoints, self.models = {}, {}, {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.datasets = data.get("datasets", {})
            self.checkpoints = data.get("checkpoints", {})
            self.models = data.get("models", {})
    def save(self):
        if not self.path: return None
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        payload = {"format_version": 1, "datasets": self.datasets,
                   "checkpoints": self.checkpoints, "models": self.models}
        tmp = self.path + ".partial"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)
        return self.path
    def register_dataset(self, entry: DatasetEntry, commercial=True):
        verdict = entry.validate(commercial=commercial)
        if not verdict["ok"]:
            raise RegistryGateError("dataset gate failed: " + "; ".join(verdict["errors"]))
        record = dict(vars(entry), obligations=verdict["obligations"], gate="passed")
        self.datasets[f"{entry.name}@{entry.version}"] = record
        self.save(); return record
    def register_checkpoint(self, entry: CheckpointEntry, hash_file=True):
        verdict = entry.validate()
        if not verdict["ok"]:
            raise RegistryGateError("checkpoint gate failed: " + "; ".join(verdict["errors"]))
        if hash_file and entry.path and os.path.exists(entry.path):
            entry.sha256 = sha256_file(entry.path)
            entry.size_bytes = os.path.getsize(entry.path)
        key = f"{entry.model}@{entry.version}:step{entry.step}:{os.path.basename(entry.path)}"
        self.checkpoints[key] = vars(entry)
        self.save(); return self.checkpoints[key]
    def register_model(self, entry: ModelEntry):
        entry.validate()
        key = f"{entry.name}@{entry.version}"
        if key in self.models: raise RegistryGateError(f"duplicate model {key}")
        self.models[key] = vars(entry); self.save(); return self.models[key]
    def declare_winner(self, name, version, reevaluated_versions):
        missing = [v for v in reevaluated_versions
                   if not (self.models.get(f"{name}@{v}", {}).get("balanced_score") is not None
                           and self.models.get(f"{name}@{v}", {}).get("heuristic_baseline") is not None)]
        if missing:
            raise RegistryGateError(f"balanced reevaluation incomplete: {missing}")
        best = max(reevaluated_versions,
                   key=lambda v: self.models[f"{name}@{v}"]["balanced_score"])
        if best != version:
            raise RegistryGateError(f"not best balanced: {best}")
        self.models[f"{name}@{version}"]["status"] = "winner"; self.save()
        return self.models[f"{name}@{version}"]

def seed_registry(path=None):
    reg = BioLLMRegistry(path)
    for entry in (
        ModelEntry("Sinclair", "v0.3", 128, status="evaluated", gate_percent=45.0,
                   notes="Passed 45% gate (historical); balanced reevaluation v0.1-v0.4 required for winner."),
        ModelEntry("Yamanaka", "v0.2.3", 128, status="frozen",
                   notes="Frozen pre-evaluation; extraction unverified; no extraction/training authorized."),
    ):
        key = f"{entry.name}@{entry.version}"
        if key not in reg.models:
            reg.models[key] = vars(entry.validate())
    reg.save(); return reg

def assert_training_allowed(cfg):
    """Fail closed before any tokenizer/training work in src/train.py."""
    name = str(cfg.get("name", "")).lower()
    if name == "yamanaka":
        raise RegistryGateError(
            "Yamanaka gate: training/extraction not authorized in Genesis Phase II Div I; "
            "v0.2.3 frozen, extraction unverified, no clinical claims")
    block = cfg.get("model", {}).get("block_size")
    if name == "sinclair" and isinstance(block, int) and block > 100000:
        raise RegistryGateError("Sinclair context unit error suspected (128 tokens, not 128k)")
    return True

def dataset_from_config(cfg, root, sources_manifest="data/sources_manifest.json"):
    """Build a DatasetEntry from a train config + sources manifest on disk.
    Missing corpus files are reported, not invented: hashes stay empty and
    the caller decides whether that blocks (registry-check reports them)."""
    data = cfg.get("data", {})
    sources = []
    manifest_path = os.path.join(root, sources_manifest)
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        sources = [{"name": s.get("name"), "license": s.get("license"),
                    "origin": s.get("origin"), "version": s.get("version")}
                   for s in manifest.get("sources", [])]
    # Seth's own notes + QA pairs are part of every Sinclair corpus build.
    sources += [{"name": "longevity-notes", "license": "own-writing"},
                {"name": "qa-pairs", "license": "own-writing"}]
    entry = DatasetEntry(
        name=str(cfg.get("name", "sinclair")), version=str(cfg.get("version", "unknown")),
        sources=sources,
        train_corpus=data.get("train_corpus") or data.get("corpus") or "",
        val_corpus=data.get("val_corpus") or "",
        split_manifest="data/split_manifest.json")
    for attr, rel in (("train_sha256", entry.train_corpus), ("val_sha256", entry.val_corpus)):
        path = os.path.join(root, rel) if rel else ""
        if path and os.path.exists(path):
            setattr(entry, attr, sha256_file(path))
    return entry

def registry_check(cfg, root):
    """Offline gate used by train.py --registry-check. No training."""
    assert_training_allowed(cfg)
    entry = dataset_from_config(cfg, root)
    verdict = entry.validate(commercial=True)
    missing = [rel for rel in (entry.train_corpus, entry.val_corpus)
               if rel and not os.path.exists(os.path.join(root, rel))]
    return {"ok": verdict["ok"] and not missing, "dataset": vars(entry),
            "license_errors": verdict["errors"], "obligations": verdict["obligations"],
            "missing_corpus_files": missing, "config_hash": config_hash(cfg)}
