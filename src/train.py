"""Train BioLLM from a YAML config.

Usage:
    python src/train.py --config configs/sinclair.yaml
    python src/train.py --config configs/yamanaka.yaml

The config picks the model (Sinclair or Yamanaka), the tokenizer
(BPE text or amino acid FASTA), the data files, and every training
hyperparameter. One codebase, two models.

What it saves, in the config's output_dir:
    checkpoint.pt      best-validation checkpoint (full training state)
    final.pt           checkpoint at the end of training
    tokenizer.json     the exact tokenizer used (BPE merges or the
                       fixed amino acid vocab marker)
    config.yaml        a copy of the config this run used
    train_log.jsonl    one JSON object per logged step
    train.log          human-readable log

If the checkpoint is too large for GitHub, it is not pushed: see
README.md. The Hugging Face package is written by
src/package_hf.py after training.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import build_model, count_parameters
from src.registry import (BioLLMRegistry, CheckpointEntry, RegistryGateError,
                          assert_training_allowed, config_hash,
                          dataset_from_config, registry_check)
from src.tokenizer import (
    AminoAcidTokenizer,
    BPETokenizer,
    parse_fasta,
)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_tokenizer(cfg, root):
    """Build or load the tokenizer for this config."""
    tok_cfg = cfg["tokenizer"]
    out_dir = os.path.join(root, cfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    tok_path = os.path.join(out_dir, "tokenizer.json")

    if tok_cfg["type"] == "bpe":
        if os.path.exists(tok_path):
            print(f"loading existing BPE tokenizer from {tok_path}")
            return BPETokenizer.load(tok_path)
        # Train the BPE tokenizer on the TRAIN corpus only, so no
        # validation text leaks into the vocabulary. Old configs
        # (v0.1/v0.2) used a single data.corpus key; those still work.
        corpus_rel = cfg["data"].get("train_corpus") or cfg["data"].get("corpus")
        if not corpus_rel:
            raise SystemExit("config needs data.train_corpus (v0.3+) or data.corpus (legacy) to train the BPE tokenizer")
        corpus_path = os.path.join(root, corpus_rel)
        print(f"training BPE tokenizer on {corpus_path} ...")
        with open(corpus_path, encoding="utf-8") as f:
            text = f.read()
        tok = BPETokenizer.train(text, vocab_size=tok_cfg["vocab_size"])
        tok.save(tok_path)
        print(f"BPE vocab size: {tok.vocab_size}")
        return tok

    if tok_cfg["type"] == "amino_acid":
        tok = AminoAcidTokenizer()
        tok.save(tok_path)
        print(f"amino acid vocab size: {tok.vocab_size}")
        return tok

    raise ValueError(f"unknown tokenizer type: {tok_cfg['type']}")


def encode_data(cfg, tok, root):
    """Encode the training data into one long token array."""
    if cfg["tokenizer"]["type"] == "bpe":
        corpus_rel = cfg["data"].get("corpus") or cfg["data"].get("train_corpus")
        if not corpus_rel:
            raise SystemExit("config needs data.corpus (legacy) or data.train_corpus to encode")
        corpus_path = os.path.join(root, corpus_rel)
        with open(corpus_path, encoding="utf-8") as f:
            text = f.read()
        print(f"encoding {len(text):,} chars of text ...")
        ids = np.array(tok.encode(text), dtype=np.int32)
    else:
        ids_list = []
        for rel in cfg["data"]["fasta_files"]:
            path = os.path.join(root, rel)
            n = 0
            for header, seq in parse_fasta(path):
                ids_list.extend(tok.encode_sequence(seq))
                ids_list.append(tok.eos_id)
                n += 1
            print(f"  {rel}: {n} sequences")
        ids = np.array(ids_list, dtype=np.int32)
    print(f"encoded {len(ids):,} tokens")
    return ids


def load_split_data(cfg, tok, root):
    """Load train and validation token arrays from separate files.

    The split is made at the source level (see data/build_corpus.py),
    before repetition and tokenization, so validation text never
    appears in training. The old tail split (last 5% of the token
    stream) is removed: it leaked repeated Q and A pairs into
    validation and made the v0.2 validation loss meaningless.
    """
    d = cfg.get("data", {})
    if cfg["tokenizer"]["type"] == "bpe":
        train_rel = d.get("train_corpus")
        val_rel = d.get("val_corpus")
        if not train_rel or not val_rel:
            raise SystemExit(
                "config needs data.train_corpus and data.val_corpus "
                "(the tail split was removed in v0.3, see docs/TRAINING.md). "
                f"Old data.corpus key is not supported: {d.get('corpus')!r}")
        train_path = os.path.join(root, train_rel)
        val_path = os.path.join(root, val_rel)
        for p in (train_path, val_path):
            if not os.path.exists(p):
                raise SystemExit(
                    f"missing required data file: {p} "
                    "(run python data/build_corpus.py first)")
        with open(train_path, encoding="utf-8") as f:
            train_ids = np.array(tok.encode(f.read()), dtype=np.int32)
        with open(val_path, encoding="utf-8") as f:
            val_ids = np.array(tok.encode(f.read()), dtype=np.int32)
        print(f"encoded {len(train_ids):,} train tokens, "
              f"{len(val_ids):,} val tokens (independent split)")
        return train_ids, val_ids
    # Amino acid (Yamanaka): no source-level split exists yet.
    # Keep the old tail split for now, flagged loudly.
    print("WARNING: Yamanaka has no source-level validation split yet, "
          "validation is the tail of the token stream, not independent.")
    ids = encode_data(cfg, tok, root)
    n_val = int(len(ids) * cfg["training"].get("val_frac", 0.05))
    return ids[:-n_val], ids[-n_val:]


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64))
                     for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64))
                     for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, block_size, batch_size, device, n_batches=20):
    model.eval()
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser(description="Train BioLLM from a config")
    ap.add_argument("--config", required=True, help="path to a YAML config")
    ap.add_argument("--steps", type=int, default=None,
                    help="override training steps from the config")
    ap.add_argument("--registry", action="store_true",
                    help="Genesis registry gate before training + checkpoint registration")
    ap.add_argument("--registry-check", action="store_true",
                    help="offline dataset/license/Yamanaka gate only, no training")
    ap.add_argument("--resume", action="store_true",
                    help="resume from checkpoint.pt in the output dir if it exists")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(args.config)
    if args.registry_check:
        try:
            report = registry_check(cfg, root)
        except RegistryGateError as exc:
            print(json.dumps({"ok": False, "gate_error": str(exc)}, indent=2))
            sys.exit(1)
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["ok"] else 1)
    registry_enabled = args.registry or bool(cfg.get("registry", {}).get("enabled"))
    registry = None
    if registry_enabled:
        # Fail closed before tokenizer/training: Yamanaka gate + licenses.
        assert_training_allowed(cfg)
        out_dir_pre = os.path.join(root, cfg["output_dir"])
        os.makedirs(out_dir_pre, exist_ok=True)
        registry = BioLLMRegistry(os.path.join(out_dir_pre, "registry.json"))
        entry = dataset_from_config(cfg, root)
        record = registry.register_dataset(entry, commercial=True)
        print(f"registry: dataset {entry.name}@{entry.version} gate passed, "
              f"obligations={record['obligations']}")
    name = cfg["name"]
    t = cfg["training"]
    steps = args.steps if args.steps is not None else t["steps"]

    torch.manual_seed(cfg.get("seed", 42))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== training {name} ({cfg['description']}) ===")
    print(f"device: {device}, steps: {steps}")

    tok = build_tokenizer(cfg, root)
    cfg["model"]["vocab_size"] = tok.vocab_size
    out_dir = os.path.join(root, cfg["output_dir"])
    shutil.copy(args.config, os.path.join(out_dir, "config.yaml"))

    train_data, val_data = load_split_data(cfg, tok, root)

    model = build_model(cfg)
    print(f"parameters: {count_parameters(model):,}")
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=t["lr"],
        weight_decay=t.get("weight_decay", 0.01),
        betas=(0.9, 0.95),
    )

    # Resume: load the best-validation checkpoint if asked and present.
    # The checkpoint holds model weights, step, and val loss. The
    # optimizer starts fresh, which is fine, it re-warms in a few steps.
    # The LR schedule keys off the step number, so it continues correctly.
    start_step = 1
    best_val = float("inf")
    if args.resume:
        ckpt_path = os.path.join(out_dir, "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device,
                              weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            start_step = ckpt["step"] + 1
            best_val = ckpt.get("val_loss", float("inf"))
            print(f"resumed from {ckpt_path}: "
                  f"step {ckpt['step']}, val {best_val:.4f}")
        else:
            print("no checkpoint found, starting fresh")

    def lr_at(step):
        warmup = t.get("warmup_steps", 50)
        if step < warmup:
            return t["lr"] * step / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return t["min_lr"] + (t["lr"] - t["min_lr"]) * cosine

    def register_checkpoint(path, step, val):
        if registry is None:
            return
        registry.register_checkpoint(CheckpointEntry(
            model=name, version=str(cfg.get("version", "unknown")), step=step,
            path=path, val_loss=val,
            dataset=f"{name}@{cfg.get('version', 'unknown')}",
            config_hash=config_hash(cfg)))
        print(f"registry: checkpoint step {step} registered")

    log_path = os.path.join(out_dir, "train_log.jsonl")
    jsonl = open(log_path, "a" if start_step > 1 else "w", encoding="utf-8")
    t0 = time.time()
    block = cfg["model"]["block_size"]
    batch = t["batch_size"]
    last_loss = None

    for step in range(start_step, steps + 1):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data, block, batch, device)
        _, loss = model(x, y)
        last_loss = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
        opt.step()

        if step % t.get("log_every", 25) == 0 or step == 1:
            elapsed = time.time() - t0
            rec = {"step": step, "loss": round(loss.item(), 4),
                   "lr": round(lr, 6), "elapsed_s": round(elapsed, 1),
                   "s_per_step": round(elapsed / step, 3)}
            print(f"step {step}/{steps} loss {rec['loss']} "
                  f"lr {rec['lr']} ({rec['s_per_step']} s/step)", flush=True)
            jsonl.write(json.dumps(rec) + "\n")
            jsonl.flush()

        if step % t.get("eval_every", 100) == 0 or step == steps:
            val = evaluate(model, val_data, block, batch, device)
            rec = {"step": step, "val_loss": round(val, 4)}
            print(f"  eval step {step}: val_loss {val:.4f}", flush=True)
            jsonl.write(json.dumps(rec) + "\n")
            jsonl.flush()
            if val < best_val:
                best_val = val
                torch.save({
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "step": step,
                    "val_loss": val,
                }, os.path.join(out_dir, "checkpoint.pt"))
                print(f"  saved best checkpoint (val {val:.4f})")
                register_checkpoint(os.path.join(out_dir, "checkpoint.pt"), step, val)

    torch.save({
        "model_state": model.state_dict(),
        "config": cfg,
        "step": steps,
        "val_loss": best_val,
    }, os.path.join(out_dir, "final.pt"))
    register_checkpoint(os.path.join(out_dir, "final.pt"), steps, best_val)
    summary = {
        "model": name,
        "version": cfg.get("version"),
        "steps": steps,
        "final_train_loss": round(last_loss, 4) if last_loss is not None else None,
        "best_val_loss": round(best_val, 4),
        "train_tokens": len(train_data),
        "val_tokens": len(val_data),
        "train_corpus": cfg["data"].get("train_corpus"),
        "val_corpus": cfg["data"].get("val_corpus"),
        "val_independent": bool(cfg["data"].get("train_corpus")),
        "split_manifest": "data/split_manifest.json",
        "seed": cfg.get("seed"),
    }
    with open(os.path.join(out_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    jsonl.close()
    with open(os.path.join(out_dir, "train.log"), "w", encoding="utf-8") as f:
        f.write(f"{name}: {steps} steps, best val loss {best_val:.4f}\n")
    print(f"=== done: best val loss {best_val:.4f} ===")
    print(f"checkpoint: {os.path.join(out_dir, 'checkpoint.pt')}")


if __name__ == "__main__":
    main()
