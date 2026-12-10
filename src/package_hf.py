"""Build the Hugging Face package for Sinclair v0.1.

Usage:
    python src/package_hf.py --config configs/sinclair.yaml

Reads the trained checkpoint and writes a Hugging Face model
folder next to it:
    model/sinclair-v0.1/hf/
        pytorch_model.bin   the trained weights (state dict)
        config.json         architecture, tokenizer type, training info
        tokenizer.json      the BPE tokenizer (copied)
        README.md           model card: what it is, honest limits,
                            benchmark results, license (GPL-3.0)

Uploading to Hugging Face needs an account and a token, which
this script does not create. If `huggingface_hub` is installed
and logged in, it can upload with --upload:
    python src/package_hf.py --config configs/sinclair.yaml --upload

Otherwise, upload the hf/ folder by hand on the Hugging Face
website, or with `huggingface-cli upload`.
"""

import argparse
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="Build the Hugging Face package")
    ap.add_argument("--config", required=True)
    ap.add_argument("--upload", action="store_true",
                    help="Upload to Hugging Face if logged in.")
    ap.add_argument("--repo", default="SSTGxf/BioLLM-Sinclair-v0.1",
                    help="Hugging Face repo id for --upload.")
    args = ap.parse_args()

    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = os.path.join(ROOT, cfg["output_dir"])
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    if not os.path.exists(ckpt_path):
        print(f"no checkpoint at {ckpt_path}. Train first.")
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt["config"]["model"]

    hf_dir = os.path.join(out_dir, "hf")
    os.makedirs(hf_dir, exist_ok=True)
    torch.save(ckpt["model_state"],
               os.path.join(hf_dir, "pytorch_model.bin"))
    config_json = {
        "architectures": ["BioGPT"],
        "model_type": "biogpt",
        "vocab_size": model_cfg["vocab_size"],
        "block_size": model_cfg["block_size"],
        "n_layer": model_cfg["n_layer"],
        "n_head": model_cfg["n_head"],
        "n_embd": model_cfg["n_embd"],
        "dropout": model_cfg.get("dropout", 0.0),
        "tokenizer": cfg["tokenizer"]["type"],
        "trained_steps": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "torch_dtype": "float32",
    }
    with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_json, f, indent=2)
    shutil.copy(os.path.join(out_dir, "tokenizer.json"),
                os.path.join(hf_dir, "tokenizer.json"))
    shutil.copy(os.path.join(out_dir, "config.yaml"),
                os.path.join(hf_dir, "training_config.yaml"))

    # Model card, with the benchmark numbers if they exist.
    bench_path = os.path.join(ROOT, "data", "benchmark",
                              f"results_{cfg['name']}_v{cfg.get('version', '0.1')}.md")
    bench = ""
    if os.path.exists(bench_path):
        with open(bench_path, encoding="utf-8") as f:
            bench = f.read()
    card = f"""---
license: gpl-3.0
language:
- en
tags:
- biology
- education
- pytorch
---

# BioLLM Sinclair v0.1

Sinclair is a small transformer language model trained from
scratch on biology text, for learning. It answers introductory
biology and longevity concepts. It is not GPT-level, and this
card says exactly what it can and cannot do.

## What it is

- Decoder-only transformer, {sum(p.numel() for p in torch.load(os.path.join(hf_dir, 'pytorch_model.bin'), map_location='cpu', weights_only=True).values()):,} parameters
- BPE tokenizer (8,000 tokens), trained on the same corpus
- Trained for {ckpt.get('step')} steps on CPU, validation loss {ckpt.get('val_loss')}
- Training data: OpenStax Biology 2e (CC BY 4.0), the author's longevity notes, 161 curated Q and A pairs

## What it is NOT

- Not a medical tool. Not a substitute for professional scientific advice.
- Not reliable for anything beyond introductory concepts. It will make mistakes, including mixing up similar drugs and factors (UBX0101 vs UBX1325, OSK vs OSKM).
- Not a simulator. It cannot predict experimental outcomes.

## Use

```bash
pip install torch numpy pyyaml
git clone https://github.com/SSTGxf/BioLLM
cd BioLLM
python src/generate.py --config configs/sinclair.yaml --qa "What is a senescent cell?"
```

Or run the Gradio UI: `python app.py`, then open http://127.0.0.1:7860

## Benchmark

{bench if bench else "Benchmark results were not available when this card was written. See the GitHub README for the latest numbers."}

## License

GPL-3.0. If you share a modified version, you share your changes too.
"""
    with open(os.path.join(hf_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    size = os.path.getsize(os.path.join(hf_dir, "pytorch_model.bin"))
    print(f"HF package ready: {hf_dir}")
    print(f"  pytorch_model.bin: {size / 1e6:.1f} MB")
    print(f"  config.json, tokenizer.json, training_config.yaml, README.md")

    if args.upload:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.upload_folder(folder_path=hf_dir, repo_id=args.repo,
                              repo_type="model")
            print(f"uploaded to https://huggingface.co/{args.repo}")
        except Exception as exc:
            print(f"upload failed: {exc}")
            print("Upload the hf/ folder by hand, or run "
                  "`huggingface-cli login` first.")
            sys.exit(1)


if __name__ == "__main__":
    main()
