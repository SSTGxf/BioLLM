"""Generate text with a trained BioLLM checkpoint.

Usage (Sinclair, the learning model):
    python src/generate.py --config configs/sinclair.yaml --qa "What are the Yamanaka factors?"
    python src/generate.py --config configs/sinclair.yaml --prompt "Photosynthesis is" --tokens 200
    python src/generate.py --config configs/sinclair.yaml --interactive

Usage (Yamanaka, the sequence model):
    python src/generate.py --config configs/yamanaka.yaml --sequence MAGHLASDFAFSPPPG --tokens 100

--qa wraps the question in the same "Q: ...\\nA:" format the model
was trained on, which is the format it answers best in.

--prompt defaults to qa mode: a raw question is wrapped as
"Q: <prompt>\\nA:". Pass --mode complete to use the prompt
exactly as written (plain text completion).

UI contract (app.py calls this script as a subprocess):
    python src/generate.py --config configs/sinclair.yaml --prompt "<user question>"
stdout must contain ONLY the generated answer, because the UI
takes stdout as the chat reply. All diagnostics go to stderr.

--log records the prompt and output to logs/inference_log.jsonl.
That is the Phase 2 data flywheel: bad answers found in the log
become corrected Q and A pairs for the next version. See
docs/FLYWHEEL.md.
"""

import argparse
import datetime
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import build_model
from src.tokenizer import load_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(config_path, checkpoint=None):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = os.path.join(ROOT, cfg["output_dir"])
    ckpt_path = checkpoint or os.path.join(out_dir, "checkpoint.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"no checkpoint at {ckpt_path}. Train first: "
            f"python src/train.py --config {config_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = load_tokenizer(os.path.join(out_dir, "tokenizer.json"))
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok, ckpt, cfg


def log_inference(cfg, prompt, output, temperature, source="cli"):
    """Append one inference record to the flywheel log."""
    log_dir = os.path.join(ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    rec = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "model": cfg["name"],
        "source": source,
        "prompt": prompt,
        "output": output,
        "temperature": temperature,
    }
    with open(os.path.join(log_dir, "inference_log.jsonl"), "a",
              encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def generate_text(model, tok, prompt_ids, max_tokens, temperature, top_k):
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    out = model.generate(idx, max_tokens, temperature=temperature, top_k=top_k)
    return out[0].tolist()


def main():
    ap = argparse.ArgumentParser(description="Generate with a BioLLM model")
    ap.add_argument("--config", required=True, help="path to a YAML config")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--mode", choices=["qa", "complete"], default="qa",
                    help="qa wraps --prompt as 'Q: <prompt>\\nA:' (default, "
                    "what the Gradio UI needs); complete uses it as-is.")
    ap.add_argument("--qa", default=None,
                    help="Ask a question; wraps it in Q/A format.")
    ap.add_argument("--sequence", default=None,
                    help="Yamanaka: a partial amino acid sequence to extend.")
    ap.add_argument("--tokens", type=int, default=120,
                    help="Tokens to generate. 120 is the default so the "
                    "Gradio UI answers in reasonable time on a normal PC; "
                    "raise it on the command line for longer answers.")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interactive", action="store_true",
                    help="Ask questions in a loop until you type quit.")
    ap.add_argument("--log", action="store_true",
                    help="Record this inference in logs/inference_log.jsonl.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok, ckpt, cfg = load_model(args.config, args.checkpoint)
    # Diagnostics go to stderr: stdout must hold only the answer,
    # because app.py takes stdout as the chat reply.
    print(f"loaded {cfg['name']} (val loss {ckpt.get('val_loss', '?')}, "
          f"step {ckpt.get('step', '?')})", file=sys.stderr)

    def run_once(prompt, is_sequence=False):
        if is_sequence:
            ids = tok.encode_sequence(prompt)
        else:
            ids = tok.encode(prompt)
        out_ids = generate_text(model, tok, ids, args.tokens,
                                args.temperature, args.top_k)
        text = tok.decode(out_ids)
        if is_sequence:
            # Strip the special tokens from the sequence output so the
            # result reads as a plain amino acid string.
            text = text.replace("<bos>", "").replace("<eos>", "") \
                       .replace("<sep>", "\n").replace("<pad>", "")
        return text

    if args.interactive:
        print("Type a question (or 'quit' to stop).")
        while True:
            try:
                q = input("\nQ: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("quit", "exit", "q"):
                break
            prompt = f"Q: {q}\nA:"
            print(run_once(prompt))
            if args.log:
                log_inference(cfg, prompt, "", args.temperature)
        return

    if args.sequence is not None:
        prompt = args.sequence
        text = run_once(prompt, is_sequence=True)
    elif args.qa is not None:
        prompt = f"Q: {args.qa}\nA:"
        text = run_once(prompt)
    elif args.prompt is not None:
        raw = args.prompt
        if args.mode == "complete" or raw.strip().startswith("Q:"):
            prompt = raw
        else:
            prompt = f"Q: {raw}\nA:"
        text = run_once(prompt)
    else:
        prompt = "Q: What is DNA?\nA:"
        text = run_once(prompt)
    # Strip the prompt echo: generate() returns prompt + completion.
    if text.startswith(prompt):
        text = text[len(prompt):]
    if "\nQ:" in text:
        text = text.split("\nQ:")[0]
    text = text.strip()
    print(text)
    if args.log:
        log_inference(cfg, prompt, text, args.temperature)


if __name__ == "__main__":
    main()
