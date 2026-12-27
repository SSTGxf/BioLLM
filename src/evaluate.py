"""Benchmark BioLLM on the curated biology Q and A set.

Usage:
    python src/evaluate.py --config configs/sinclair.yaml
    python src/evaluate.py --config configs/sinclair.yaml --baseline

Method: for each multiple choice question, the model scores each
option as a continuation of the prompt "Q: <question>\\nA: ".
The score is the mean log probability of the option tokens. The
model picks the highest scoring option. This is the standard way
to evaluate a small language model on multiple choice: it does
not depend on the model's free generation, which is noisy at
this size, and it gives a real number instead of vibes.

--baseline also scores a randomly initialised model with the
same architecture and tokenizer. A trained model should beat
25% (chance on 4 options) and should beat the baseline. If it
does not, the README says so. No hiding the number.

Output: results JSON and a markdown table in data/benchmark/,
plus a table printed to stdout for the README.
"""

import argparse
import math
import hashlib
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generate import load_model
from src.model import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def option_logprob(model, tok, prompt, option):
    """Mean log probability of `option` as a continuation of `prompt`."""
    prompt_ids = tok.encode(prompt)
    option_ids = tok.encode(" " + option)
    if not prompt_ids or not option_ids:
        raise ValueError("Empty tokenized benchmark prompt or option")
    # Score every option token even when the full prompt exceeds context.
    if len(prompt_ids)+len(option_ids)>model.block_size:
        history=list(prompt_ids); scores=[]
        for token in option_ids:
            ids=torch.tensor([history[-model.block_size:]],dtype=torch.long)
            logits,_=model(ids)
            scores.append(float(F.log_softmax(logits[0,-1],dim=-1)[token]))
            history.append(token)
        return sum(scores)/len(scores)
    ids = torch.tensor([prompt_ids + option_ids], dtype=torch.long)
    logits, _ = model(ids)
    # Logits at position t predict token t+1, so the option tokens
    # are predicted by the logits at the prompt positions.
    start = len(prompt_ids) - 1
    logp = F.log_softmax(logits[0, start:start + len(option_ids), :], dim=-1)
    target = torch.tensor(option_ids, dtype=torch.long)
    return float(logp.gather(1, target.unsqueeze(1)).mean().item())


def run(model, tok, questions):
    results = []
    for q in questions:
        prompt = f"Q: {q['question']}\nA:"
        scores = [option_logprob(model, tok, prompt, opt)
                  for opt in q["options"]]
        pick = max(range(len(scores)), key=lambda i: scores[i])
        results.append({
            "id": q["id"],
            "topic": q["topic"],
            "question": q["question"],
            "picked": pick,
            "correct": q["answer"],
            "right": pick == q["answer"],
            "scores": [round(s, 3) for s in scores],
        })
    return results


def summarise(results):
    n = len(results)
    acc = sum(r["right"] for r in results) / n
    by_topic = {}
    for r in results:
        by_topic.setdefault(r["topic"], []).append(r["right"])
    topics = {t: round(sum(v) / len(v), 3) for t, v in by_topic.items()}
    z=1.96;den=1+z*z/n;center=(acc+z*z/(2*n))/den
    half=z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/den
    return {"n":n,"correct":sum(r["right"] for r in results),"accuracy":round(acc,3),
            "wilson_95":[round(max(0,center-half),4),round(min(1,center+half),4)],
            "by_topic":topics,"gate_45_percent":acc>=.45}


def main():
    ap = argparse.ArgumentParser(description="Benchmark BioLLM")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--benchmark", default="data/benchmark/biology_qa_benchmark.json")
    ap.add_argument("--baseline", action="store_true",
                    help="Also score a randomly initialised model.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(os.path.join(ROOT, args.benchmark), encoding="utf-8") as f:
        bench = json.load(f)
    questions = bench["questions"]
    print(f"benchmark: {len(questions)} questions")

    model, tok, ckpt, cfg = load_model(args.config, args.checkpoint)
    print(f"model: {cfg['name']} (val loss {ckpt.get('val_loss', '?')}, "
          f"step {ckpt.get('step', '?')})")
    trained = run(model, tok, questions)
    out = {
        "benchmark_sha256":hashlib.sha256(open(os.path.join(ROOT,args.benchmark),"rb").read()).hexdigest(),
        "model": cfg["name"],
        "version": cfg.get("version"),
        "checkpoint": {"step": ckpt.get("step"), "val_loss": ckpt.get("val_loss")},
        "trained": summarise(trained),
        "trained_detail": trained,
    }
    print(f"trained accuracy: {out['trained']['accuracy']:.1%} "
          f"({sum(r['right'] for r in trained)}/{len(trained)})")

    if args.baseline:
        print("scoring untrained baseline (random weights) ...")
        torch.manual_seed(1234)
        base = build_model(ckpt["config"])
        base.eval()
        base_res = run(base, tok, questions)
        out["baseline"] = summarise(base_res)
        print(f"baseline accuracy: {out['baseline']['accuracy']:.1%} "
              f"({sum(r['right'] for r in base_res)}/{len(base_res)})")

    run_summary = {}
    summary_path = os.path.join(ROOT, cfg["output_dir"], "run_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            run_summary = json.load(f)
    out["training"] = {
        "final_train_loss": run_summary.get("final_train_loss"),
        "best_val_loss": ckpt.get("val_loss"),
        "train_tokens": run_summary.get("train_tokens"),
        "val_tokens": run_summary.get("val_tokens"),
        "val_independent": run_summary.get("val_independent", False),
    }

    out_dir = os.path.join(ROOT, "data", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    stem = args.out or f"results_{cfg['name']}_v{cfg.get('version', '0.1')}"
    with open(os.path.join(out_dir, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    lines = [
        f"# Benchmark results: {cfg['name']} v{cfg.get('version', '0.1')}",
        "",
        f"Trained accuracy: **{out['trained']['accuracy']:.1%}** "
        f"({sum(r['right'] for r in trained)}/{len(trained)})",
    ]
    if "baseline" in out:
        lines.append(
            f"Untrained baseline: **{out['baseline']['accuracy']:.1%}** "
            f"({round(out['baseline']['accuracy'] * len(trained))}/{len(trained)}, "
            f"chance is 25%)")
    t = out["training"]
    lines += ["", "## Training", "",
              f"Final train loss: {t['final_train_loss'] if t['final_train_loss'] is not None else 'n/a'}",
              f"Best validation loss: {t['best_val_loss']} "
              f"(independent split: {t['val_independent']})"]
    lines += ["", "## By topic", ""]
    for topic, acc in sorted(out["trained"]["by_topic"].items()):
        lines.append(f"- {topic}: {acc:.1%}")
    lines += ["", "## Per question", ""]
    for r in trained:
        mark = "right" if r["right"] else "WRONG"
        lines.append(f"- Q{r['id']} ({r['topic']}): {mark} "
                     f"(picked {r['picked']}, correct {r['correct']})")
    with open(os.path.join(out_dir, stem + ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote data/benchmark/{stem}.json and .md")


if __name__ == "__main__":
    main()
