"""Bias-controlled evaluation for Sinclair.

The standard evaluate.py scores each option independently as a
continuation of the prompt, by mean log probability. The model never
sees the options together or their positions. Two consequences:

1. Answer position bias in a benchmark cannot inflate Sinclair's
   score, because position never enters the score. Shuffling option
   order cannot change the pick. This script verifies that
   prediction consistency under shuffling is 100 percent, which
   confirms there is no hidden position dependence or scoring bug.

2. Answer length and style bias CAN inflate the score. If correct
   options are systematically longer and more detailed than
   distractors, a model trained on detailed Q and A answers may
   prefer the detailed option regardless of correctness. The control
   for this is a benchmark with length and style matched options
   (biology_qa_benchmark_balanced.json) plus free form questions
   that have no options at all.

This script reports, for a given benchmark and checkpoint:
- heuristic baselines (longest, shortest, position only), no model
- model accuracy in original option order
- model accuracy and prediction consistency across shuffled orders
- optionally, generated free form answers for manual scoring

Usage:
    python src/evaluate_bias.py --config configs/sinclair-v0.4.yaml \
        --benchmark data/benchmark/biology_qa_benchmark_balanced.json
    python src/evaluate_bias.py --config configs/sinclair-v0.4.yaml \
        --benchmark data/benchmark/biology_qa_benchmark_balanced.json \
        --freeform data/benchmark/biology_freeform_questions.json
"""

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import option_logprob
from src.generate import load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def heuristic_baselines(questions):
    n = len(questions)
    longest = sum(
        1 for q in questions
        if max(range(len(q["options"])),
               key=lambda i: len(q["options"][i])) == q["answer"])
    shortest = sum(
        1 for q in questions
        if min(range(len(q["options"])),
               key=lambda i: len(q["options"][i])) == q["answer"])
    positions = {}
    for p in range(4):
        positions[p] = sum(1 for q in questions if q["answer"] == p)
    return {
        "longest_answer": longest / n,
        "shortest_answer": shortest / n,
        "position_only": {p: c / n for p, c in positions.items()},
        "chance": 0.25,
    }


@torch.no_grad()
def pick_option(model, tok, question, options):
    """Return the index of the highest scoring option."""
    prompt = f"Q: {question}\nA:"
    scores = [option_logprob(model, tok, prompt, opt) for opt in options]
    return max(range(len(scores)), key=lambda i: scores[i])


def evaluate(model, tok, questions, shuffle_seeds):
    """Accuracy in original order, plus consistency across shuffles.

    Prediction consistency is the fraction of questions where the
    model picks the same option text in every shuffled ordering.
    With continuation scoring this should be 1.0.
    """
    original_picks = []
    correct = 0
    for q in questions:
        pick = pick_option(model, tok, q["question"], q["options"])
        original_picks.append(q["options"][pick])
        correct += pick == q["answer"]
    accuracy = correct / len(questions)

    consistent = 0
    shuffled_correct = 0
    shuffled_total = 0
    for idx, q in enumerate(questions):
        picks = {original_picks[idx]}
        for seed in shuffle_seeds:
            rng = random.Random(seed * 1000 + q["id"])
            order = list(range(len(q["options"])))
            rng.shuffle(order)
            shuffled_options = [q["options"][i] for i in order]
            pick = pick_option(model, tok, q["question"], shuffled_options)
            picks.add(shuffled_options[pick])
            shuffled_correct += order[pick] == q["answer"]
            shuffled_total += 1
        consistent += len(picks) == 1
    return {
        "accuracy": accuracy,
        "correct": correct,
        "n": len(questions),
        "shuffled_accuracy": shuffled_correct / shuffled_total,
        "prediction_consistency": consistent / len(questions),
    }


def main():
    ap = argparse.ArgumentParser(description="Bias-controlled evaluation")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--benchmark",
                    default="data/benchmark/biology_qa_benchmark_balanced.json")
    ap.add_argument("--freeform", default=None,
                    help="Optional free form question file to generate answers for.")
    ap.add_argument("--shuffle-seeds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(os.path.join(ROOT, args.benchmark), encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    print(f"benchmark: {args.benchmark} ({len(questions)} questions)")

    baselines = heuristic_baselines(questions)
    print("heuristic baselines (no knowledge):")
    print(f"  longest answer:  {baselines['longest_answer']:.1%}")
    print(f"  shortest answer: {baselines['shortest_answer']:.1%}")
    for p, acc in sorted(baselines["position_only"].items()):
        print(f"  always position {p}: {acc:.1%}")
    print(f"  chance:          {baselines['chance']:.1%}")

    model, tok, ckpt, cfg = load_model(args.config, args.checkpoint)
    print(f"model: {cfg['name']} (step {ckpt.get('step', '?')}, "
          f"val loss {ckpt.get('val_loss', '?')})")

    result = evaluate(model, tok, questions,
                      list(range(args.shuffle_seeds)))
    print(f"model accuracy: {result['accuracy']:.1%} "
          f"({result['correct']}/{result['n']})")
    print(f"shuffled accuracy: {result['shuffled_accuracy']:.1%}")
    print(f"prediction consistency across shuffles: "
          f"{result['prediction_consistency']:.1%}")
    best_heuristic = max(baselines["longest_answer"],
                         baselines["shortest_answer"],
                         max(baselines["position_only"].values()))
    print(f"best heuristic baseline: {best_heuristic:.1%}")
    print("model score is meaningful only above the best heuristic "
          "baseline, not just above chance.")

    out = {
        "model": cfg["name"],
        "benchmark": args.benchmark,
        "heuristic_baselines": baselines,
        "result": result,
    }

    if args.freeform:
        with open(os.path.join(ROOT, args.freeform), encoding="utf-8") as f:
            freeform = json.load(f)["questions"]
        print(f"\nfree form questions: {len(freeform)} "
              f"(generate answers, score against key points)")
        # Generation is left to src/generate.py so this script stays a
        # scoring tool. Record the questions for the run.
        out["freeform_questions"] = [q["id"] for q in freeform]

    if args.out:
        out_path = os.path.join(ROOT, "data", "benchmark", args.out + ".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
