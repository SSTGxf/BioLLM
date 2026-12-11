"""Full reevaluation protocol for Sinclair checkpoints.

Implements the bias controlled comparison between Sinclair versions:
- balanced benchmark accuracy with per category breakdown
- heuristic baselines (longest, shortest, position only)
- prediction consistency across shuffled answer orderings
- multiple untrained baselines for random initialization variance
- free form answer generation for scoring against key points
- raw predictions and logs preserved to JSON and markdown

Each checkpoint is evaluated with its original tokenizer and
configuration, without retraining. Benchmark question files are
private and passed by path; they are not in the public repository.

Usage:
    python src/reevaluate.py --config configs/sinclair.yaml \
        --benchmark data/benchmark/biology_qa_benchmark_balanced.json \
        --freeform data/benchmark/biology_freeform_questions.json \
        --baselines 5 --out reeval_sinclair_v0.1
"""

import argparse
import gc
import json
import os
import random
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import option_logprob
from src.evaluate_bias import heuristic_baselines
from src.generate import generate_text, load_model
from src.model import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def score_benchmark(model, tok, questions):
    """Return raw predictions and accuracy for one model."""
    predictions = []
    for q in questions:
        prompt = f"Q: {q['question']}\nA:"
        scores = [option_logprob(model, tok, prompt, opt)
                  for opt in q["options"]]
        pick = max(range(len(scores)), key=lambda i: scores[i])
        predictions.append({
            "id": q["id"],
            "topic": q["topic"],
            "question": q["question"],
            "options": q["options"],
            "picked": pick,
            "picked_text": q["options"][pick],
            "correct": q["answer"],
            "correct_text": q["options"][q["answer"]],
            "right": pick == q["answer"],
            "scores": [round(s, 4) for s in scores],
        })
    return predictions


def summarise(predictions):
    n = len(predictions)
    correct = sum(p["right"] for p in predictions)
    by_topic = {}
    for p in predictions:
        by_topic.setdefault(p["topic"], []).append(p["right"])
    topics = {
        t: {"accuracy": round(sum(v) / len(v), 3), "n": len(v),
            "correct": sum(v)}
        for t, v in sorted(by_topic.items())
    }
    return {"accuracy": round(correct / n, 4), "correct": correct,
            "n": n, "by_topic": topics}


@torch.no_grad()
def shuffle_consistency(model, tok, questions, seeds):
    """Fraction of questions where the picked option text is stable
    across shuffled orderings. Continuation scoring should give 1.0."""
    consistent = 0
    shuffled_correct = 0
    shuffled_total = 0
    for q in questions:
        prompt = f"Q: {q['question']}\nA:"
        base_scores = [option_logprob(model, tok, prompt, opt)
                       for opt in q["options"]]
        base_pick = q["options"][max(range(len(base_scores)),
                                      key=lambda i: base_scores[i])]
        picks = {base_pick}
        for seed in seeds:
            rng = random.Random(seed * 1000 + q["id"])
            order = list(range(len(q["options"])))
            rng.shuffle(order)
            shuffled = [q["options"][i] for i in order]
            scores = [option_logprob(model, tok, prompt, opt)
                      for opt in shuffled]
            pick = max(range(len(scores)), key=lambda i: scores[i])
            picks.add(shuffled[pick])
            shuffled_correct += order[pick] == q["answer"]
            shuffled_total += 1
        consistent += len(picks) == 1
    return {
        "prediction_consistency": consistent / len(questions),
        "shuffled_accuracy": shuffled_correct / shuffled_total,
        "shuffle_seeds": len(seeds),
    }


@torch.no_grad()
def freeform_answers(model, tok, questions, max_tokens=80):
    """Generate a greedy answer per free form question.

    Scoring for factual accuracy, mechanism, completeness, and
    unsupported claims is a judgment step done against the key
    points. This returns the raw answers plus a keyword coverage
    proxy, clearly labelled as a proxy and not the score.
    """
    answers = []
    for q in questions:
        prompt = f"Q: {q['question']}\nA:"
        prompt_ids = tok.encode(prompt)
        try:
            # top_k=1 makes generation greedy and deterministic.
            # Temperature must stay above zero, the model divides
            # logits by it.
            out_ids = generate_text(model, tok, prompt_ids, max_tokens,
                                    temperature=0.01, top_k=1)
            text = tok.decode(out_ids[len(prompt_ids):]).strip()
        except Exception as exc:
            text = f"[generation failed: {exc}]"
        # Stop at the next question marker if the model rambles on.
        for marker in ("\nQ:", "Q:"):
            if marker in text:
                text = text.split(marker)[0].strip()
        lower = text.lower()
        hits = []
        for point in q["key_points"]:
            words = [w for w in point.lower().split() if len(w) > 3]
            hits.append(any(w in lower for w in words))
        answers.append({
            "id": q["id"],
            "topic": q["topic"],
            "question": q["question"],
            "answer": text,
            "key_points": q["key_points"],
            "keyword_coverage_proxy": round(sum(hits) / len(hits), 3)
            if hits else None,
        })
    return answers


def main():
    ap = argparse.ArgumentParser(description="Sinclair reevaluation")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--freeform", default=None)
    ap.add_argument("--baselines", type=int, default=5,
                    help="Number of untrained random baselines.")
    ap.add_argument("--shuffle-seeds", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(ROOT, args.benchmark), encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    print(f"benchmark: {args.benchmark} ({len(questions)} questions)")

    baselines_h = heuristic_baselines(questions)
    print(f"heuristic baselines: longest {baselines_h['longest_answer']:.1%}, "
          f"shortest {baselines_h['shortest_answer']:.1%}, "
          f"chance {baselines_h['chance']:.1%}")

    model, tok, ckpt, cfg = load_model(args.config, args.checkpoint)
    version = cfg.get("version", "?")
    print(f"model: {cfg['name']} v{version} "
          f"(step {ckpt.get('step', '?')}, val loss {ckpt.get('val_loss', '?')})")

    predictions = score_benchmark(model, tok, questions)
    summary = summarise(predictions)
    print(f"trained balanced accuracy: {summary['accuracy']:.1%} "
          f"({summary['correct']}/{summary['n']})")
    for topic, t in summary["by_topic"].items():
        print(f"  {topic}: {t['accuracy']:.1%} ({t['correct']}/{t['n']})")

    consistency = shuffle_consistency(
        model, tok, questions, list(range(args.shuffle_seeds)))
    print(f"prediction consistency: "
          f"{consistency['prediction_consistency']:.1%}, "
          f"shuffled accuracy {consistency['shuffled_accuracy']:.1%}")

    freeform = []
    if args.freeform:
        with open(os.path.join(ROOT, args.freeform), encoding="utf-8") as f:
            ff_questions = json.load(f)["questions"]
        freeform = freeform_answers(model, tok, ff_questions)
        proxy = [a["keyword_coverage_proxy"] for a in freeform
                 if a["keyword_coverage_proxy"] is not None]
        print(f"free form: {len(freeform)} answers generated, "
              f"mean keyword coverage proxy {statistics.mean(proxy):.1%} "
              f"(proxy only, real scoring is against key points)")

    # Multiple untrained baselines, one at a time to bound memory.
    baseline_runs = []
    for i in range(args.baselines):
        seed = 1000 + i * 7919
        torch.manual_seed(seed)
        base = build_model(ckpt["config"])
        base.eval()
        base_pred = score_benchmark(base, tok, questions)
        base_summary = summarise(base_pred)
        baseline_runs.append({
            "seed": seed,
            "accuracy": base_summary["accuracy"],
            "correct": base_summary["correct"],
            "by_topic": base_summary["by_topic"],
            "predictions": base_pred,
        })
        print(f"untrained baseline seed {seed}: "
              f"{base_summary['accuracy']:.1%} "
              f"({base_summary['correct']}/{base_summary['n']})")
        del base, base_pred
        gc.collect()

    accs = [r["accuracy"] for r in baseline_runs]
    baseline_stats = {
        "n_runs": len(accs),
        "mean_accuracy": round(statistics.mean(accs), 4),
        "std_accuracy": round(statistics.pstdev(accs), 4) if len(accs) > 1 else 0.0,
        "min_accuracy": min(accs),
        "max_accuracy": max(accs),
    }
    print(f"untrained baselines: mean {baseline_stats['mean_accuracy']:.1%} "
          f"+/- {baseline_stats['std_accuracy']:.1%}, "
          f"range {baseline_stats['min_accuracy']:.1%} to "
          f"{baseline_stats['max_accuracy']:.1%}")

    out = {
        "model": cfg["name"],
        "version": version,
        "config": args.config,
        "checkpoint_step": ckpt.get("step"),
        "checkpoint_val_loss": ckpt.get("val_loss"),
        "benchmark": args.benchmark,
        "heuristic_baselines": baselines_h,
        "trained": summary,
        "consistency": consistency,
        "untrained_baselines": baseline_stats,
        "baseline_runs": baseline_runs,
        "predictions": predictions,
        "freeform_answers": freeform,
    }
    out_dir = os.path.join(ROOT, "data", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, args.out + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    lines = [
        f"# Reevaluation: {cfg['name']} v{version} on balanced benchmark",
        "",
        f"Trained accuracy: **{summary['accuracy']:.1%}** "
        f"({summary['correct']}/{summary['n']})",
        f"Untrained baselines ({baseline_stats['n_runs']} runs): "
        f"mean {baseline_stats['mean_accuracy']:.1%} "
        f"+/- {baseline_stats['std_accuracy']:.1%}, "
        f"range {baseline_stats['min_accuracy']:.1%} to "
        f"{baseline_stats['max_accuracy']:.1%}",
        f"Heuristic baselines: longest "
        f"{baselines_h['longest_answer']:.1%}, shortest "
        f"{baselines_h['shortest_answer']:.1%}, chance 25.0%",
        f"Prediction consistency across shuffles: "
        f"{consistency['prediction_consistency']:.1%}",
        "",
        "## By category",
        "",
    ]
    for topic, t in summary["by_topic"].items():
        lines.append(f"- {topic}: {t['accuracy']:.1%} ({t['correct']}/{t['n']})")
    if freeform:
        lines += ["", "## Free form answers (score against key points)", ""]
        for a in freeform:
            lines.append(f"Q{a['id']} ({a['topic']}): {a['question']}")
            lines.append(f"Answer: {a['answer']}")
            lines.append(f"Key points: {'; '.join(a['key_points'])}")
            lines.append("")
    md_path = os.path.join(out_dir, args.out + ".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
