"""Phase 2 flywheel: turn corrections into v0.2 training pairs.

When a user flags a bad answer in the Gradio UI (or with
--log in the CLI), the correction lands in
data/corrections/corrections.jsonl with the question, the bad
answer, and the correction. This script turns those records
into clean Q and A pairs for the next training run.

Usage:
    python src/feedback.py
    python src/feedback.py --apply   # also appends the pairs to data/qa_pairs.txt

Rules:
- A record needs a non-empty question and a non-empty
  correction. Records without a correction are skipped.
- Duplicates (same question, normalised) are merged, keeping
  the newest correction.
- Nothing is applied automatically. A human reads the pairs
  first, because a wrong correction is worse than no
  correction. --apply is the explicit opt-in.
- Output: data/corrections/qa_pairs_v0.2.txt, in the same
  "Q: ...\\nA: ..." format as data/qa_pairs.txt.
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORRECTIONS = os.path.join(ROOT, "data", "corrections", "corrections.jsonl")
OUT = os.path.join(ROOT, "data", "corrections", "qa_pairs_v0.2.txt")
QA_PAIRS = os.path.join(ROOT, "data", "qa_pairs.txt")


def normalise(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def load_corrections():
    if not os.path.exists(CORRECTIONS):
        return []
    records = []
    with open(CORRECTIONS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_pairs(records):
    by_question = {}
    for rec in records:
        q = (rec.get("question") or "").strip()
        a = (rec.get("correction") or "").strip()
        if not q or not a:
            continue
        by_question[normalise(q)] = (q, a)
    return sorted(by_question.values())


def main():
    ap = argparse.ArgumentParser(description="Build v0.2 pairs from corrections")
    ap.add_argument("--apply", action="store_true",
                    help="Append the pairs to data/qa_pairs.txt as well.")
    args = ap.parse_args()

    records = load_corrections()
    pairs = build_pairs(records)
    print(f"correction records: {len(records)}")
    print(f"usable pairs: {len(pairs)}")
    if not pairs:
        print("nothing to do. Corrections land in data/corrections/ "
              "when users flag bad answers.")
        return

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for q, a in pairs:
            f.write(f"Q: {q}\nA: {a}\n\n")
    print(f"wrote {OUT} ({len(pairs)} pairs)")

    if args.apply:
        with open(QA_PAIRS, "a", encoding="utf-8") as f:
            for q, a in pairs:
                f.write(f"\nQ: {q}\nA: {a}\n")
        print(f"appended {len(pairs)} pairs to {QA_PAIRS}")
        print("Remember: rebuild the corpus (data/build_corpus.py) "
              "and retrain before these take effect.")


if __name__ == "__main__":
    main()
