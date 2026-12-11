"""Verify benchmark questions and answers are excluded from training data.

Usage:
    python data/verify_benchmark_exclusion.py --train data/corpus_train.txt --val data/corpus_val.txt

Checks every benchmark question and every correct option longer
than 25 characters against the training and validation corpora.
A hit that also appears in the OpenStax raw text is a textbook
overlap warning (the benchmark was written from OpenStax, so the
textbook teaching the same facts is expected). A hit that does
NOT appear in OpenStax is an error: benchmark material leaked
into the training data. Short options (single words like
"Ribosome" or "Heart") are not checked: they are ordinary
vocabulary that also appears in the textbook, and excluding
them is neither possible nor meaningful.

Exits 0 when clean, 1 on any error.
"""

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE
MIN_OPTION_CHARS = 25


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--benchmark", default=os.path.join(DATA, "benchmark", "biology_qa_benchmark.json"))
    ap.add_argument("--textbook", default=os.path.join(DATA, "openstax-biology-2e-raw.txt"),
                    help="textbook raw text used as the overlap reference")
    args = ap.parse_args()

    with open(args.benchmark, encoding="utf-8") as f:
        bench = json.load(f)
    questions = bench["questions"]

    raw_path = args.textbook
    raw = ""
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8", errors="ignore") as f:
            raw = norm(f.read())

    files = {}
    for label, path in (("train", args.train), ("val", args.val)):
        if not os.path.exists(path):
            print(f"ERROR: {label} corpus not found: {path}", file=sys.stderr)
            return 1
        with open(path, encoding="utf-8") as f:
            files[label] = norm(f.read())

    errors = []
    warnings = []
    for item in questions:
        q = norm(item["question"])
        correct = norm(item["options"][item["answer"]])
        # Question: line equality (after stripping Q:/A: prefixes) or
        # the question with its "?" in the raw text. Plain substring
        # matching is wrong here: "What is an enzyme?" is a prefix of
        # the legitimate, different question "What is an enzyme
        # inhibitor?", and that must not count as a leak.
        q_with_mark = item["question"].lower().rstrip("?") + "?"
        for label, path in (("train", args.train), ("val", args.val)):
            with open(path, encoding="utf-8") as f:
                raw_text = f.read()
            hit = q_with_mark in raw_text.lower()
            if not hit:
                for line in raw_text.splitlines():
                    l = re.sub(r"^[qa]:\s*", "", line.strip(), flags=re.I)
                    if l and norm(l) == q:
                        hit = True
                        break
            if hit:
                msg = f"Q{item['id']} question in {label} corpus: {item['question']}"
                if q in raw:
                    warnings.append(msg + " (also in textbook, overlap)")
                else:
                    errors.append(msg)
        # Correct option (>25 chars): normalized substring.
        if len(correct) > MIN_OPTION_CHARS:
            for label, body in files.items():
                if correct and correct in body:
                    msg = f"Q{item['id']} correct option in {label} corpus: {correct[:90]}"
                    if correct in raw:
                        warnings.append(msg + " (also in textbook, overlap)")
                    else:
                        errors.append(msg)
    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e)
    if errors:
        print(f"FAILED: {len(errors)} benchmark leak(s), {len(warnings)} textbook overlap warning(s)")
        return 1
    print(f"OK: no benchmark leaks in train/val corpora ({len(warnings)} textbook overlap warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
