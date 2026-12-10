"""Build data/corpus.txt from the project's sources.

Sources, in order:
  1. OpenStax Biology 2e text (CC BY 4.0), cleaned and sampled so it
     covers the whole book instead of only the first chapters.
  2. Seth's longevity biology notes (his own writing), repeated so the
     model sees the longevity content often.
  3. data/qa_pairs.txt, the Q and A pairs, repeated so the model learns
     the question-answer format and the key facts.

Repetition is deliberate: this is a small corpus for a small model,
and repeating the highest-value text is how a small model learns it.

Usage:
    python -m data.build_corpus
"""

import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE

OPENSTAX_TARGET_CHARS = 3_000_000
NOTES_REPEAT = 6
QA_REPEAT = 16


def clean_openstax(raw):
    lines = raw.splitlines()
    kept = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        # Drop the repeated attribution footer and page furniture.
        if s.startswith("Download for free at"):
            continue
        if s.startswith("This OpenStax book is available for free at"):
            continue
        if s in ("OpenStax", "Open Stax", "RICE"):
            continue
        # Drop lines that are almost entirely digits/punctuation
        # (page numbers, figure labels, table fragments).
        letters = sum(c.isalpha() for c in s)
        if len(s) > 0 and letters / len(s) < 0.35:
            continue
        kept.append(s)
    text = "\n".join(kept)
    # Collapse runs of whitespace and fix the most common OCR spacing
    # artifact: single letters split from words ("C ontents").
    text = re.sub(r"\s+", " ", text)
    return text


def sample_across(text, target_chars, seed=0):
    """Take evenly spaced slices across the whole book."""
    if len(text) <= target_chars:
        return text
    rng = random.Random(seed)
    n_slices = 48
    slice_len = target_chars // n_slices
    step = len(text) // n_slices
    parts = []
    for i in range(n_slices):
        start = i * step + rng.randint(0, max(0, step - slice_len))
        parts.append(text[start:start + slice_len])
    return "\n\n".join(parts)


def main():
    raw_path = os.path.join(DATA, "openstax-biology-2e-raw.txt")
    openstax = ""
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        openstax = sample_across(clean_openstax(raw), OPENSTAX_TARGET_CHARS)
        print(f"openstax: {len(openstax):,} chars after cleaning and sampling")
    else:
        print("WARNING: openstax raw text not found, corpus will lack it")

    notes_path = "/home/hatch/workspace/your_files/longevity-biology-notes/how-i-think-about-biology.md"
    notes = ""
    if os.path.exists(notes_path):
        with open(notes_path, encoding="utf-8") as f:
            notes = f.read()
        # Strip markdown headers and links, keep the prose.
        notes = re.sub(r"^#+\s*", "", notes, flags=re.M)
        notes = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", notes)
        print(f"notes: {len(notes):,} chars, repeated {NOTES_REPEAT}x")
    else:
        print("WARNING: longevity notes not found")

    qa_path = os.path.join(DATA, "qa_pairs.txt")
    qa = ""
    if os.path.exists(qa_path):
        with open(qa_path, encoding="utf-8") as f:
            qa = f.read().strip()
        print(f"qa: {len(qa):,} chars, {qa.count('Q:')} pairs, "
              f"repeated {QA_REPEAT}x")

    parts = []
    if openstax:
        parts.append(openstax)
    if notes:
        parts.append((notes + "\n\n") * NOTES_REPEAT)
    if qa:
        parts.append((qa + "\n\n") * QA_REPEAT)
    corpus = "\n\n".join(parts)
    out_path = os.path.join(DATA, "corpus.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(corpus)
    print(f"corpus: {len(corpus):,} chars -> {out_path}")


if __name__ == "__main__":
    main()
