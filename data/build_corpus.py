"""Build data/corpus_train.txt and data/corpus_val.txt from the sources.

Sources, in order:
  1. OpenStax Biology 2e text (CC BY 4.0), cleaned and sampled so it
     covers the whole book instead of only the first chapters.
  2. Seth's longevity biology notes (his own writing), repeated so the
     model sees the longevity content often.
  3. data/qa_pairs.txt, the Q and A pairs, repeated so the model learns
     the question-answer format and the key facts.

Repetition is deliberate: this is a small corpus for a small model,
and repeating the highest-value text is how a small model learns it.

Splitting (fixed in v0.3): the train/validation split happens BEFORE
repetition and BEFORE tokenization, at the source level, so no
validation text ever appears in training:
  - Q and A pairs are deduplicated by question, shuffled with a
    fixed seed, and 10% are held out for validation. Train pairs
    are repeated 16x, validation pairs appear once.
  - OpenStax is sampled into 48 slices; slices 11 and 35 are held
    out for validation.
  - Notes are split by paragraph; the last 5% of paragraphs are
    held out for validation.
A split manifest (data/split_manifest.json) records exactly what
went where, and a contamination check fails the build if any
validation item appears in the training sources.

The combined legacy file data/corpus.txt is still written for the
old v0.1/v0.2 configs. New runs must use the split files.

Required sources: if any source file is missing, the build FAILS
instead of warning and continuing. A run with a missing source
would silently train on the wrong data (v0.2 on Colab trained
without the longevity notes because the old path did not exist
there and only warned).

Usage:
    python -m data.build_corpus
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE

OPENSTAX_TARGET_CHARS = 3_000_000
NOTES_REPEAT = 6
QA_REPEAT = 16
QA_VAL_FRAC = 0.10
OPENSTAX_VAL_SLICES = (11, 35)
NOTES_VAL_FRAC = 0.05
SPLIT_SEED = 42

NOTES_PATH = os.environ.get(
    "BIOLLM_NOTES_PATH", os.path.join(DATA, "longevity-notes.md"))


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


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


def clean_open_sources(raw):
    """Clean the v0.4 open-sources text (already plain text).

    Drops the per-source header lines (they are provenance
    metadata, not content) and collapses whitespace.
    """
    lines = raw.splitlines()
    kept = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("=== SOURCE:"):
            continue
        kept.append(s)
    return re.sub(r"\s+", " ", "\n".join(kept))


def sample_slices(text, target_chars, seed=0):
    """Evenly spaced slices across the whole book, as a list."""
    if len(text) <= target_chars:
        return [text]
    rng = random.Random(seed)
    n_slices = 48
    slice_len = target_chars // n_slices
    step = len(text) // n_slices
    parts = []
    for i in range(n_slices):
        start = i * step + rng.randint(0, max(0, step - slice_len))
        parts.append(text[start:start + slice_len])
    return parts


def parse_qa(text):
    pairs = []
    for block in re.split(r"\n(?=Q:\s)", text):
        b = block.strip()
        if not b.startswith("Q:"):
            continue
        m = re.match(r"Q:\s*(.*?)\nA:\s*(.*)", b, re.S)
        if m:
            pairs.append((m.group(1).strip(), m.group(2).strip()))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--textbook", default=os.path.join(DATA, "openstax-biology-2e-raw.txt"),
                    help="textbook raw text file (default: OpenStax Biology 2e)")
    ap.add_argument("--textbook-name", default="openstax",
                    help="short name for the textbook source (openstax or open-sources)")
    ap.add_argument("--target-chars", type=int, default=OPENSTAX_TARGET_CHARS,
                    help="target textbook chars after sampling")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for output files, e.g. _v04 (default: none, v0.3 files)")
    ap.add_argument("--mechanisms", action="store_true",
                    help="also include data/qa_mechanisms.txt mechanism and "
                         "reasoning pairs (E002 improved knowledge representation). "
                         "Off by default so earlier corpora reproduce exactly.")
    args = ap.parse_args()

    raw_path = args.textbook
    if not os.path.exists(raw_path):
        fail(f"textbook raw text not found: {raw_path} (required, refusing to build a corpus without it)")
    with open(raw_path, encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    if args.textbook_name == "open-sources":
        cleaned = clean_open_sources(raw)
    else:
        cleaned = clean_openstax(raw)
    textbook = sample_slices(cleaned, args.target_chars)
    print(f"textbook ({args.textbook_name}): {len(textbook)} slices, "
          f"{sum(len(s) for s in textbook):,} chars after cleaning and sampling")

    if not os.path.exists(NOTES_PATH):
        fail(f"longevity notes not found: {NOTES_PATH} (required; set BIOLLM_NOTES_PATH to override)")
    with open(NOTES_PATH, encoding="utf-8") as f:
        notes = f.read()
    notes = re.sub(r"^#+\s*", "", notes, flags=re.M)
    notes = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", notes)
    print(f"notes: {len(notes):,} chars, repeated {NOTES_REPEAT}x")

    qa_path = os.path.join(DATA, "qa_pairs.txt")
    if not os.path.exists(qa_path):
        fail(f"Q and A pairs not found: {qa_path} (required)")
    with open(qa_path, encoding="utf-8") as f:
        qa_pairs = parse_qa(f.read())
    print(f"qa: {len(qa_pairs)} pairs")

    if args.mechanisms:
        mech_path = os.path.join(DATA, "qa_mechanisms.txt")
        if not os.path.exists(mech_path):
            fail(f"mechanism Q and A not found: {mech_path} (required with --mechanisms)")
        with open(mech_path, encoding="utf-8") as f:
            mech_pairs = parse_qa(f.read())
        print(f"mechanisms: {len(mech_pairs)} pairs (E002 knowledge representation)")
        qa_pairs = qa_pairs + mech_pairs
        print(f"qa total with mechanisms: {len(qa_pairs)} pairs")

    # --- split BEFORE repetition ---
    # Q and A: dedup by question (keep first), shuffle, hold out 10%.
    seen_q = set()
    deduped = []
    dropped = 0
    for q, a in qa_pairs:
        nq = norm(q)
        if nq in seen_q:
            dropped += 1
            continue
        seen_q.add(nq)
        deduped.append((q, a))
    print(f"qa dedup: dropped {dropped} duplicate-question pairs, {len(deduped)} unique")
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(deduped)
    n_val_qa = max(1, int(len(deduped) * QA_VAL_FRAC))
    val_qa, train_qa = deduped[:n_val_qa], deduped[n_val_qa:]
    print(f"qa split: {len(train_qa)} train, {len(val_qa)} val")

    # Textbook: hold out slices 11 and 35.
    val_tb = [textbook[i] for i in OPENSTAX_VAL_SLICES]
    train_tb = [s for i, s in enumerate(textbook) if i not in OPENSTAX_VAL_SLICES]

    # Notes: split by paragraph, hold out the last 5%.
    paras = [p.strip() for p in re.split(r"\n\s*\n", notes) if p.strip()]
    seen_p = set()
    uniq_paras = []
    for p in paras:
        if p in seen_p:
            continue
        seen_p.add(p)
        uniq_paras.append(p)
    n_val_notes = max(1, int(len(uniq_paras) * NOTES_VAL_FRAC))
    train_paras, val_paras = uniq_paras[:-n_val_notes], uniq_paras[-n_val_notes:]
    print(f"notes split: {len(train_paras)} train paragraphs, {len(val_paras)} val")

    def join_qa(pairs, repeat):
        return ("\n\n".join(f"Q: {q}\nA: {a}" for q, a in pairs) + "\n\n") * repeat

    train_text = "\n\n".join([
        "\n\n".join(train_tb),
        (("\n\n".join(train_paras)) + "\n\n") * NOTES_REPEAT,
        join_qa(train_qa, QA_REPEAT),
    ])
    val_text = "\n\n".join([
        "\n\n".join(val_tb),
        "\n\n".join(val_paras),
        join_qa(val_qa, 1),
    ])

    # --- contamination check: no validation item in the training sources ---
    train_qa_text = join_qa(train_qa, 1)
    train_notes_text = "\n\n".join(train_paras)
    train_tb_text = "\n\n".join(train_tb)
    problems = []
    # Question overlap is an exact match against train questions.
    # A substring search over the full train text false-positives on
    # short questions: "What is RNA?" is a substring of the train
    # question "What is RNA interference?", which is not leakage.
    # Answer overlap stays a verbatim substring check, because a
    # full val answer appearing in train text is real contamination.
    train_questions = {norm(q) for q, _ in train_qa}
    norm_train_qa_text = norm(train_qa_text)
    for q, a in val_qa:
        if norm(q) in train_questions:
            problems.append(f"val Q duplicates a train Q: {q[:80]}")
        if norm(a) and norm(a) in norm_train_qa_text:
            problems.append(f"val A in train Q&A: {q[:80]}")
    for p in val_paras:
        if norm(p) and norm(p) in norm(train_notes_text):
            problems.append(f"val notes paragraph in train notes: {p[:80]}")
    for s in val_tb:
        if norm(s) and norm(s) in norm(train_tb_text):
            problems.append(f"val textbook slice in train textbook ({args.textbook_name})")
    if problems:
        fail("contamination check failed:\n" + "\n".join(problems))
    print("contamination check: 0 overlaps between validation and training sources")

    out_train = os.path.join(DATA, f"corpus_train{args.out_suffix}.txt")
    out_val = os.path.join(DATA, f"corpus_val{args.out_suffix}.txt")
    with open(out_train, "w", encoding="utf-8") as f:
        f.write(train_text)
    with open(out_val, "w", encoding="utf-8") as f:
        f.write(val_text)
    # Legacy combined file, for the old v0.1/v0.2 configs.
    with open(os.path.join(DATA, f"corpus{args.out_suffix}.txt"), "w", encoding="utf-8") as f:
        f.write(train_text + "\n\n" + val_text)
    print(f"train corpus: {len(train_text):,} chars -> {out_train}")
    print(f"val corpus: {len(val_text):,} chars -> {out_val}")

    manifest = {
        "seed": SPLIT_SEED,
        "textbook": args.textbook_name,
        "textbook_file": os.path.basename(raw_path),
        "textbook_target_chars": args.target_chars,
        "qa_train": len(train_qa),
        "qa_val": len(val_qa),
        "qa_val_questions": [q for q, _ in val_qa],
        "qa_dropped_duplicates": dropped,
        "textbook_val_slices": list(OPENSTAX_VAL_SLICES),
        "notes_train_paragraphs": len(train_paras),
        "notes_val_paragraphs": len(val_paras),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
    }
    with open(os.path.join(DATA, f"split_manifest{args.out_suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"split manifest -> data/split_manifest{args.out_suffix}.json")

    # Genesis Phase II Div I: dataset registry entry beside the split
    # manifest. Recorded, not build-blocking: the fail-closed license
    # gate lives in src/train.py --registry / --registry-check, so old
    # corpora (v0.3 OpenStax) still reproduce exactly.
    try:
        sys.path.insert(0, os.path.dirname(DATA))
        from src.registry import DatasetEntry, sha256_file
        if args.textbook_name == "open-sources":
            src_manifest = json.loads(open(os.path.join(
                DATA, "sources_manifest.json"), encoding="utf-8").read())
            reg_sources = [{"name": x.get("name"), "license": x.get("license"),
                            "origin": x.get("origin"), "version": x.get("version")}
                           for x in src_manifest.get("sources", [])]
        else:
            reg_sources = [{"name": args.textbook_name, "license": "openstax"}]
        reg_sources += [{"name": "longevity-notes", "license": "own-writing"},
                        {"name": "qa-pairs", "license": "own-writing"}]
        entry = DatasetEntry(
            name="sinclair", version=args.out_suffix.lstrip("_") or "v0.3",
            sources=reg_sources,
            train_corpus=os.path.basename(out_train),
            val_corpus=os.path.basename(out_val),
            train_sha256=sha256_file(out_train), val_sha256=sha256_file(out_val),
            split_manifest=f"split_manifest{args.out_suffix}.json",
            contamination_checked=True)
        verdict = entry.validate(commercial=True)
        reg_path = os.path.join(DATA, f"dataset_registry{args.out_suffix}.json")
        with open(reg_path, "w", encoding="utf-8") as f:
            json.dump(dict(vars(entry), gate="passed" if verdict["ok"] else "blocked",
                           license_errors=verdict["errors"],
                           obligations=verdict["obligations"]), f, indent=2)
        print(f"dataset registry -> data/dataset_registry{args.out_suffix}.json "
              f"(gate={'passed' if verdict['ok'] else 'blocked'})")
    except Exception as exc:  # registry must never break a corpus build
        print(f"WARNING: dataset registry entry not written: {exc}")

    # --- benchmark exclusion check (fails the build on any leak) ---
    verify = os.path.join(DATA, "verify_benchmark_exclusion.py")
    if not os.path.exists(verify):
        fail(f"benchmark exclusion check missing: {verify}")
    r = subprocess.run([sys.executable, verify, "--train", out_train,
                        "--val", out_val, "--textbook", raw_path], check=False)
    if r.returncode != 0:
        fail("benchmark exclusion check failed, see above")
    print("benchmark exclusion check: passed")


if __name__ == "__main__":
    main()
