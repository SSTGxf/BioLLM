# Dataset hygiene: dedup and contamination gate

Offline audit utility: `src/dataset_hygiene.py` (standard library only).
It runs before training, not instead of evaluation, and it makes no
biological, clinical, or model-quality claims.

## Why

Sinclair is the foundational model and Yamanaka the flagship research
model; both are only as trustworthy as their data splits. The recorded
failure this gate exists to prevent is in `docs/TRAINING.md`: Sinclair
v0.2's benchmark had 27 of 40 questions verbatim in the training Q&A
pairs, and its validation split was repeated Q&A text, so neither
number measured generalisation cleanly. v0.3 fixed the method by hand.
This utility makes that check mechanical and repeatable.

## What it checks

- **Exact duplicates** in the training set, after Unicode NFKC
  normalisation, casefolding, and punctuation removal, so reformatting
  cannot hide a copy.
- **Near duplicates**: pairwise word-shingle Jaccard similarity
  (default shingle size 8, threshold 0.8). Intended for Q&A-pair and
  paragraph scale inputs; it is quadratic in document count.
- **Held-out contamination**: a held-out or benchmark item is flagged
  when it matches a training document exactly, appears verbatim
  (normalised) inside one, or shares at least the threshold fraction
  (default 0.5) of its word shingles with one. Containment is used
  rather than Jaccard because a short question inside a huge corpus
  must still score 1.0.

## Usage

```bash
# Report only
python src/dataset_hygiene.py \
  --train data/qa_pairs.txt \
  --heldout data/benchmark/biology_qa_benchmark.json

# Gate a training run: exit code 2 on any contamination
python src/dataset_hygiene.py \
  --train data/qa_pairs.txt data/corpus.txt \
  --heldout data/benchmark/biology_qa_benchmark.json \
  --fail-on-contamination --out hygiene-report.json

python -m unittest discover -s tests -p "test_dataset_hygiene.py" -v
```

Inputs: `.txt` files split into blank-line-separated documents, or
`.json` (list of strings, list of `{"text"|"question": ...}` objects,
or the BioLLM benchmark shape, where question plus options form the
held-out text). Exit codes: 0 clean/report-only, 2 contamination with
`--fail-on-contamination`, 1 usage or IO error.

## Limits, stated plainly

- Lexical, not semantic: a paraphrase that changes most words will not
  be flagged. It catches verbatim and near-verbatim leaks, which is the
  failure on record.
- A clean report proves no lexical leak was found at the chosen
  thresholds. It does not prove the benchmark is good, the split is
  representative, or the model generalises.
- This gate does not run Yamanaka State extraction or any training.
  The extraction gate stands: stage-2 extraction and training wait for
  Seth's explicit decision, and no treatment or cure claims are made
  anywhere in this work.
