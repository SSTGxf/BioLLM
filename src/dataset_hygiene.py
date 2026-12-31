"""Dataset deduplication and held-out contamination detection for BioLLM.

Offline, standard-library-only utility. It does not train, extract, or
evaluate a model, and it makes no biological or clinical claims. Its job
is narrower and earlier in the pipeline: before Sinclair (foundational)
or Yamanaka (flagship) training data is trusted, prove that

1. the training corpus is not silently full of exact or near duplicates
   (which inflate memorisation and make validation loss meaningless),
   and
2. held-out / benchmark material does not appear, verbatim or nearly
   verbatim, inside the training corpus (contamination).

Motivation recorded in docs/TRAINING.md: Sinclair v0.2 scored 77.5% on a
40-question benchmark while 27 of those questions appeared verbatim in
the training Q&A pairs, and its validation split was text the model had
already seen repeatedly. This module is the mechanical gate that catches
that class of error before a run, not after it.

Usage:
    python src/dataset_hygiene.py \
        --train data/qa_pairs.txt data/corpus.txt \
        --heldout data/benchmark/biology_qa_benchmark.json \
        --fail-on-contamination

Exit codes: 0 = clean (or report-only), 2 = contamination found while
--fail-on-contamination was set, 1 = usage / IO error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Canonical form for comparison: NFKC, casefolded, punctuation-free.

    "What is a senescent cell?" and "what  is a senescent cell" compare
    equal, which is the point: trivial reformatting must not hide a leak.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_WORD_RE.findall(folded))


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def fingerprint(text: str) -> str:
    """SHA-256 of the normalized text; the exact-duplicate key."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Word n-grams. Short texts yield one shingle of the whole text."""
    words = tokens(text)
    if not words:
        return set()
    if len(words) <= n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def containment(needle: set, haystack: set) -> float:
    """Fraction of the needle's shingles present in the haystack.

    Containment, not Jaccard, is the contamination metric: a short
    benchmark question embedded in a huge corpus has tiny Jaccard but
    containment 1.0.
    """
    if not needle:
        return 0.0
    return len(needle & haystack) / len(needle)


@dataclass
class Document:
    id: str
    text: str
    source: str = ""


@dataclass
class DuplicateGroup:
    fingerprint: str
    document_ids: list[str]


@dataclass
class NearDuplicatePair:
    left_id: str
    right_id: str
    similarity: float


@dataclass
class ContaminationHit:
    heldout_id: str
    train_id: str
    kind: str  # "exact" | "verbatim-substring" | "shingle-overlap"
    score: float


@dataclass
class HygieneReport:
    train_documents: int
    heldout_documents: int
    exact_duplicate_groups: list[DuplicateGroup] = field(default_factory=list)
    near_duplicate_pairs: list[NearDuplicatePair] = field(default_factory=list)
    contamination: list[ContaminationHit] = field(default_factory=list)

    @property
    def duplicate_documents(self) -> int:
        """Extra copies beyond the first in each exact-duplicate group."""
        return sum(len(g.document_ids) - 1 for g in self.exact_duplicate_groups)

    @property
    def contaminated_heldout_ids(self) -> list[str]:
        return sorted({h.heldout_id for h in self.contamination})

    def to_dict(self) -> dict:
        return {
            "train_documents": self.train_documents,
            "heldout_documents": self.heldout_documents,
            "exact_duplicate_groups": [
                {"fingerprint": g.fingerprint, "document_ids": g.document_ids}
                for g in self.exact_duplicate_groups
            ],
            "duplicate_documents": self.duplicate_documents,
            "near_duplicate_pairs": [
                {"left_id": p.left_id, "right_id": p.right_id,
                 "similarity": round(p.similarity, 4)}
                for p in self.near_duplicate_pairs
            ],
            "contamination": [
                {"heldout_id": h.heldout_id, "train_id": h.train_id,
                 "kind": h.kind, "score": round(h.score, 4)}
                for h in self.contamination
            ],
            "contaminated_heldout_ids": self.contaminated_heldout_ids,
            "clean": not self.contamination,
        }


def find_exact_duplicates(docs: list[Document]) -> list[DuplicateGroup]:
    by_fp: dict[str, list[str]] = {}
    for doc in docs:
        if normalize(doc.text):
            by_fp.setdefault(fingerprint(doc.text), []).append(doc.id)
    return [
        DuplicateGroup(fp, ids)
        for fp, ids in sorted(by_fp.items())
        if len(ids) > 1
    ]


def find_near_duplicates(
    docs: list[Document], threshold: float = 0.8, n: int = 8
) -> list[NearDuplicatePair]:
    """Pairwise shingle-Jaccard near-duplicate scan.

    O(d^2) in document count, intended for Q&A-pair / paragraph scale
    inputs, not for sharding a web corpus. Exact duplicates are reported
    by find_exact_duplicates and skipped here to avoid double counting.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    prepared = [
        (doc, fingerprint(doc.text), shingles(doc.text, n))
        for doc in docs
        if normalize(doc.text)
    ]
    pairs: list[NearDuplicatePair] = []
    for i, (left, left_fp, left_sh) in enumerate(prepared):
        for right, right_fp, right_sh in prepared[i + 1 :]:
            if left_fp == right_fp:
                continue
            sim = jaccard(left_sh, right_sh)
            if sim >= threshold:
                pairs.append(NearDuplicatePair(left.id, right.id, sim))
    return pairs


def find_contamination(
    train: list[Document],
    heldout: list[Document],
    threshold: float = 0.5,
    n: int = 8,
) -> list[ContaminationHit]:
    """Flag held-out items leaking into training documents.

    Three signals, strongest first: identical normalized text, the
    held-out text appearing as a normalized substring of a training
    document, or at least `threshold` of the held-out item's word
    shingles appearing in one training document (near-verbatim leak
    with light rewording).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    prepared_train = [
        (doc, normalize(doc.text), shingles(doc.text, n)) for doc in train
    ]
    hits: list[ContaminationHit] = []
    for item in heldout:
        item_norm = normalize(item.text)
        if not item_norm:
            continue
        item_sh = shingles(item.text, n)
        for doc, doc_norm, doc_sh in prepared_train:
            if not doc_norm:
                continue
            if item_norm == doc_norm:
                hits.append(ContaminationHit(item.id, doc.id, "exact", 1.0))
            elif item_norm in doc_norm:
                hits.append(
                    ContaminationHit(item.id, doc.id, "verbatim-substring", 1.0)
                )
            else:
                score = containment(item_sh, doc_sh)
                if score >= threshold:
                    hits.append(
                        ContaminationHit(item.id, doc.id, "shingle-overlap", score)
                    )
    return hits


def audit(
    train: list[Document],
    heldout: list[Document] | None = None,
    near_dup_threshold: float = 0.8,
    contamination_threshold: float = 0.5,
    shingle_size: int = 8,
) -> HygieneReport:
    heldout = heldout or []
    return HygieneReport(
        train_documents=len(train),
        heldout_documents=len(heldout),
        exact_duplicate_groups=find_exact_duplicates(train),
        near_duplicate_pairs=find_near_duplicates(
            train, near_dup_threshold, shingle_size
        ),
        contamination=find_contamination(
            train, heldout, contamination_threshold, shingle_size
        ),
    )


def load_documents(path: Path) -> list[Document]:
    """Load documents from .txt (blank-line separated) or .json.

    JSON shapes accepted: a list of strings, a list of objects with a
    "text" or "question" field, or the BioLLM benchmark shape
    {"questions": [{"id": ..., "question": ..., "options": [...]}]}.
    For benchmark items the question plus its options form the held-out
    text, since a leak of either compromises the item.
    """
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        items = data.get("questions", data) if isinstance(data, dict) else data
        docs: list[Document] = []
        for i, item in enumerate(items):
            if isinstance(item, str):
                docs.append(Document(f"{path.name}:{i}", item, str(path)))
            elif isinstance(item, dict):
                text = item.get("text") or item.get("question") or ""
                options = item.get("options") or []
                if options:
                    text = text + " " + " ".join(str(o) for o in options)
                doc_id = str(item.get("id", i))
                docs.append(Document(f"{path.name}:{doc_id}", text, str(path)))
            else:
                raise ValueError(f"{path}: unsupported JSON item at index {i}")
        return docs
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    return [
        Document(f"{path.name}:{i}", block, str(path))
        for i, block in enumerate(blocks)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="BioLLM dataset dedup + held-out contamination audit "
        "(offline, no training, no model evaluation)."
    )
    parser.add_argument("--train", nargs="+", required=True,
                        help="Training text/JSON files to audit")
    parser.add_argument("--heldout", nargs="*", default=[],
                        help="Held-out / benchmark files that must not leak")
    parser.add_argument("--near-dup-threshold", type=float, default=0.8)
    parser.add_argument("--contamination-threshold", type=float, default=0.5)
    parser.add_argument("--shingle-size", type=int, default=8)
    parser.add_argument("--out", help="Write the JSON report to this path")
    parser.add_argument("--fail-on-contamination", action="store_true",
                        help="Exit 2 when any contamination is found")
    args = parser.parse_args(argv)

    try:
        train = [d for p in args.train for d in load_documents(Path(p))]
        heldout = [d for p in args.heldout for d in load_documents(Path(p))]
        report = audit(
            train, heldout,
            near_dup_threshold=args.near_dup_threshold,
            contamination_threshold=args.contamination_threshold,
            shingle_size=args.shingle_size,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"dataset_hygiene: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if args.fail_on_contamination and report.contamination:
        print(
            f"dataset_hygiene: CONTAMINATION in "
            f"{len(report.contaminated_heldout_ids)} held-out item(s)",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
