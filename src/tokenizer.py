"""Unified tokenizer for BioLLM.

One tokenizer module, two vocabularies, chosen by config:

- ``bpe`` (Sinclair): byte-pair encoding learned from the training
  corpus. English biology text, subword tokens, so common biology
  words like "mitochondria" and "methylation" become single tokens
  instead of 12 characters. Learned with the classic frequency merge
  algorithm, implemented with incremental pair counts so it runs in
  a few minutes on the full corpus in pure Python.
- ``amino_acid`` (Yamanaka): a fixed 25-token vocabulary for protein
  sequences, 20 standard amino acids plus 5 special tokens. Reads
  FASTA files directly, one protein per record.

The tokenizer is saved as JSON next to the checkpoint, so inference
uses the exact same mapping as training.
"""

import json
import re
from collections import Counter

# GPT-2 style pre-tokenization: words keep a leading space, numbers
# and punctuation split off. This is what the BPE merges learn on.
_BPE_PATTERN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"
)

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<sep>", "<unk>"]

# The 20 standard amino acids, one-letter codes.
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# Non-standard / ambiguous codes (B, J, O, U, X, Z) are not in the
# vocabulary on purpose: they map to <unk>, which keeps the vocab at
# exactly 25 tokens as designed.


class BPETokenizer:
    """Byte-pair encoding tokenizer learned from a text corpus."""

    def __init__(self, vocab=None, merges=None):
        self.vocab = vocab or {}          # token string -> id
        self.merges = merges or []        # list of (left, right) token pairs, in rank order
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.itos = {i: t for t, i in self.vocab.items()}
        self.vocab_size = len(self.vocab)
        self.pad_id = self.vocab.get("<pad>", 0)
        self.bos_id = self.vocab.get("<bos>", 1)
        self.eos_id = self.vocab.get("<eos>", 2)
        self.sep_id = self.vocab.get("<sep>", 3)
        self.unk_id = self.vocab.get("<unk>", 4)

    @classmethod
    def train(cls, text, vocab_size=8000, min_freq=2):
        """Learn a BPE vocabulary from raw text.

        Starts from single characters, then repeatedly merges the most
        frequent adjacent pair. Pair counts are updated incrementally
        (only words containing the merged pair are re-scored), which is
        what makes this fast enough in pure Python.
        """
        if vocab_size < 200:
            raise ValueError("vocab_size must be at least 200")
        # Pre-tokenize into words and count frequencies.
        words = Counter(_BPE_PATTERN.findall(text))
        # Drop words that appear once: they are usually OCR noise from
        # the textbook dump and would waste merge budget.
        words = {w: c for w, c in words.items() if c >= min_freq}
        if not words:
            raise ValueError("no words survived min_freq filtering")

        # Each word is a tuple of single characters to start with.
        word_tokens = {w: tuple(w) for w in words}

        # Initial vocabulary: special tokens plus every character seen.
        vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        chars = sorted({ch for w in word_tokens for ch in w})
        for ch in chars:
            if ch not in vocab:
                vocab[ch] = len(vocab)

        def pair_counts():
            counts = Counter()
            for w, toks in word_tokens.items():
                c = words[w]
                for a, b in zip(toks, toks[1:]):
                    counts[(a, b)] += c
            return counts

        counts = pair_counts()
        merges = []
        n_merges = vocab_size - len(vocab)
        for step in range(n_merges):
            if not counts:
                break
            (a, b), freq = counts.most_common(1)[0]
            if freq < min_freq:
                break
            merged = a + b
            merges.append((a, b))
            vocab[merged] = len(vocab)
            # Only words containing this pair change: re-score those.
            affected = [w for w, toks in word_tokens.items()
                        if any(x == a and y == b for x, y in zip(toks, toks[1:]))]
            for w in affected:
                toks = word_tokens[w]
                c = words[w]
                # Remove the old pair counts for this word.
                for x, y in zip(toks, toks[1:]):
                    counts[(x, y)] -= c
                    if counts[(x, y)] <= 0:
                        del counts[(x, y)]
                # Merge the pair everywhere it occurs in this word.
                new_toks = []
                i = 0
                while i < len(toks):
                    if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                        new_toks.append(merged)
                        i += 2
                    else:
                        new_toks.append(toks[i])
                        i += 1
                word_tokens[w] = tuple(new_toks)
                # Add the new pair counts for this word.
                for x, y in zip(new_toks, new_toks[1:]):
                    counts[(x, y)] += c
            if (step + 1) % 1000 == 0:
                print(f"  BPE merge {step + 1}/{n_merges} (vocab {len(vocab)})")

        tok = cls(vocab, merges)
        return tok

    def _encode_word(self, word):
        """Apply the learned merges to one pre-tokenized word."""
        toks = tuple(word)
        if len(toks) == 1:
            return list(toks)
        while len(toks) >= 2:
            # Find the lowest-rank pair present in this word.
            best = None
            best_rank = None
            for a, b in zip(toks, toks[1:]):
                rank = self.merge_ranks.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best = (a, b)
            if best is None:
                break
            a, b = best
            merged = a + b
            new_toks = []
            i = 0
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                    new_toks.append(merged)
                    i += 2
                else:
                    new_toks.append(toks[i])
                    i += 1
            toks = tuple(new_toks)
        return list(toks)

    def encode(self, text):
        ids = []
        for word in _BPE_PATTERN.findall(text):
            for tok in self._encode_word(word):
                ids.append(self.vocab.get(tok, self.unk_id))
        return ids

    def decode(self, ids):
        return "".join(self.itos.get(i, "") for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "type": "bpe",
                "vocab": self.vocab,
                "merges": [list(m) for m in self.merges],
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("type") != "bpe":
            raise ValueError(f"{path} is not a BPE tokenizer file")
        merges = [tuple(m) for m in data["merges"]]
        return cls(data["vocab"], merges)


class AminoAcidTokenizer:
    """Fixed 25-token tokenizer for protein sequences (FASTA).

    Vocabulary: the 20 standard amino acids plus <pad>, <bos>,
    <eos>, <sep>, <unk>. Non-standard codes (B, J, O, U, X, Z)
    encode as <unk>. Records in a FASTA file are separated by <eos>
    when building a training stream.
    """

    def __init__(self):
        tokens = SPECIAL_TOKENS + AMINO_ACIDS
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.itos = {i: t for t, i in self.vocab.items()}
        self.vocab_size = len(tokens)
        self.pad_id = self.vocab["<pad>"]
        self.bos_id = self.vocab["<bos>"]
        self.eos_id = self.vocab["<eos>"]
        self.sep_id = self.vocab["<sep>"]
        self.unk_id = self.vocab["<unk>"]

    def encode_sequence(self, sequence):
        """Encode one protein sequence (letters only, no header)."""
        return [self.vocab.get(ch, self.unk_id)
                for ch in sequence.upper().strip() if not ch.isspace()]

    def encode(self, text):
        # Plain-text encode is the same as sequence encode; FASTA
        # parsing lives in load_fasta below.
        return self.encode_sequence(text)

    def decode(self, ids):
        return "".join(self.itos.get(i, "") for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "amino_acid", "vocab": self.vocab}, f)

    @classmethod
    def load(cls, path):
        return cls()


def parse_fasta(path):
    """Yield (header, sequence) pairs from a FASTA file."""
    header = None
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def load_tokenizer(path):
    """Load whichever tokenizer type a saved JSON file holds."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("type") == "bpe":
        return BPETokenizer.load(path)
    if data.get("type") == "amino_acid":
        return AminoAcidTokenizer()
    raise ValueError(f"unknown tokenizer type in {path}")
