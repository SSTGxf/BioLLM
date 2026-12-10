# Architecture

BioLLM is one shared decoder-only transformer, driven by two
YAML configs. Sinclair and Yamanaka are the same architecture
with different vocabularies, data, and sizes.

## The transformer (`src/model.py`)

A minimal GPT-style model: token embeddings plus learned
position embeddings, stacked transformer blocks (causal
self-attention, MLP, layer norms), and a final head tied to the
token embedding. Written from scratch, about 150 lines, no
hidden dependency on another codebase.

| | Sinclair v0.1 | Yamanaka v0.1 |
|---|---|---|
| Layers | 10 | 6 |
| Heads | 10 | 4 |
| Embedding width | 640 | 256 |
| Context (block size) | 128 tokens | 128 tokens |
| Vocabulary | 8,000 (BPE) | 25 (amino acids) |
| Parameters | ~49M | ~2M |
| Dropout | 0.1 | 0.1 |

The config picks all of this. `build_model(config)` in
`src/model.py` builds either one from its YAML file. Nothing
about the architecture is hardcoded per model.

## The tokenizer (`src/tokenizer.py`)

One module, two vocabularies, chosen by config.

**BPE (Sinclair).** Byte-pair encoding learned from the training
corpus. Starts from single characters, then repeatedly merges
the most frequent adjacent pair, with incremental pair counts so
it runs in a few minutes in pure Python. Pre-tokenization is
GPT-2 style: words keep a leading space, numbers and punctuation
split off. Common biology words become single tokens. The
learned merges are saved as JSON next to the checkpoint, so
inference uses the exact same mapping as training.

**Amino acid (Yamanaka).** A fixed 25-token vocabulary: the 20
standard amino acids plus `<pad>`, `<bos>`, `<eos>`, `<sep>`,
`<unk>`. Non-standard codes (B, J, O, U, X, Z) map to `<unk>`.
Reads FASTA files directly, one protein per record, with `<eos>`
between records when building a training stream.

## Training (`src/train.py`)

One loop for both models: `python src/train.py --config
configs/sinclair.yaml`. AdamW, cosine learning rate decay with
a short warmup, cross-entropy loss, gradient clipping at 1.0,
95/5 train/validation split. Saves the best-validation
checkpoint, the final checkpoint, the tokenizer, a copy of the
config, and a JSONL training log, all in the config's
`output_dir`.

## Generation (`src/generate.py`)

`python src/generate.py --config configs/sinclair.yaml --qa
"What is DNA?"` loads the checkpoint and the tokenizer for that
config and samples tokens with temperature and top-k. `--mode
complete` uses the prompt as written; the default qa mode wraps
a raw question as `Q: <question>\nA:`, the format the model was
trained on. `--sequence` extends a partial amino acid sequence
for Yamanaka. `--interactive` asks questions in a loop. `--log`
records the exchange for the Phase 2 flywheel.

**UI contract.** The Gradio UI (`app.py`) runs generate.py as a
subprocess: `python src/generate.py --config
configs/sinclair.yaml --prompt "<user question>"` and takes
stdout as the chat reply. So stdout holds ONLY the generated
answer: the prompt echo is stripped, the model stops at the next
fake `Q:`, and all diagnostics go to stderr. If generate.py
breaks this contract, the chat shows load lines and markers as
if they were the answer.

## Evaluation (`src/evaluate.py`)

Multiple choice by likelihood: for each question, the model
scores each option as a continuation of `Q: <question>\nA:`,
and picks the highest scoring option. This is the standard way
to evaluate a small language model, and it gives a real number
instead of vibes. `--baseline` also scores a randomly
initialised model with the same architecture, so the README
table shows trained vs untrained honestly.

## Tool layer (`src/tools.py`)

Yamanaka's tools, Phase 3 step 1. PubMed, UniProt, GEO,
AlphaFold, ESMFold, local sequence analysis, a Boolean pathway
simulator, and the curated experiment outcomes. The command line
invokes the tools around the model; the model does not call
them by itself yet. See `docs/TOOLS.md`.

## Why this shape

- One codebase, two models, means a fix to the transformer
  helps both, and a new model is a new YAML file, not a new
  codebase.
- BPE for Sinclair because English text at character level
  wastes the context window on spelling. Amino acids for
  Yamanaka because protein sequences are already a 20-letter
  alphabet.
- Small on purpose. The point is a model you can actually train
  yourself on a normal PC and read end to end, not a black box.

## Limits, stated plainly

- **It is small.** 49M parameters is about 0.03% of a model like
  GPT-3. It will not reason, it will not reliably answer hard
  questions, and it will sometimes produce confident nonsense.
- **It is undertrained on CPU.** A model this size wants millions
  of training steps on a GPU. The CPU runs in this repo are
  hundreds of steps, which is enough to learn biology vocabulary
  and the shape of the text, not enough for deep knowledge.
- **It memorizes short answers.** The Q and A pairs are repeated
  in training, so the model can reproduce them. That is by design
  for a learning tool, but it is memorization, not understanding.
- **It has no retrieval.** Everything it says comes from its
  weights. It cannot look things up, and it will not tell you when
  it is guessing. That is what the Yamanaka tool layer is for,
  and it is why the UI says so.
