# Training guide

This guide covers training BioLLM yourself, what the runs look
like, and what the numbers mean.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build the corpus (uses the sources in data/)
python data/build_corpus.py

# Train Sinclair v0.1 (~50M parameters, CPU)
python src/train.py --config configs/sinclair.yaml

# Generate text
python src/generate.py --config configs/sinclair.yaml --qa "What is a senescent cell?"
python src/generate.py --config configs/sinclair.yaml --prompt "Photosynthesis is" --mode complete --tokens 200
```

## What the training run does

1. Builds or loads the tokenizer for the config (BPE trained
   from the corpus for Sinclair, fixed amino acid vocab for
   Yamanaka).
2. Encodes the data into one long token array and splits it
   95% train / 5% validation.
3. Trains with AdamW and cosine learning rate decay.
4. Evaluates validation loss every 100 steps.
5. Saves the best checkpoint to `<output_dir>/checkpoint.pt`
   (model weights, config, validation loss, step number), the
   final checkpoint to `final.pt`, the tokenizer to
   `tokenizer.json`, and a copy of the config to `config.yaml`.

A log is written to `<output_dir>/train_log.jsonl`, one line per
25 steps plus validation entries.

## Options

Training is driven by the YAML config, not by command line
flags. The only override is `--steps`. Everything else lives in
`configs/sinclair.yaml` or `configs/yamanaka.yaml`:

| Setting | Sinclair v0.1 | Yamanaka v0.1 |
|---|---|---|
| Steps | 500 | 800 |
| Batch size | 8 | 16 |
| Block size | 128 | 128 |
| Layers / heads / embedding | 10 / 10 / 640 | 6 / 4 / 256 |
| Dropout | 0.1 | 0.1 |
| Learning rate | 3e-4 to 3e-5 | 1e-3 to 1e-4 |
| Warmup steps | 50 | 50 |
| Eval every | 100 | 200 |
| Seed | 42 | 42 |

For a quick smoke test that finishes in about a minute:

```bash
python src/train.py --config configs/sinclair.yaml --steps 20
```

## How long does it take?

On a 4-core CPU, the 50M Sinclair model runs about 11 to 13
seconds per step at batch 8, context 128. That means:

| Steps | Time (approx) | Tokens seen |
|---|---|---|
| 100 | ~20 min | ~100K |
| 500 | ~90 min | ~500K |
| 2,000 | ~6 hours | ~2M |
| 10,000 | ~30 hours | ~10M |

The corpus is about 1M BPE tokens, so one full pass (one epoch)
is about 1,000 steps at this batch size. A CPU run of 500 steps
sees about half an epoch. That is the honest limit of CPU
training for a model this size.

## What to train on a GPU

If you have a GPU, the same code runs much faster. Useful targets:

- **1 to 3 epochs** (1,000 to 3,000 steps) at the default size
  for a model that writes coherent biology paragraphs.
- **Larger batch** (32 or 64) for more stable gradients.
- **Longer context** (256 or 512) so the model can hold a full
  answer in view.

Nothing in the code is CPU-specific; move the model to CUDA and
it just runs.

## Reading the loss

Loss is cross-entropy in nats, per token. For the BPE
vocabulary of 8,000 tokens, random guessing gives about
`ln(8000) = 8.99`. Lower is better:

| Loss | What it means |
|---|---|
| ~9.0 | Random. The model knows nothing. |
| ~7.0 | It has learned common tokens and word shapes. |
| ~5.0 | It uses biology vocabulary and real words. |
| ~3.0 | Sentences start to read correctly. |
| < 2.0 | It is memorizing the corpus. |

Do not chase a very low loss on this corpus. Below about 2.0
the model is mostly memorizing the repeated Q and A pairs,
which is fine for a learning tool but is not general knowledge.

## Run history

### Run 0 — 50M char-level model, 150 steps, CPU (Dec 10, 2026, superseded)

- Config: 10 layers, 10 heads, 640 embedding, block 128, batch
  8, character-level tokenizer (113 chars).
- Stopped at step 150 (train loss 2.63, val loss 2.81 at step
  100) when the architecture changed to the dual-model BPE
  design. The checkpoint was deleted; the log is kept in the
  project history. It proved the training loop end to end.

### Run 1 — Sinclair v0.1, 50M model, 500 steps, CPU (Dec 10, 2026)

- Config: `configs/sinclair.yaml`. BPE tokenizer (8,000
  tokens), 10 layers, 10 heads, 640 embedding, block 128,
  batch 8, dropout 0.1, cosine LR 3e-4 to 3e-5.
- Corpus: 3,358,964 chars (OpenStax 3.0M sampled, longevity
  notes 6x, 161 Q and A pairs 8x), about 1M BPE tokens.
- Progress: step 25 loss 7.71, step 50 loss 7.26, step 100
  val loss 6.18. Random is 8.99.
- Result: see `examples/samples.md` for the samples, the final
  loss, and the benchmark numbers in
  `data/benchmark/results_sinclair_v0.1.md`.


## Run history

### Sinclair v0.1 (Dec 10, 2026, PC CPU)

500 steps. Final train loss 6.1973, best validation loss 5.1262.
Benchmark: trained 22.5% (9/40), untrained baseline 22.5% (9/40).
Training did not improve benchmark accuracy over baseline. Sample
generations were incoherent. The validation loss was not
independent (same tail-split flaw as v0.2, see below), but at 500
steps the model had not memorized anything, so the flaw did not
show in the number.

### Sinclair v0.2 (Dec 10, 2026, Colab T4, 10,000 steps, ~23 min)

Final train loss 1.9171. Benchmark: trained 77.5% (31/40),
untrained baseline 27.5% (11/40), chance 25%. Gate was 45%
(18/40), so the score clears it by 13 questions. Longevity
18/20 (90%), general biology 13/20. Missed Q1, Q6, Q7, Q9, Q10,
Q11, Q17, Q24, Q32. Sample answers were coherent and factually
sensible.

Two flaws, both found after the run, so read the 77.5% with care:

1. Validation loss is meaningless. Reported best validation loss
   0.1046 (step 9000) is not a real generalization number. The
   validation set was the last 5% of the token stream, and the
   corpus ends with the Q and A pairs repeated 16 times, so the
   entire validation set was Q and A text the model had already
   seen 11 or more times in training. After 10,000 steps it had
   memorized those pairs. The loss math was consistent (same
   cross-entropy, eval only turns dropout off); the data was the
   problem.
2. Benchmark contamination. 27 of the 40 benchmark questions
   appeared verbatim in the training Q and A pairs (repeated 16x).
   The score therefore measures a mix of learning and recall.
   The clean check: on the 13 questions that never appeared in
   training, the model scored 11/13 (84.6%), which is genuine
   evidence of learning beyond the pairs. On the 27 it was
   trained on, it scored 20/27 (74%), so it did not just parrot
   them either.

Checkpoint: preserved in Google Drive at
BioLLM_checkpoints/sinclair-v0.2/ (checkpoint.pt, final.pt,
config.yaml, tokenizer.json, train.log, train_log.jsonl). The
benchmark results files are in data/benchmark/ in the repo.
The checkpoint is not on GitHub (about 208 MB).

### Sinclair v0.3 (method fix, not a new benchmark)

Same architecture, same 10,000 steps, same benchmark and same
45% gate. What changes is the method: source-level train/val
split before repetition and tokenization, benchmark questions
and answers removed from the training pairs (facts kept,
wording changed), longevity notes shipped in the repo, the
build failing on any missing source, and training loss,
independent validation loss, benchmark accuracy, and
generalization (per-topic and clean-subset scores) recorded
separately. See configs/sinclair-v0.3.yaml and
data/split_manifest.json.
