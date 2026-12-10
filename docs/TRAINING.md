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
