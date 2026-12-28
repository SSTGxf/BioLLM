# BioLLM Studio Unified RC1

**Open BioLLM-Studio.exe for the purple training dashboard.** Studio opens BioCompute · Training with 54M, v31-fp32 and automatic adapter selection. Switching to 147M selects cortex-fp32. Sinclair and Yamanaka remain separate tabs. Keep the bundled runtime with Studio in its own folder.

[Windows setup and model guide](docs/UNIFIED-RC1.md) · [Builds and validation](https://github.com/SSTGxf/BioLLM/actions?query=branch%3Astudio-unified-rc1)

This candidate combines Cortex training, the portable Windows runtime and Sinclair inference. Download the **BioLLM-Studio-Unified-RC1** artifact from a successful build. Extract the inner ZIP before running Studio. Previous release tags remain unchanged.

<p align="center">
  <img src="https://img.shields.io/badge/FIELD-Biology-17b8a6?style=for-the-badge" alt="FIELD Biology" />
  <img src="https://img.shields.io/badge/MODELS-2-64748b?style=for-the-badge" alt="MODELS 2" />
  <img src="https://img.shields.io/badge/QA-Sinclair-2563eb?style=for-the-badge" alt="QA Sinclair" />
  <img src="https://img.shields.io/badge/PROTEINS-Yamanaka-22c55e?style=for-the-badge" alt="PROTEINS Yamanaka" />
</p>

Two small transformer language models trained from scratch on
biology, built to learn from. **Sinclair** studies biology and
answers questions. **Yamanaka** works on protein sequences and
research. One shared codebase, two configs, two vocabularies.

BioLLM is a biological intelligence platform, not just an
educational LLM. **Sinclair is built to understand life.
Yamanaka is built to investigate how we could change it.**

This is a real "build your own LLM" project: the models, the
tokenizers, the training loop, and the data pipelines are all in
this repo, written from scratch in PyTorch. There is no imported
model. Everything they know comes from the data in `data/`.

**BIOLOGY, UNDERSTOOD.** That is the tagline, and the honest
version of it is: a small model that answers introductory
biology cleanly, says what it does not know, and gets better
every time a user corrects it.

## Original Cortex RC1 background

Windows Studio and experimental native 147M Cortex backend. See [Cortex setup and validation](docs/CORTEX-RC1.md). Physical RX 5700 XT validation is pending.

## BioLLM V1 development preview — AMD native training

Sinclair v0.5 now has an opt-in native Vulkan training workflow using
BioCompute-RDNA v0.9.6 or experimental Apex V3.1 v0.9.7.1. The preview
includes RX 5700-class adapter selection, train-only tokenization, fixed
schedule checkpoint/resume, inference and weight export, a separate ~147M
PyTorch architecture configuration, a synthetic Yamanaka numerical teaching
model, a simulation-backed Sinclair research bridge and local Trinity
job-profile generation. These are code capabilities, not trained-model
results or physical GPU validation.

See [Windows RX 5700 XT quick start and validation gates](docs/BIOLLM-V1-PREVIEW.md).

## The two models

| | Sinclair | Yamanaka |
|---|---|---|
| Job | Studying and learning | Deep research |
| Input | English text | Amino acid sequences (FASTA) |
| Tokenizer | BPE, 8,000 tokens | Fixed amino acid vocab, 25 tokens |
| Config | `configs/sinclair.yaml` | `configs/yamanaka.yaml` |
| Status | **v0.1, shipping first** | Phase 3, after Sinclair |

**Sinclair v0.1** does ONE job: answer introductory biology and
longevity concepts cleanly, without hallucinating. Accuracy over
breadth. It is a ~50M parameter decoder-only transformer trained
on 3.36M characters of biology text.

**Yamanaka** is the research model. It works on amino acid
sequences to learn real protein sequence patterns, like a protein
transformer, and it reasons with a tool layer that queries real
biological databases instead of guessing. It is not just a text
model, and it is not a magic simulator either: a text-only
decoder cannot reliably simulate cellular pathways or predict
experimental outcomes on its own. Yamanaka generates hypotheses,
suggests experiments, and reasons about sequences and outcomes
alongside external tools. See `docs/TOOLS.md` and the roadmap
below.

## What it is NOT

- **Not GPT-level.** 50M parameters is about 0.03% of GPT-3. It
  will not reason, it will not reliably answer hard questions,
  and it will sometimes produce confident nonsense.
- **Not a wrapper.** The local models do not call another model
  or API. They are trained from scratch, which is why they are
  small. (The Gradio UI has an optional OpenAI fallback if you
  set `OPENAI_API_KEY`, and it says so honestly when no model is
  connected.)
- **Not a medical tool.** Do not use its answers for health
  decisions. It is a learning project. Verify anything important
  against a real source.
- **Not a simulator.** Yamanaka's pathway simulator is a Boolean
  teaching model, not a kinetic simulation, and its sequence
  model does not predict experimental outcomes. The tool layer
  grounds answers in real data; it does not replace experiments.

## Yamanaka State v0.2.3 — scientific integrity

Adds a separate development-cohort diagnostic engine for age/batch
confounding, leave-batch-out validation, matched metadata-only and
gene-expression baselines, train-only adjustment, region and disease
sensitivity, and descriptive batch-resampled uncertainty. It requires
a reviewed donor metadata sidecar and a fingerprint-bound audit.

```bash
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
python src/yamanaka_state_v23.py --help
```

See [v0.2.3 scientific integrity protocol](docs/YAMANAKA-STATE-V23.md)
before fitting the real development cohort. No real biological results
are claimed yet; independent validation is still required.

## Yamanaka State v0.2.2 — real-data training readiness

Adds the published cohort registry, live Zenodo file inventory, checksum
verified acquisition, aggregate cohort inspection, and a guarded training
entrypoint. Real biological data must be acquired and audited before
training; the actual RDS has not yet been validated.

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
python src/yamanaka_state_v22.py inventory
```

See [v0.2.2 training readiness protocol](docs/YAMANAKA-STATE-V22.md).
The new training entrypoint requires readiness and a synthetic smoke gate.
Data and run artifacts under yamanaka-local are excluded from Git.

## Yamanaka State v0.2.1 — research extensions

Adds a Seurat RDS adapter, locked-feature multi-cohort harmonization,
reference-style clock benchmarking, a cohort-gated small neural model,
an observational evidence graph, measured CpG beta-value input, and a
separate longitudinal endpoint forecasting baseline. These are research
interfaces, not validated biological simulation or clinical predictions.

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
python src/yamanaka_state_v21.py --help
```

See [v0.2.1 data and benchmark protocol](docs/YAMANAKA-STATE-V21.md).
Real dataset compatibility, actual published-clock replication, and
biological validation remain pending.

## Yamanaka State v0.2 — research engine

The upgraded observational engine compares ridge, ElasticNet, a median
baseline, and (when donor counts permit) nonlinear boosting. It enforces
donor/study isolation, training-fold-only feature selection, provenance
attestations, negative controls, uncertainty reporting and checkpoint
verification. It does not claim rejuvenation or clinical prediction.

```bash
python -m pip install -r requirements-yamanaka.txt
python -m unittest discover -s tests -p test_yamanaka_state_v2.py -v
python src/yamanaka_state_v2.py smoke
```

See [v0.2 research and validation protocol](docs/YAMANAKA-STATE-V2.md).
Real data training requires a reviewed, fingerprint-bound dataset audit.
No real biological performance has been established yet.

## Yamanaka State v0.1 — brain aging research

The first observational cellular-state model is implemented separately
from the protein sequence transformer. It trains cell-type-specific
age-estimation models on adult donor-level gene expression, compares
neuronal and glial patterns, and evaluates on disjoint donors or a
held-out study. It is a research baseline, not a rejuvenation or
clinical prediction engine.

```bash
python src/yamanaka_state.py smoke
```

See [the Yamanaka State research plan](docs/YAMANAKA-STATE.md) for
the input format, data preparation, limitations and validation gates.
No real-data performance is claimed yet.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Ask Sinclair a question (uses the trained checkpoint)
python src/generate.py --config configs/sinclair.yaml --qa "What is a senescent cell?"

# Complete a prompt
python src/generate.py --config configs/sinclair.yaml --prompt "Photosynthesis is" --mode complete --tokens 200

# Interactive Q and A
python src/generate.py --config configs/sinclair.yaml --interactive
```

## Web UI

```bash
python app.py
```

Then open http://127.0.0.1:7860. Dark purple design, chat with
Sinclair, a Research Focus selector that actually changes what
the model is asked, four action buttons (Quick Facts, Learn
More, Get Insights, Explore Ideas), and a Yamanaka Research
view (Beta). On Windows, double-click `start-windows.bat`, or
follow `README-WINDOWS.txt`.

The UI prefers the local model: it runs `src/generate.py` as a
subprocess and takes its stdout as the answer. If the local
model files are missing, it falls back to the OpenAI API when
`OPENAI_API_KEY` is set, and honestly says no model is connected
when neither is available. It will not invent answers.

## Benchmark: Sinclair v0.1

A curated 40-question multiple choice benchmark (20 general
biology, 20 longevity), in
`data/benchmark/biology_qa_benchmark.json`. The model is scored
by which option it finds most likely, not by free generation.
Run it with:

```bash
python src/evaluate.py --config configs/sinclair.yaml --baseline
```

<!-- BENCHMARK_TABLE_START -->
| Model | Accuracy | Baseline (untrained) |
|---|---|---|
| Sinclair v0.1 | 22.5% (9/40) | 22.5% (9/40) |
| Sinclair v0.2 | 77.5% (31/40) | 27.5% (11/40) |

Chance is 25%. v0.1 proves the pipeline works end to end, but training did not improve benchmark accuracy over the untrained baseline. Sinclair v0.2 scored 77.5% (31/40) against a 27.5% (11/40) baseline, clearing the 45% (18/40) ship gate by 13 questions. Read the number with care: 27 of the 40 benchmark questions appeared verbatim in the v0.2 training Q and A pairs, and the v0.2 validation loss was not independent, see docs/TRAINING.md. On the 13 questions that never appeared in training, v0.2 scored 11/13. v0.3 fixes the method with a clean split and decontaminated training pairs. Full results in
`data/benchmark/results_sinclair_v0.2.md`.
<!-- BENCHMARK_TABLE_END -->

The benchmark includes trap questions for the known failure
modes: OSK vs OSKM, UBX0101 vs UBX1325, ER-100 vs SL-100. Those
are the exact confusions Phase 2 is built to fix.

## Project layout

```
BioLLM/
  README.md                  this file
  LICENSE                    GPL-3.0
  requirements.txt           torch, numpy, pyyaml, gradio, openai
  app.py                     Gradio web UI (purple design)
  start-windows.bat          Windows one-click start
  README-WINDOWS.txt         Windows quick start
  assets/
    logo.png                 official BioLLM logo (Neon Orbit, 1536x1024)
    biollm-logo.svg          logo used by the web UI
  configs/
    sinclair.yaml            Sinclair: BPE text, learning model
    yamanaka.yaml            Yamanaka: amino acid sequences, research model
  data/
    corpus.txt               Sinclair training corpus (~3.4 MB)
    qa_pairs.txt             161 hand-written Q and A pairs
    build_corpus.py          builds corpus.txt from the sources
    benchmark/               40-question Q and A benchmark and results
    corrections/             user corrections, become v0.2 training pairs
    yamanaka/                UniProt, PDB, KEGG, Reactome, experiment outcomes
    build_yamanaka.py        pulls the Yamanaka data sources
    README.md                every source, license, and coverage
  src/
    model.py                 shared decoder-only transformer
    tokenizer.py             unified tokenizer: BPE text + amino acid FASTA
    train.py                 training loop, driven by --config
    generate.py              text completion, Q and A, sequence extension
    evaluate.py              benchmark runner (trained vs untrained)
    feedback.py              corrections -> v0.2 training pairs
    tools.py                 Yamanaka tool layer (PubMed, UniProt, GEO, ...)
    package_hf.py            builds the Hugging Face package
  model/
    sinclair-v0.1/           Sinclair checkpoint, tokenizer, training log
    yamanaka-v0.1/           Yamanaka checkpoint (Phase 3)
  docs/
    ARCHITECTURE.md          how the models work
    DATA.md                  how the data is shaped
    TRAINING.md              how to train, run history, reading the loss
    FLYWHEEL.md              Phase 2: mistakes -> training pairs
    TOOLS.md                 Phase 3: the Yamanaka tool layer
    YM-001.md                Phase 4: ER-100 predictive validation
  examples/
    samples.md               real sample prompts and outputs
    prompts.txt              prompts to try
```

## How it works

Both models predict the next token given the tokens before it.
Training shows them millions of tokens and adjusts the weights
to make the real next token more likely. After training,
generation feeds a prompt in and samples tokens one at a time.

- **Sinclair tokenizer:** BPE learned from the corpus, 8,000
  tokens. Common biology words like "mitochondria" become
  single tokens instead of 12 characters.
- **Yamanaka tokenizer:** fixed 25-token vocabulary, the 20
  standard amino acids plus 5 special tokens. Reads FASTA
  directly.
- **Architecture:** one shared decoder-only transformer.
  Sinclair: 10 layers, 10 heads, 640 wide, 128 tokens of
  context, dropout 0.1, output head tied to the input embedding.
  Yamanaka: 6 layers, 4 heads, 256 wide. See
  `docs/ARCHITECTURE.md`.
- **Training:** AdamW, cosine learning rate decay, cross-entropy
  loss, 95/5 train/validation split. One command per model:
  `python src/train.py --config configs/sinclair.yaml`.
  See `docs/TRAINING.md`.

## Data

| Source | Characters | License |
|---|---|---|
| OpenStax Biology 2e (sampled across all 47 chapters) | 3,000,094 | CC BY 4.0 |
| Longevity biology notes (Seth's own writing, 6x) | 96,870 | GPL-3.0 |
| Q and A pairs (161 pairs, 8x) | 261,968 | GPL-3.0 |
| **Total (Sinclair corpus)** | **3,358,964** | |

Yamanaka data is separate: 15 reprogramming-factor proteins
plus 300 reviewed human proteins from UniProt, PDB structures,
KEGG and Reactome pathway data, and 20 curated experiment
outcomes. Full details are in `data/README.md`. To rebuild:

```bash
python data/build_corpus.py      # Sinclair corpus
python data/build_yamanaka.py    # Yamanaka data (needs the network)
```

## Training your own

```bash
# Sinclair v0.1 (~50M params, ~90 min per 500 steps on CPU)
python src/train.py --config configs/sinclair.yaml

# Quick smoke test (finishes in about a minute)
python src/train.py --config configs/sinclair.yaml --steps 20

# Yamanaka (Phase 3, small model, fast)
python src/train.py --config configs/yamanaka.yaml
```

See `docs/TRAINING.md` for time estimates, how to read the
loss, and the run history.

## Results

Real sample outputs, unedited, are in `examples/samples.md`.

### Sinclair v0.1 — 50M model, 500 steps, CPU (Dec 10, 2026)

- Final training loss and best validation loss: see
  `model/sinclair-v0.1/train_log.jsonl` and
  `examples/samples.md`.
- What it can do: complete biology sentences, use biology
  vocabulary correctly, answer short questions in the `Q: / A:`
  format it was trained on, especially the repeated Q and A pairs.
- What it cannot do yet: hold a long answer together, answer
  questions it has not seen, or reason. Longer outputs drift.
- The honest summary: 500 steps is a fraction of one epoch on
  this corpus. The model learned the shape of biology text. Give
  it a GPU and a few thousand steps and it gets much better.

## The trained checkpoint and Hugging Face

`model/sinclair-v0.1/checkpoint.pt` is the best-validation-loss
checkpoint (49M parameters, about 200 MB in fp32). It is **not**
in this repo because GitHub rejects files over 100 MB. To use it,
train it yourself with the command above, or download it from
Hugging Face:

```bash
python src/package_hf.py --config configs/sinclair.yaml
# then upload model/sinclair-v0.1/hf/ to Hugging Face,
# or: python src/package_hf.py --config configs/sinclair.yaml --upload
```

The tokenizer (`model/sinclair-v0.1/tokenizer.json`) is small and
is included in the repo, so inference works as soon as you have
weights.

## Roadmap

**Phase 1: Ship Sinclair v0.1 first.** Tight scope, one clear
job, Hugging Face weights, a one-command CLI and the Gradio UI,
and a benchmark that proves what it can do against its untrained
baseline. This is where the project is now.

**Phase 2: Data flywheel from real usage.** The UI logs where
Sinclair stumbles (mixing up UBX0101 vs UBX1325, OSK vs OSKM),
and every bad answer becomes a curated Q and A pair for v0.2.
See `docs/FLYWHEEL.md` and `src/feedback.py`. Reliability goes
up without massive compute.

**Phase 3: Bridge into Yamanaka pragmatically.** Tool-augmented
reasoning first: Yamanaka queries PubMed, UniProt and GEO, and
runs Python pathway simulations, so users get grounded,
verifiable outputs right away (`src/tools.py`, `docs/TOOLS.md`).
Sequence and epigenomic modeling second: the amino acid model
trained on UniProt, PDB, KEGG and Reactome data. BioNeMo models
(Geneformer, ESM-2, Evo 2) are competitive references and
benchmarks, not weights used inside Yamanaka. Yamanaka trains
its own models from scratch.

**Phase 4: YM-001, ER-100 retrospective predictive validation.**
Yamanaka independently models the mechanism behind ER-100 and
predicts its therapeutic effects against withheld reference
results. See `docs/YM-001.md`.

## What to learn from this

- **How tokenization works:** open `src/tokenizer.py`. BPE and
  amino acid tokenizers in one module.
- **How attention works:** open `src/model.py`, the transformer
  is about 150 lines.
- **How training works:** open `src/train.py`, the loop is plain
  AdamW and cross-entropy, driven by a YAML config.
- **How data shapes a model:** change `data/qa_pairs.txt`,
  rebuild, retrain, and watch the outputs change. The model is
  only as good as its data.
- **How evaluation works:** open `src/evaluate.py`. A small
  model is measured by likelihood on multiple choice, not by
  vibes.

## License

GPL-3.0. The OpenStax text is CC BY 4.0 with attribution in
`data/README.md`. Everything else in this repo is original work
under GPL-3.0, which means anyone who shares a modified version
has to share their changes too, nothing goes private.
