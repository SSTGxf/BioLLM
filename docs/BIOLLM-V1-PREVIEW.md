# BioLLM V1 preview — RX 5700 XT training

This is a **development preview**, not a released or trained V1 model. The native
adapter executes BioCompute's existing full GPT forward/backward/AdamW Vulkan
runtime, not just its linear compatibility bridge. It never silently selects
CPU or CUDA. On Radeon RX 5700-class Navi 10 it selects the matching adapter;
other devices require an explicit index and explicit permission.

## Windows quick start (existing BioCompute installation)

Python 3.11+, Git, the AMD Vulkan driver, and a BioCompute checkout with its
matching compiled executable/shaders. To compile locally, use the Vulkan SDK
(with glslc), CMake >= 3.24 and a C++17 compiler (e.g. Visual Studio Build Tools).
Keep the source checkout and compiled binaries at the same revision.

Supported source revisions:
- BioCompute 0.9.6 / Apex V2.2: [stable main commit](https://github.com/SSTGxf/BioCompute-RDNA/commit/e540717df0deeca8be61974f9420f710b9daeacd).
- BioCompute 0.9.7.1 / Apex V3.1: [experimental branch commit](https://github.com/SSTGxf/BioCompute-RDNA/commit/2c641a1f40bd9e10b5a096b8ef1c9cd161480d92).

In PowerShell, from the BioLLM preview checkout (adjust the source path):

```powershell
.\train-rdna.ps1 -BioComputeRoot C:\BioCompute-RDNA -BuildDir C:\BioCompute-RDNA\build -FetchCorpus -Steps 100
```

Use `-Build` if the native runtime is not already compiled. The launcher lists
Vulkan adapters, obtains the E002 data only when requested, creates a new
prepared run, then executes the first 100 optimizer steps of a **10,000-step
fixed schedule**. It does not overclock or change drivers. If local PowerShell
policy blocks scripts, use the manual commands below rather than changing
system policy. Close competing VRAM-heavy apps; the default allocation cap
is 5120 MiB, not a guarantee of peak hardware consumption.

The public Git checkout does not contain the generated v0.4/E002 corpora or a
trained v0.4 checkpoint. Existing local E002 files can be reused; otherwise the
project's open-source data pipeline needs an internet connection and may take
time. A fresh fetch may differ in size, version, and coverage from the old
snapshot. Review the saved source/license manifest; a successful download is
not a license ruling or proof of independent semantic evaluation.

## Manual commands

```powershell
python -m pip install -r requirements-rdna.txt
$env:BIOCOMPUTE_ROOT = "C:\BioCompute-RDNA"
$env:BIOCOMPUTE_BUILD = "C:\BioCompute-RDNA\build"
python src/train_rdna.py info
# If E002 corpus files are absent:
python data/fetch_open_sources.py
python data/build_corpus.py --textbook data/open-sources-raw.txt --textbook-name open-sources --target-chars 5000000 --out-suffix _e002 --mechanisms
# Fresh preparation; never overwrite an existing prepared run.
python src/train_rdna.py prepare --config configs/sinclair-v0.5.yaml --run rdna-runs/sinclair-v05
python src/train.py --backend rdna train --run rdna-runs/sinclair-v05 --steps 100
```

Each run has an immutable config, tokenizer, little-endian uint32 data splits,
source hashes and audit results. The tokenizer is learned on train only by
default. The split guard rejects identical/contained texts, long exact val
paragraphs and literal sealed v0.4 prompts. This is an exact-text check,
not proof of license, source-level independence or semantic decontamination.

BioCompute has a fixed native seed (42). Default microbatch 2 × gradient
accumulation 4 preserves the configuration's effective 8 x 128 = 1024
tokens/optimizer step. Changing the microbatch changes numerical execution
and requires a new training lineage. If allocation fails, use a new
attempt with microbatch 1 instead of assuming training succeeded.

### Profiles and evidence

| Profile | Description |
|---|---|
| reference | Native FP32 reference path |
| fp32 (default) | Apex V2.2 fast/deep FP32, fused QKV |
| mixed | Experimental packed FP16 inputs, FP32 accumulation, dynamic loss scale/fallback |
| v31-fp32 | Opt-in V3.1 FP32; requires 0.9.7.1 |
| v31-mixed | Opt-in V3.1 mixed, FP32 accumulation; requires 0.9.7.1 |

Native half accumulation and cooperative matrix are deliberately not enabled
on Navi 10. A precision fallback is logged, not misrepresented as sustained
FP16. The backend limits width to 640, layers to 10, context to 128 and
vocab to 8000. Driver memory/thermal stability and speed must be measured on
the physical card. A non-5700 adapter is rejected unless a test operator
explicitly specifies both its index and `--allow-other-device`.

A successful attempt contains `checkpoint.bin`, `train.log`,
`attempt.json`, and `summary.json` (step losses, LR, throughput, final
validation loss, actual selected adapter and precision events). Four sampled
native validation batches are not a full validation sweep. Native
checkpoints hold weights and AdamW state; periodic saves default to every
250 steps (adjust `--interval`).

### Continue after 100 steps

Use the exact checkpoint path printed in the summary, for example:

```powershell
python src/train_rdna.py train --run rdna-runs/sinclair-v05 --steps 10000 --resume rdna-runs/sinclair-v05/attempt-EXAMPLE/checkpoint.bin
```

Resume must keep identical backend binaries, shaders, adapter, token data,
and optimizer/profile/schedule settings. It writes a new attempt; the old
checkpoint is preserved. To request a graceful stop from another terminal,
create an empty file named `stop` in the active attempt directory. Native
training checks it after steps. A forced kill may lose work since the last
periodic checkpoint. An unsuccessful process never updates the latest pointer.

A trusted existing PyTorch checkpoint can warm-start a **fresh** native run:
prepare with its adjacent `tokenizer.json` (operator-supplied provenance),
then pass `--initial-pt path/to/checkpoint.pt`. Shape, tokenizer digest
and finite values are checked. PyTorch optimizer state is not imported.

### Chat and benchmark

```powershell
python src/train_rdna.py generate --run rdna-runs/sinclair-v05 --prompt "Q: What is a cell? A:" --tokens 32
# Optional export for existing CPU PyTorch evaluation (install torch + numpy first).
python src/train_rdna.py export --run rdna-runs/sinclair-v05
python src/evaluate.py --config rdna-runs/sinclair-v05/config.yaml --benchmark data/benchmark/biology_qa_benchmark_v04.json --baseline --out results_sinclair_v05_native
```

Export writes inference-compatible weights, not a PyTorch optimizer resume.
The 45% (18/40) gate remains a target, not a measured score. Do not tune
repeatedly against the sealed benchmark. Compare the v0.4 control and v0.5
mechanism experiment on matched data snapshots, effective batch, token
exposure, and validation protocol. Larger capacity alone does not establish
better answers.

For existing Gradio UI, install the usual requirements, set `BIOLLM_NATIVE_RUN`
to the prepared run path plus the BioCompute environment variables above,
then run `python app.py`. Native generation uses greedy decoding and may be
repetitive. The existing PyTorch and Yamanaka workflows remain available.

## Larger Sinclair

`configs/sinclair-150m.yaml` defines an approximately 146.8M parameter
transformer (11 layers, 16 heads, width 1024, context 128, vocab 8000).
It is a PyTorch experiment, not compatible with current native Vulkan limits.
Use after preparing the E002 split:

```powershell
python src/train.py --config configs/sinclair-150m.yaml
```

This runs on the existing PyTorch CUDA/CPU path, **not** the 5700 XT Vulkan
backend. No larger-model training results are claimed. It uses smaller batch
and different LR than v0.5; treat it as a distinct experiment.

## Yamanaka numerical research bridge

The protein sequence model and observational state/cohort engine are unchanged.
A new bounded, analytically solved, two-state synthetic teaching model
demonstrates state-transition dynamics. It is not an empirical model of cells,
aging, proteins, drug response or interventions; rates and time are dimensionless.

```powershell
python src/yamanaka_simulation.py
python src/research_bridge.py --question "What does equilibrium mean?"
python src/research_bridge.py --question "What does equilibrium mean?" --run rdna-runs/sinclair-v05 --biocompute $env:BIOCOMPUTE_ROOT --build $env:BIOCOMPUTE_BUILD
```

The bridge keeps exact numerical output separate from optional, unverified
Sinclair narrative. Explicit JSON scenario fields: fraction_a, a_to_b,
b_to_a, duration, samples. No free-text extraction, biological intervention
recommendation or fabricated experimental outcomes.

## Trinity Network

Generate a review-only fixed local job profile snippet on each worker:

```powershell
python src/trinity_jobs.py
# On the Ryzen RX 5700 XT host only, after run preparation:
python src/trinity_jobs.py --run rdna-runs/sinclair-v05 --biocompute $env:BIOCOMPUTE_ROOT --build $env:BIOCOMPUTE_BUILD --steps 100
```

Review the generated `profiles` object and merge only approved entries into
that worker's locally controlled Trinity configuration, preserving all existing
credentials/configuration. Restart that worker, confirm the profile in its
heartbeat, and submit through the authenticated Trinity dashboard or CLI:
`yamanaka_demo` on a CPU worker, `sinclair_rdna` on the RX 5700 XT worker.
No remote configuration mutation is performed by BioLLM. Trinity v0.2.1
limits jobs to 3600 seconds and cancellation kills processes, so use shorter
training stages and periodic checkpoints. This is independent job distribution,
not synchronous gradient sharing or combined VRAM. The GTX 570 is not required
to train Sinclair; it can run CPU-side research/benchmark jobs.

## Validation

```powershell
python -m unittest discover -s tests -p test_v1_preview.py -v
python -m unittest discover -s tests -p "test_yamanaka_state_v2*.py" -v
# With a matching native build:
python tests/native_vulkan_smoke.py --biocompute $env:BIOCOMPUTE_ROOT --build $env:BIOCOMPUTE_BUILD --device 0
```

CI adds a software-Vulkan tiny model integration smoke against both pinned
BioCompute revisions. Software execution verifies plumbing, not the RX 5700
XT's performance. No full-size real-corpus training, real cohort training,
physical GPU test, or connected Trinity test has been run in this change.
