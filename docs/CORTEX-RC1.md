# Cortex RC1 — installation and release gates

The branch preserves the V1 preview and the 54M workflow. Cortex is opt-in, experimental, and untrained.

## Windows setup

Clone BioLLM and the pinned BioCompute source into separate folders (the commands assume Git, CMake 3.24+, Visual Studio C++ Build Tools, Python 3.11+ and Vulkan SDK including glslc):

```powershell
git clone -b cortex-rc1 https://github.com/SSTGxf/BioLLM.git
git clone https://github.com/SSTGxf/BioCompute-RDNA.git
cd BioCompute-RDNA
git checkout --detach 2c641a1f40bd9e10b5a096b8ef1c9cd161480d92
cd ../BioLLM
python backend/apply_cortex.py ../BioCompute-RDNA
cmake -S ../BioCompute-RDNA -B ../BioCompute-RDNA/build
cmake --build ../BioCompute-RDNA/build --config Release --parallel 4
python -m pip install -r requirements-rdna.txt
python studio.py
```

Use a clean separate checkout; this does not modify the external repository. The patch rejects other revisions. Build matching patched shaders and executable. The EXE can be launched instead of the final two Python commands, once the gated prerelease is published. It runs in console mode so the same executable can act as a subprocess worker; the visible application is Tkinter. It does not include BioCompute binaries: select its source/build in Studio. No system-wide drivers or execution policy changes are performed.

Select 54M or 147M, separate text corpora, and an unused run directory, then prepare the dataset. For 147M choose a Cortex profile, microbatch 1, budget 5120 MiB, 1–100 steps initially. Detect the GPU first. Pause safely requests a checkpoint at a step boundary; select latest checkpoint and raise the absolute target step to resume, keeping settings identical.

Use a genuine train/val split, e.g. the E002 pipeline documented in [preview setup](BIOLLM-V1-PREVIEW.md). Studio does not silently download data. Exact normalized prompts, hashes and long sentence overlap are reported; only explicit overlap is detected, not semantic contamination. Use the sealed v0.4 benchmark only for final evaluation, after export to a local trusted PyTorch checkpoint. Evaluation now handles longer contexts and reports a Wilson 95% interval and 45% gate.

## Large native backend

`configs/sinclair-150m-cortex.yaml` defines 146,849,792 parameters at 8k vocab. Effective batch 4, microbatch 1 gives four accumulations. `cortex-fp32` and `cortex-mixed` use resident moments; `cortex-offload` and `cortex-mixed-offload` use CPU-resident moment arrays. The latter uploads moments into shape-class scratch buffers, executes the original GPU AdamW shader, synchronously reads them back, and preserves original weight/moment checkpoint format. This is memory offload, NOT faster compute; PCIe Gen 2 can make it extremely slow. No graph replay or asynchronous checkpointing with offload. Packed FP16 GEMM operands retain FP32 master weights and moments; fallback is logged. Activation recomputation reuses per-layer activations; the engine's existing arenas pool allocations.

```powershell
python -m src.memory_plan configs/sinclair-150m-cortex.yaml --microbatch 1 --mixed --offload
python src/train_rdna.py prepare --config configs/sinclair-150m-cortex.yaml --run rdna-runs/cortex-147m
python src/train_rdna.py train --run rdna-runs/cortex-147m --biocompute ../BioCompute-RDNA --build ../BioCompute-RDNA/build --profile cortex-mixed-offload --microbatch 1 --steps 1
```

Payload estimates are not driver memory budgets; the allocation cap, staging, padding, driver allocations and other processes matter. The default resident path may be faster than offload. On your RX 5700 XT, record observed allocation, optional driver-reported VRAM, loss, precision events and checkpoint consistency at 1, 100, 1000 and 10000 steps. Never claim performance until measured. The PyTorch-only 150M config is unmodified.

## Numerical and release validation

`python -m unittest discover -s tests -v` covers existing tests and new RC1 contracts. CI builds pinned Cortex and runs real small-model software Vulkan training, resident vs moment-offload checkpoint comparison, resume comparison, mixed finite training and generation. These are small-model tests, not full-width training. CI also packages and self-checks the Windows one-file Studio EXE. The release job publishes a prerelease only if all gates pass; a failure leaves no release. No physical Windows or 5700 XT test is claimed.

## Yamanaka and Trinity

Studio exposes a dimensionless two-state sensitivity demonstration with deterministic perturbations. This is not fitted biological data, not intervention guidance and not clinical uncertainty. Existing audited cohort engines and protein model are preserved. For Trinity, export fixed local job profiles and approve on each machine; install the same Studio EXE at the exact approved executable path or use the source checkout. Jobs are independent; no cross-PC gradient synchronization or combined VRAM. The token and authenticated control plane stay in Trinity.
