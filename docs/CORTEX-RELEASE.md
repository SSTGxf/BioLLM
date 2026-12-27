# BioLLM V1.0 RC1 — Cortex

Experimental prerelease. BioLLM Studio is a Windows desktop controller for local BioCompute Vulkan training; the EXE requires a separate matching BioCompute source/build and operator-provided data. It does not ship trained weights, Vulkan drivers, Python/PyTorch for model evaluation, or medical capabilities.

- Studio: hardware discovery, dataset preparation, memory estimate, local training, live loss and throughput, checkpoint selection, graceful pause/resume, native generation, Yamanaka demo and Trinity profile export.
- Experimental native 146.8M model: bounded 1024-wide/12-layer support in a pinned Apex V3.1 source patch, recomputation, gradient accumulation, arena allocation, packed mixed precision and optional host AdamW moment storage with reusable Vulkan scratch.
- The 54M preview remains supported with the original BioCompute versions.
- Software Vulkan parity and Windows EXE self-check are CI release gates; they are NOT physical RX 5700 XT validation.
- Yamanaka synthetic sensitivity remains educational; existing audited observational engines remain separate.
- No training accuracy or throughput claim is made. Full 147M training, physical memory use, thermals and Windows desktop interaction require operator testing.

See [Cortex setup and validation](CORTEX-RC1.md).
