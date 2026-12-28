# BioLLM Studio Unified RC1 for Windows x64

**Open BioLLM-Studio.exe for the purple training dashboard.** Studio opens BioCompute · Training with 54M, v31-fp32 and automatic adapter selection. Switching to 147M selects cortex-fp32. Sinclair and Yamanaka remain separate tabs. Keep the bundled runtime with Studio in its own folder.

Extract **BioLLM-Studio-Unified-RC1-Windows-x64.zip** to a new folder. Keep runtime and source beside BioLLM-Studio.exe. Launch the EXE and leave its worker console open. The GitHub source archive alone cannot run Studio.

## Use an existing model
Open Sinclair. Completed runs under your home BioLLM/runs folder appear automatically. Select a compatible previous run or use Open folder for a completed run or exported model. No pretrained weights are bundled.

- Answer adds a Q/A prompt. Continue text uses your text directly. These are independent prompts. Only the last context window is used for each next token. Temperature zero is greedy. Positive temperatures use the seed for sampling.
- Score text measures next-token loss and perplexity on a short passage. Compare identical text and tokenizers. This does not measure factual accuracy or run the sealed evaluation.
- Export model creates a new folder with a model card, BPE tokenizer and FP32 weights. Keep the whole folder together. No source texts, GPU tools or optimizer state are needed for inference. Tokenizers and weights may retain private data. Only open trusted folders.
- CPU inference uses NumPy, approximate GELU and full context recomputation. It can be slow. Numerical equivalence to GPU generation on full-size models remains unverified. Output is experimental and unsuitable for medical decisions.
- Yamanaka plots two abstract states in a teaching simulation. It has no fitted biological parameters.

## Training through BioCompute

With no saved models, use BioCompute · Training and Train offline starter on a compatible Vulkan device. This trains from scratch on a small test corpus. After completion return to Sinclair. Start / Resume uses the displayed prepared folder and checks its architecture. For a different size start a new run. The 147M preset requires a Cortex profile. Keep the original run for resume. Exported models are inference only.

Training and sampled validation losses are displayed separately. The training backend is unchanged. No new hardware performance claims or 147M hardware validation are included.

## Starter, pause and resume

Select 54M in BioCompute and press **Train offline starter**. Studio identifies a matching AMD Navi 10 device before preparing data and starting ten optimizer steps. A working AMD driver with Vulkan is required. No Python install, Vulkan SDK, compiler, download or manual backend selection is required for starter training. The console is part of the worker interface. If detection fails, check Detect GPU and the training log.

The starter uses the project's qa_pairs.txt for training, qa_mechanisms.txt for validation and the existing Sinclair v0.1 8k tokenizer. The small related datasets may overlap in subject matter. This run starts with randomly initialized weights and tests the pipeline. It does not establish answer quality or independent benchmark accuracy. No pretrained weights are included.

Each starter click makes a new folder under %USERPROFILE%\\BioLLM\\runs. Allow at least 3 GB of free disk for a short 147M run and additional space per periodic checkpoint. Choose Use latest checkpoint, increase Steps and click Start / Resume to continue with identical settings. To reopen after restarting, select the existing run under Custom data / paths first. Use Pause safely to save at the next training step. Custom preparation requires separate text files and a new output path.

147M automatically selects cortex-fp32. Mixed precision and CPU moment offload remain experimental. Software Vulkan tests use small models. Neither full-sized training nor RX 5700 XT speed, VRAM usage or stability has been measured for this release.


## Export recovery

Studio writes the files in a temporary folder before moving the complete model into place. If writing fails, check free space and retry. Existing destination folders are preserved. Keep your original training run for resume.
