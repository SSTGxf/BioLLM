# BioLLM Studio RC2 · Windows x64

Download **BioLLM-Studio-RC2-Windows-x64.zip** from the release assets. Extract the whole folder to a short local path and open BioLLM-Studio.exe. Keep runtime and source beside the EXE. The automatic GitHub source archives lack the compiled runtime.

Select 54M and press **Train offline starter**. Studio identifies a matching AMD Navi 10 device before preparing data and starting ten optimizer steps. A working AMD driver with Vulkan is required. No Python install, Vulkan SDK, compiler, download or manual backend selection is required for starter training. The console is part of the worker interface. If detection fails, check Detect GPU and the training log.

The starter uses the project's qa_pairs.txt for training, qa_mechanisms.txt for validation and the existing Sinclair v0.1 8k tokenizer. The small related datasets may overlap in subject matter. This run starts with randomly initialized weights and tests the pipeline. It does not establish answer quality or independent benchmark accuracy. No pretrained weights are included.

Each starter click makes a new folder under %USERPROFILE%\\BioLLM\\runs. Allow at least 3 GB of free disk for a short 147M run and additional space per periodic checkpoint. Choose Use latest checkpoint, increase Steps and click Start / Resume to continue with identical settings. To reopen after restarting, select the existing run under Custom data / paths first. Use Pause safely to save at the next training step. Custom preparation requires separate text files and a new output path.

147M automatically selects cortex-fp32. Mixed precision and CPU moment offload remain experimental. Software Vulkan tests use small models. Neither full-sized training nor RX 5700 XT speed, VRAM usage or stability has been measured for this release.

The source folder contains BioLLM and the patched BioCompute source used for this build. The RC2 workflow records compilation and packaging steps. No further patch is needed for the bundled runtime.
