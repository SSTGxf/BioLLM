# BioLLM Studio RC3 · Sinclair

Extract the entire Windows x64 ZIP and launch BioLLM-Studio.exe. Open Sinclair. Completed runs under your home BioLLM/runs folder appear automatically. Select your RC2 run or use Open folder for a completed run or exported model. No pretrained weights are bundled.

- Answer adds a Q/A prompt. Continue text uses your text directly. These are independent prompts. Only the last context window is used for each next token. Temperature zero is greedy. Positive temperatures use the seed for sampling.
- Score text measures next-token loss and perplexity on a short passage. Compare identical text and tokenizers. This does not measure factual accuracy or run the sealed evaluation.
- Export model creates a new folder with a model card, BPE tokenizer and FP32 weights. Keep the whole folder together. No source texts, GPU tools or optimizer state are needed for inference. Tokenizers and weights may retain private data. Only open trusted folders.
- CPU inference uses NumPy, approximate GELU and full context recomputation. It can be slow. Numerical equivalence to GPU generation on full-size models remains unverified. Output is experimental and unsuitable for medical decisions.
- Yamanaka plots two abstract states in a teaching simulation. It has no fitted biological parameters.

## Training through BioCompute

With no saved models, use BioCompute · Training and Train offline starter on a compatible Vulkan device. This trains from scratch on a small test corpus. After completion return to Sinclair. Start / Resume uses the displayed prepared folder and checks its architecture. For a different size start a new run. The 147M preset requires a Cortex profile. Keep the original run for resume. Exported models are inference only.

Training and sampled validation losses are displayed separately. RC3 keeps the RC2 training backend. No new hardware performance claims or 147M hardware validation are included.
