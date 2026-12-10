# BioLLM

![BioLLM logo](assets/logo.png)

A biological large language model, built from scratch for biology learning.

BioLLM is a transformer language model trained on biology text, from cell biology to longevity science. It is built to help people learn biology, explain concepts, answer questions, and explore topics from molecular biology to aging research. It is a real model, trained on real biology data, not a wrapper around someone else's model.

## The two models

BioLLM is two models, named after the two scientists who define this field.

**Sinclair** is the studying and learning model. Named after David Sinclair, the longevity researcher behind epigenetic reprogramming, ER-100, and SL-100. Sinclair helps you learn biology, understand concepts, and study aging science.

**Yamanaka** is the deep research model. Named after Shinya Yamanaka, who discovered that four factors (OSK plus c-Myc) can reprogram adult cells into stem cells, winning the 2012 Nobel Prize. Yamanaka goes deeper, working on protein sequences (FASTA amino acid vocab) to learn sequence patterns, generating hypotheses, suggesting experiments, and reasoning about outcomes. It is given what it needs to do the work: real protein sequence data (UniProt, PDB), pathway data (KEGG, Reactome), experimental outcome data, and tool integration with external simulators and structure predictors (ESMFold, AlphaFold), so it can call real tools instead of guessing. It is built to actually run scenarios and predict outcomes, not just talk about them.

Sinclair is being built now. Yamanaka is planned next.

## What it is

BioLLM is a decoder-only transformer, trained from scratch on a curated biology corpus. The corpus covers the full breadth of biology:

- Cell biology, structure, organelles, membranes, transport
- Molecular biology, DNA, RNA, transcription, translation, replication
- Genetics, inheritance, mutations, genomics, epigenetics
- Biochemistry, metabolism, enzymes, pathways, energetics
- Anatomy and physiology, organ systems, homeostasis
- Evolution, natural selection, speciation, phylogenetics
- Ecology, ecosystems, populations, biodiversity
- Microbiology, bacteria, viruses, fungi, pathogens
- Immunology, innate and adaptive immunity, antibodies, vaccines
- Neuroscience, neurons, synapses, brain systems
- Developmental biology, embryogenesis, stem cells, differentiation
- Plant biology, photosynthesis, plant physiology

Plus deep coverage of longevity and aging science:

- Epigenetic reprogramming, Yamanaka factors (OSK and OSKM)
- Senolytics, senescent cell clearance, dasatinib plus quercetin, fisetin
- ER-100 and SL-100, Life Biosciences gene therapy and oral reprogramming
- UBX0101 and UBX1325, Unity Biotechnology, BCL-xL inhibition
- DNA methylation, epigenetic clocks, aging hallmarks
- Stem cells, iPSCs, regenerative medicine

## What it is not

BioLLM is a small educational model, not a replacement for a large general LLM. It is honest about its limits:

- It is trained on a focused biology corpus, not the whole internet
- It can make mistakes, hallucinate facts, and give incomplete answers
- It is not medical advice, do not use it to diagnose or treat anything
- It is not a substitute for textbooks, peer reviewed research, or a teacher
- Its knowledge is limited to what was in the training data

Use it to learn, explore, and get explanations, then verify important facts against reliable sources.

## How it works

BioLLM is a decoder-only transformer, implemented in PyTorch. It is trained on tokenized biology text, learning to predict the next token. The training data is a mix of textbook text, explanatory passages, and question and answer pairs, so the model learns both to explain concepts and to answer direct questions.

The architecture:

- Transformer decoder, multi-layer, multi-head attention
- Positional encoding, layer normalization, dropout
- Trained with cross entropy loss on next token prediction
- Inference by autoregressive generation from a prompt

## Roadmap

**Phase 1, Ship Sinclair v0.1 first.** Tight scope, rock-solid at answering introductory biology and longevity concepts cleanly without hallucinating. Weights published to Hugging Face, with a one-command CLI and a lightweight Gradio web UI so anyone can test it in under two minutes. A transparent evaluation table in this README shows Sinclair's accuracy on a curated biology and longevity Q and A benchmark versus its untrained baseline.

**Phase 2, Build a data flywheel from real usage.** Log where Sinclair stumbles or confuses pathways, for example mixing up UBX0101 vs UBX1325 or OSK vs OSKM. Every bad answer becomes a high-value curated Q and A pair for Sinclair v0.2, steadily raising reliability without needing massive compute.

**Phase 3, Bridge into Yamanaka pragmatically.** Start with tool-augmented reasoning, give Yamanaka the ability to query real biological databases (PubMed, UniProt, Gene Expression Omnibus) and run Python pathway simulations, so users get grounded, verifiable outputs right away. Then layer in sequence and epigenomic modeling, integrating fine-tuned open-weight biological encoders (like Geneformer or ESM-2) for gene expression and perturbation predictions.

## Data sources

The training corpus is built from sources that are legal to use and redistribute:

- OpenStax Biology 2e, CC-BY licensed textbook, the backbone of the corpus
- Seth's longevity biology notes, original writing on aging science
- Curated biology question and answer pairs, written for this project
- Public domain and openly licensed biology text

See `data/README.md` for the full list of sources, what each one covers, and the license for each.

## Status

BioLLM is under active development. The initial version is a small model trained on a focused corpus. The goal is to grow it into a more detailed and capable biology model over time, with a larger corpus, a larger model, and longer training.

## Usage

Train the model:

```bash
pip install -r requirements.txt
python src/train.py
```

Generate biology text:

```bash
python src/generate.py --prompt "What is epigenetic reprogramming?"
```

Ask a biology question:

```bash
python src/generate.py --prompt "Q: What do senolytics do? A:"
```

See `docs/` for the architecture notes, data notes, and training guide.

## License

GNU General Public License v3.0. See `LICENSE` for the full text. Anyone who uses, modifies, or distributes BioLLM must share their changes under the same license. Use it freely for learning, teaching, and research, but you cannot take it private.

## Contributing

BioLLM is open for contributions. If you want to add training data, improve the model, fix a bug, or add examples, open a pull request. Good contributions include accurate biology content, clear explanations, and well sourced Q and A pairs.

## Disclaimer

BioLLM is an educational tool, not a medical device. It does not provide medical advice, diagnosis, or treatment. Always consult a qualified professional for medical decisions. Verify important biology facts against textbooks and peer reviewed sources.
