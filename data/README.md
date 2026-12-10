# Data sources

This folder holds everything BioLLM trains on, plus the script that
builds the training corpus from the sources.

## Files

| File | What it is | Size |
|---|---|---|
| `corpus.txt` | The full training corpus, built by `build_corpus.py` | ~3.4 MB, ~3.36M chars |
| `qa_pairs.txt` | 161 hand-written biology Q and A pairs | ~33 KB |
| `build_corpus.py` | Builds `corpus.txt` from the sources below | — |
| `openstax-biology-2e-raw.txt` | Raw OpenStax download (not tracked, rebuild cache) | ~4.4 MB |

## Sources

### 1. OpenStax Biology 2e — the backbone
- **What:** A full introductory college biology textbook, 47 chapters.
- **License:** CC BY 4.0, free to use with attribution.
- **Source:** https://archive.org/download/Biology2e/Biology2e-OP_djvu.txt
  (also at https://openstax.org/details/books/biology-2e)
- **Authors:** Mary Ann Clark, Jung Choi, Matthew Douglas, et al., Rice University, 2018.
- **Coverage:** the chemistry of life, cell structure, genetics,
  evolution, biological diversity, plant structure and function,
  animal structure and function, ecology.
- **How it is used:** the raw OCR text is cleaned (attribution
  footers, page furniture, and digit-heavy lines removed), then
  sampled in 48 evenly spaced slices across the whole book so the
  model sees every unit, not just the first chapters. About 3.0M
  characters make it into the corpus.

### 2. Longevity biology notes — the deep content
- **What:** Seth's own notes from working through epigenetic
  reprogramming, senolytics, and cancer genetics, Dec 2026.
- **License:** original writing by the project author, GPL-3.0 like the rest.
- **Coverage:** ER-100 and the eye reprogramming trial, YB002,
  OSK vs OSKM, senolytics (dasatinib plus quercetin, fisetin),
  UBX0101 and UBX1325, BCL-xL and platelets, p53, immune privilege,
  DNA methylation and epigenetic clocks, SL-100, the Gladyshev lab
  study, parallel approaches to aging.
- **How it is used:** included 6 times in the corpus so the model
  sees the longevity content often. About 97K characters total.

### 3. Q and A pairs — the question-answer behavior
- **What:** 161 hand-written question and answer pairs, each a
  short accurate answer to a biology question.
- **License:** original writing for this project, GPL-3.0.
- **Coverage:** cell biology, molecular biology, genetics,
  biochemistry, anatomy and physiology, evolution, ecology,
  microbiology, immunology, neuroscience, developmental biology,
  plant biology, and the full longevity set (Yamanaka factors,
  senolytics, ER-100, SL-100, UBX0101, UBX1325, epigenetic clocks).
- **How it is used:** formatted as `Q: ...` / `A: ...` and included
  8 times, so the model learns to answer in that format. About
  262K characters total.

## Corpus composition

| Part | Characters | Share |
|---|---|---|
| OpenStax Biology 2e (sampled) | 3,000,094 | 89% |
| Longevity notes (6x) | 96,870 | 3% |
| Q and A pairs (8x) | 261,968 | 8% |
| **Total** | **3,358,964** | 100% |

## Rebuilding

```bash
python -m data.build_corpus
```

This re-downloads nothing; it uses the raw OpenStax text already in
this folder (or downloads it first, see the script). The Q and A and
the notes are read from their sources each time.

## A note on the OpenStax text

The raw file is OCR output from the textbook PDF, so it has noise:
split words, page headers, and table fragments. The builder strips
the worst of it, but some noise survives. A BPE model is fairly
robust to this, and the Q and A pairs give it clean text to learn
the important facts from.

## Benchmark (`benchmark/`)

`biology_qa_benchmark.json`: 40 multiple choice questions, 20
general biology and 20 longevity, with a source per question.
Run it with `python src/evaluate.py --config
configs/sinclair.yaml --baseline`. Results land in
`results_sinclair_v0.1.json` and `.md`.

## Corrections (`corrections/`)

Phase 2 flywheel. `corrections.jsonl` collects user corrections
from the Gradio UI. `src/feedback.py` turns reviewed corrections
into `qa_pairs_v0.2.txt` for the next training run. See
`docs/FLYWHEEL.md`.

## Yamanaka data (`yamanaka/`)

Built by `data/build_yamanaka.py` (needs the network). Real
protein and pathway data for the research model.

| File | Source | License |
|---|---|---|
| `oskm_factors.fasta` | UniProt, 15 reprogramming factors | CC BY 4.0 |
| `human_background.fasta` | UniProt, 300 reviewed human proteins | CC BY 4.0 |
| `pdb_sequences.fasta` | PDB, via PDBe best structures + RCSB sample (271 records) | CC0 |
| `pathway_sequences.fasta` | KEGG (564 records) + Reactome (131 records) member proteins | KEGG academic use / Reactome CC BY 4.0 |
| `pathways.json` | KEGG, 17 human pathways with member genes | KEGG academic use |
| `reactome_pathways.json` | Reactome, 8 pathways with gene lists | CC BY 4.0 |
| `experiments.jsonl` | 20 curated experiment outcomes, from the longevity notes | GPL-3.0 |

The 15 factors are Oct4 (POU5F1, Q01860), Sox2 (P48431), Klf4
(O43474), c-Myc (P01106), Nanog, Lin28a, Sall4, Esrrb, Nr5a2,
Glis1, Klf2, Klf5, Prdm14, Utf1 and Dppa2. Five of them
(Glis1, Klf2, Prdm14, Utf1, Dppa2) have no PDBe best structure,
which is why the PDB file has 18 factor entries, not 30.

KEGG data is free for academic use through its REST API.
Reactome data is CC BY 4.0. UniProt data is CC BY 4.0. PDB
data is public domain (CC0). The Reactome gene lists come from
the ReactomePathways GMT download; the sequences matched to
them come from the UniProt files already in this folder.

