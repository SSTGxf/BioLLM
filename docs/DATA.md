# Data

## Sinclair corpus (`data/corpus.txt`, 3,358,964 chars)

| Source | Characters | License |
|---|---|---|
| OpenStax Biology 2e (sampled across all 47 chapters) | 3,000,094 | CC BY 4.0 |
| Longevity biology notes (author's own writing, 6x) | 96,870 | GPL-3.0 |
| Q and A pairs (161 pairs, 8x) | 261,968 | GPL-3.0 |

Built by `data/build_corpus.py` from:

- **OpenStax Biology 2e.** CC BY 4.0, the backbone. Sampled in
  48 slices across the whole book so the corpus covers every
  topic: cell biology, molecular biology, genetics,
  biochemistry, anatomy and physiology, evolution, ecology,
  microbiology, immunology, neuroscience, developmental biology,
  and plant biology. Raw download cached as
  `data/openstax-biology-2e-raw.txt` (not tracked, rebuildable).
- **Longevity notes.** The author's own writing
  (`how-i-think-about-biology.md`): epigenetic reprogramming,
  Yamanaka factors, senolytics, ER-100, SL-100, UBX0101,
  UBX1325, senescent cells, BCL-xL, DNA methylation, iPSCs,
  aging clocks. Repeated 6x so the model sees it often.
- **Q and A pairs.** 161 hand-written pairs across every topic,
  in `data/qa_pairs.txt`, repeated 8x. The format is
  `Q: ...\nA: ...`, which is also the format the model answers
  best in.

`data/corpus.txt` is tracked on purpose, so training works out
of the box with no download step.

## Benchmark (`data/benchmark/`)

`biology_qa_benchmark.json`: 40 multiple choice questions, 20
general biology and 20 longevity, 4 options each, one correct
answer, with a source per question. Questions 22, 27-29 and 38
are trap questions for the known failure modes (OSK vs OSKM,
UBX0101 vs UBX1325, ER-100 vs SL-100). Results land in
`results_sinclair_v0.1.json` and `.md` after
`src/evaluate.py` runs.

## Corrections (`data/corrections/`)

Phase 2 flywheel. `corrections.jsonl` collects user corrections
from the Gradio UI (question, bad answer, correction).
`src/feedback.py` turns reviewed corrections into
`qa_pairs_v0.2.txt`, and `--apply` appends them to
`data/qa_pairs.txt` for the next training run. See
`docs/FLYWHEEL.md`.

## Yamanaka data (`data/yamanaka/`)

| File | Source | License |
|---|---|---|
| `oskm_factors.fasta` | UniProt, 15 reprogramming factors | CC BY 4.0 |
| `human_background.fasta` | UniProt, 300 reviewed human proteins | CC BY 4.0 |
| `pdb_sequences.fasta` | PDB, via PDBe and RCSB | CC0 (PDB data) |
| `pathway_sequences.fasta` | KEGG + Reactome member proteins | KEGG academic use / Reactome CC BY 4.0 |
| `pathways.json` | KEGG pathway graphs | KEGG academic use |
| `reactome_pathways.json` | Reactome participants | CC BY 4.0 |
| `experiments.jsonl` | Curated from the longevity notes | GPL-3.0 |

Built by `data/build_yamanaka.py`, which pulls UniProt, PDB,
KEGG and Reactome over the network. The 15 factors are Oct4
(POU5F1, Q01860), Sox2 (P48431), Klf4 (O43474), c-Myc (P01106),
plus Nanog, Lin28a, Sall4, Esrrb, Nr5a2, Glis1, Klf2, Klf5,
Prdm14, Utf1 and Dppa2.

KEGG data is free for academic use through its REST API; the
pathway graphs are used here for education, not redistributed
commercially. Reactome data is CC BY 4.0. UniProt data is
CC BY 4.0. PDB data is public domain (CC0).

The pathway representation is honest about what it is: each
pathway contributes its member proteins in pathway order, so
the sequence model learns which proteins belong to the same
pathway and their order. It does not learn kinetics, rates, or
concentrations. That is a later step, not this one.

## What the model does not get

- No general web text. The corpus is biology and longevity
  only, on purpose.
- No copyrighted textbooks beyond OpenStax (CC BY).
- No patient data, no private data, nothing scraped from
  social media.
