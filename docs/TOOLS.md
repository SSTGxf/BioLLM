# Yamanaka tool layer (Phase 3, step 1)

A small language model cannot reliably simulate cellular pathways
or predict experimental outcomes from its weights alone. So
Yamanaka does not guess: it calls real tools, and the answer is
grounded in what those tools return. The tool layer is built
before the sequence model, not after, because grounded answers
are useful right now and a sequence model trained on nothing
would only hallucinate with more confidence.

## Tools

All of them are free, need no API key, and live in
`src/tools.py`. Run `python src/tools.py <tool> [args]`.

| Tool | Source | What it returns |
|---|---|---|
| `pubmed <query>` | NCBI PubMed (E-utilities) | Papers: title, journal, year, PMID |
| `abstract <pmid>` | NCBI PubMed | Full abstract text |
| `uniprot <accession>` | UniProt REST | Protein name, gene, function, length, sequence |
| `geo <term>` | NCBI GEO (E-utilities, db=gds) | Dataset accessions and titles |
| `geoseries <GSE...>` | NCBI GEO | Series summary |
| `alphafold <accession>` | AlphaFold Database | Model URLs and mean pLDDT confidence |
| `esmfold <sequence>` | ESMFold (ESM Atlas API) | Predicted PDB structure and mean pLDDT |
| `analyze <sequence>` | Local, no network | Length, composition, molecular weight, isoelectric point, motifs |
| `pathway <name>` | Local Boolean networks | Step by step node states for a pathway |
| `outcomes <query>` | `data/yamanaka/experiments.jsonl` | Curated experimental outcomes |
| `ask "<question>"` | All of the above | PubMed results plus known outcomes, in one place |

## Pathway simulator

`pathway_simulate` runs a Boolean network: each node is ON or
OFF, each step updates from its regulators. Two networks ship
with the project:

- **pluripotency.** OSK turns on OCT4 and SOX2, which turn on
  NANOG, which turns on the pluripotent state. p53 and p21 push
  the other way, toward senescence.
- **senescence.** DNA damage turns on p53 and p16, which turn on
  the senescent state. BCL-xL keeps senescent cells alive. A
  senolytic turns the senescent state off.

These are teaching models. They show the logic of a pathway,
not real rates or concentrations. A real kinetic simulation
needs rate constants and a solver, which is a later step, not
this one.

## What comes after the tool layer

1. **Sequence model.** Train Yamanaka on the UniProt, PDB, KEGG
   and Reactome data the pipeline pulls (`python
   data/build_yamanaka.py`), with the amino acid tokenizer and
   `configs/yamanaka.yaml`.
2. **Open-weight encoders.** Integrate fine-tuned biological
   encoders (ESM-2 for protein sequences, Geneformer for gene
   expression) for actual gene expression and perturbation
   predictions. This comes after the tool layer and the sequence
   model, not before.
3. **Model-native tool calls.** Train the model to emit tool
   calls itself, once there is a sequence model to train with.
   Until then, the command line and the UI invoke the tools
   around the model.

## Honest limits

- The tool layer returns real data, but the model that will
  one day use it is still small. Tool output is not a
  prediction, and a pathway simulation is not an experiment.
- ESMFold is slow for long sequences and can time out. Keep
  inputs under about 400 residues.
- PubMed and GEO need the network. If they fail, the tool says
  so instead of inventing results.
