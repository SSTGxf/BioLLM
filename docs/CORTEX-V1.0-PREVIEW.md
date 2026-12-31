# Cortex V1.0 preview (not a release)

Status: **preview documentation on the `genesis-2027` branch. Cortex
V1.0 is not released.** No version tag, no release artifact, no model
weights, and no benchmark claim accompany this document. It records
direction so the work can be reviewed before anything ships.

## Naming

- **Sinclair** remains the foundational model: biology education and
  question answering, open knowledge, accuracy over breadth.
- **Yamanaka** remains the flagship: specialised protein-sequence and
  tool-assisted research. Yamanaka State remains a separate
  observational research engine.
- **Cortex** is the working name for the next BioLLM generation that
  builds on Sinclair's foundation. Calling it "V1.0 preview" describes
  the target, not an achieved state.

## What this branch actually contains

Project Genesis 2027, Worker 02 (BioLLM), scoped offline improvement:

- `src/dataset_hygiene.py`: dataset deduplication and held-out
  contamination detection (exact, verbatim-substring, and shingle
  overlap), standard library only, with a `--fail-on-contamination`
  gate for training runs. See `docs/DATASET-HYGIENE.md`.
- `tests/test_dataset_hygiene.py`: synthetic unit tests. No real
  dataset, cohort, or checkpoint is touched.
- This preview note and the changelog entry below.

Nothing here trains a model, runs Yamanaka State stage-2 extraction,
or evaluates a checkpoint. The extraction gate is unchanged: stage-2
extraction and any training wait for Seth's explicit decision, cohort
extraction remains unverified until its log shows checksum, sparse
counts, and all donors verified, and hypothetical treatments are
never presented as proven cures.

## Gates before anything may be called Cortex V1.0

1. Dataset hygiene report clean at agreed thresholds for the exact
   corpus and held-out set used, archived with the run.
2. Held-out evaluation on material proven absent from training by
   that report, reported beside an untrained/heuristic baseline.
3. Independent validation of any biological claim, with limitations
   stated. No clinical or cure claims.
4. Seth's explicit release decision. A preview branch merging is not
   that decision, and this branch is not merged to `main`.

## Changelog

### Unreleased, genesis-2027 preview

- Added dataset dedup/contamination utility and synthetic tests.
- Added `docs/DATASET-HYGIENE.md` and this preview note.
- No model, data, checkpoint, or benchmark changes. No release.
