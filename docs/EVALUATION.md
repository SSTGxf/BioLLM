# Evaluation methodology

How Sinclair is measured, and the biases that measurement must
control. Established Dec 11, 2026, after a Phase 1 audit found that
the original benchmarks could be gamed by trivial heuristics.

Benchmark question files and answer keys are kept outside this
public repository and outside the training pipeline. Publishing them
would let them leak into future training corpora and destroy their
value as independent measures. This document describes the method
and the controls. The questions themselves stay private.

## Why the original scores do not establish knowledge

The first two benchmarks carried large answer position and answer
length biases. Heuristics that use no biology scored at or above
the trained model:

Development benchmark, 40 questions:
- Always pick the longest option: 72.5 percent.
- Always pick position 1: 77.5 percent.
- Chance: 25 percent.

Sealed v0.4 benchmark, 40 questions:
- Always pick the longest option: 65.0 percent.
- Always pick position 0: 50.0 percent.
- Chance: 25 percent.

Correct options were systematically longer and more detailed than
distractors, and clustered in one position. Absolute percentages
on these benchmarks do not establish biological knowledge.

Improvement over an untrained baseline on the same benchmark shows
the model learned structure from training. It does not by itself
establish biological reasoning until the biases are controlled.

## How scoring works, and which bias matters

Sinclair scores each option independently as a continuation of the
prompt, by mean log probability (see src/evaluate.py). The model
never sees the options together or their positions.

- Position bias cannot inflate Sinclair's score, because position
  never enters the score. Shuffling option order cannot change the
  pick. src/evaluate_bias.py verifies prediction consistency across
  shuffles, which should be 100 percent.
- Length and style bias can inflate the score. If correct options
  are longer and more detailed, a model trained on detailed answers
  may prefer the detailed option regardless of correctness. The
  control is matched option lengths and styles, plus free form
  questions with no options at all.

## The balanced benchmark

The primary comparison between Sinclair versions is a balanced
benchmark with these controls:

- Correct answer positions balanced evenly across all four options,
  so every position only baseline is exactly chance.
- Correct and incorrect options matched in length and writing
  style. Longest answer baseline at chance.
- Distractors scientifically plausible, in the same form as the
  correct answer.
- Verified zero leakage against the training corpus.
- Coverage across cell biology, molecular biology, genetics,
  biochemistry, neuroscience, physiology, immunology,
  pharmacology, evolution, ecology, plant biology, microbiology,
  developmental biology, scientific reasoning, and longevity.

Heuristic baselines (longest, shortest, position only) are reported
beside every model score. A model score is meaningful only above
the best heuristic baseline, not just above chance.

## Free form evaluation

Free form questions have no options, so position and length
heuristics have nothing to grip. Generated answers are scored for:

- Factual accuracy: are the statements correct?
- Mechanistic understanding: does the answer explain how or why,
  not just name a term?
- Completeness: does it cover the key points?
- Unsupported claims: does it assert things that are wrong or
  invented?

## Reevaluation protocol

Existing checkpoints are reevaluated on the balanced benchmark
without retraining:

- Each checkpoint uses its original tokenizer and configuration.
- Multiple untrained baselines are run to account for random
  initialization variance. A single random baseline is one draw
  from a distribution, not a fixed reference.
- Results are reported separately for each biological category.
- Raw predictions and evaluation logs are preserved.
- No winning model is declared until evaluations are complete.

## Three evaluation datasets

1. Development benchmark: for iterative comparison during
   optimization. Exposed, so not a sealed measure.
2. Independent validation corpus: source level split, never in
   training, used for checkpoint selection by validation loss.
3. Sealed final benchmark: never used for training data selection,
   hyperparameter tuning, or checkpoint selection. Expands toward
   1,000 verified questions (BIB-001), authored independently,
   kept private, verified for leakage before use.

## Running the bias controlled evaluation

    python src/evaluate_bias.py --config configs/sinclair-v0.4.yaml \
        --benchmark <private balanced benchmark path>

The script reports heuristic baselines, model accuracy, shuffled
accuracy, and prediction consistency across answer orderings.
