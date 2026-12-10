# Phase 2: the data flywheel

Sinclair v0.1 is deliberately small and deliberately honest about
it. It will get things wrong. The flywheel is how it gets better
without massive compute: every mistake a real user catches becomes
a training pair for the next version.

## How a mistake becomes a training pair

1. **Capture.** Every inference can be logged. The CLI logs with
   `--log` (`python src/generate.py --config configs/sinclair.yaml
   --prompt "..." --log`). The Gradio UI logs every chat exchange
   automatically. Records go to `logs/inference_log.jsonl` with
   the prompt, the answer, the model, and the temperature.
2. **Correct.** In the UI, under the chat, there is a "Correct this
   answer" box. A user pastes the right answer and hits "Submit
   correction". The record lands in
   `data/corrections/corrections.jsonl` with the question, the bad
   answer, and the correction. There is no auto-accept: a wrong
   correction is worse than no correction.
3. **Review.** A human reads `data/corrections/corrections.jsonl`
   and checks each correction against a reliable source (the
   textbook, a paper, a trial result). This is the quality gate.
   Do not skip it.
4. **Build.** `python src/feedback.py` turns the reviewed
   corrections into clean Q and A pairs in
   `data/corrections/qa_pairs_v0.2.txt`. With `--apply` it also
   appends them to `data/qa_pairs.txt`.
5. **Retrain.** Rebuild the corpus (`python data/build_corpus.py`)
   and retrain (`python src/train.py --config
   configs/sinclair.yaml`). The corrected pairs are repeated 8x
   in the corpus, like the original Q and A pairs, so the model
   actually learns them.
6. **Re-measure.** Run the benchmark again (`python
   src/evaluate.py --config configs/sinclair.yaml --baseline`).
   The number either went up or it did not. The README table
   records both.

## Known failure modes to watch for

These are the confusions v0.1 is most likely to make, because
the concepts are close together and the training data is small.
They are also trap questions in the benchmark
(`data/benchmark/biology_qa_benchmark.json`, Q22, Q27-29, Q38).

- **UBX0101 vs UBX1325.** UBX0101 is the failed knee
  osteoarthritis drug (Phase 2, no difference from placebo).
  UBX1325 is the BCL-xL eye drug for diabetic macular edema
  (Phase 2b, vision improved but the primary endpoint missed).
  Different drug, different disease, different outcome.
- **OSK vs OSKM.** OSK is Oct4, Sox2, Klf4. OSKM adds c-Myc.
  OSK is the safer set. ER-100 uses OSK only.
- **ER-100 vs SL-100.** ER-100 is a gene therapy delivered to
  the eye. SL-100 is an oral three-molecule cocktail. One is an
  injection, one is a pill.
- **Senolytics vs senomorphics.** Senolytics clear senescent
  cells. Senomorphics only quiet their secretions. Different
  mechanism, different claim.

If you see the model mixing any of these up, correct it in the
UI. That correction is the highest-value training data this
project has.
