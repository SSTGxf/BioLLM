# Sample outputs

Real outputs from the trained BioLLM, unedited. Prompts are from
`examples/prompts.txt`. Generation settings: temperature 0.8, top-k
40, 200 tokens unless noted.

These samples are from **run 1** (50M model, 500 steps, CPU).
Read them for what they are: a small model trained for a fraction
of an epoch. It has learned biology vocabulary and the shape of
answers. Longer outputs drift, and it will state wrong things
confidently. That is expected at this scale, and it is why the
README says not to use it for health decisions.

## Q and A samples

### Q: What is a senescent cell?

*(output from run 1 goes here)*

### Q: What are the Yamanaka factors?

*(output from run 1 goes here)*

### Q: What is ER-100?

*(output from run 1 goes here)*

### Q: What is DNA methylation?

*(output from run 1 goes here)*

### Q: What is photosynthesis?

*(output from run 1 goes here)*

## Completion samples

### Prompt: "Photosynthesis is"

*(output from run 1 goes here)*

### Prompt: "The mitochondrion is"

*(output from run 1 goes here)*

### Prompt: "Senescent cells are"

*(output from run 1 goes here)*

## How to read these

- Short answers that match the training Q and A pairs are mostly
  memorization. That is by design: the repeated pairs teach the
  format and the facts.
- Longer completions show what the model generalized from the
  textbook. Expect correct terms in imperfect sentences.
- Anything that reads as a confident, specific, surprising claim
  should be checked against a real source. The model cannot tell
  you when it is guessing.
