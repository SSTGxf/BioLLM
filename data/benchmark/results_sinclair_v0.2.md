# Benchmark results: sinclair v0.2

Trained accuracy: **77.5%** (31/40)
Untrained baseline: **27.5%** (11/40, chance is 25%)

## By topic

- Anatomy and physiology: 0.0%
- Biochemistry: 100.0%
- Cell biology: 50.0%
- Developmental biology: 100.0%
- Ecology: 100.0%
- Evolution: 100.0%
- Genetics: 0.0%
- Immunology: 0.0%
- Longevity: 90.0%
- Microbiology: 0.0%
- Molecular biology: 100.0%
- Neuroscience: 100.0%
- Plant biology: 100.0%

## Per question

- Q1 (Cell biology): WRONG (picked 0, correct 1)
- Q2 (Molecular biology): right (picked 0, correct 0)
- Q3 (Plant biology): right (picked 2, correct 2)
- Q4 (Evolution): right (picked 1, correct 1)
- Q5 (Cell biology): right (picked 1, correct 1)
- Q6 (Genetics): WRONG (picked 2, correct 1)
- Q7 (Cell biology): WRONG (picked 1, correct 2)
- Q8 (Ecology): right (picked 2, correct 2)
- Q9 (Anatomy and physiology): WRONG (picked 0, correct 1)
- Q10 (Microbiology): WRONG (picked 2, correct 1)
- Q11 (Immunology): WRONG (picked 0, correct 1)
- Q12 (Neuroscience): right (picked 1, correct 1)
- Q13 (Biochemistry): right (picked 0, correct 0)
- Q14 (Plant biology): right (picked 1, correct 1)
- Q15 (Developmental biology): right (picked 1, correct 1)
- Q16 (Molecular biology): right (picked 1, correct 1)
- Q17 (Anatomy and physiology): WRONG (picked 2, correct 1)
- Q18 (Evolution): right (picked 1, correct 1)
- Q19 (Ecology): right (picked 1, correct 1)
- Q20 (Cell biology): right (picked 1, correct 1)
- Q21 (Longevity): right (picked 0, correct 0)
- Q22 (Longevity): right (picked 1, correct 1)
- Q23 (Longevity): right (picked 0, correct 0)
- Q24 (Longevity): WRONG (picked 0, correct 1)
- Q25 (Longevity): right (picked 1, correct 1)
- Q26 (Longevity): right (picked 0, correct 0)
- Q27 (Longevity): right (picked 1, correct 1)
- Q28 (Longevity): right (picked 1, correct 1)
- Q29 (Longevity): right (picked 1, correct 1)
- Q30 (Longevity): right (picked 1, correct 1)
- Q31 (Longevity): right (picked 1, correct 1)
- Q32 (Longevity): WRONG (picked 0, correct 1)
- Q33 (Longevity): right (picked 0, correct 0)
- Q34 (Longevity): right (picked 1, correct 1)
- Q35 (Longevity): right (picked 1, correct 1)
- Q36 (Longevity): right (picked 1, correct 1)
- Q37 (Longevity): right (picked 1, correct 1)
- Q38 (Longevity): right (picked 1, correct 1)
- Q39 (Longevity): right (picked 1, correct 1)
- Q40 (Longevity): right (picked 1, correct 1)

## Training

Final train loss: 1.9171
Best validation loss: 0.1046 (independent split: False)

Note: the validation loss is not a real generalization number. The v0.2 validation set was the last 5% of the token stream, which was the Q and A pairs repeated 16 times, so the model had memorized the validation text. See docs/TRAINING.md. The benchmark score also mixes learning and recall: 27 of the 40 benchmark questions appeared verbatim in the v0.2 training Q and A pairs. On the 13 questions that never appeared in training, v0.2 scored 11/13.
