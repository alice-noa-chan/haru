# Learning when to accept a review

The earlier [copying checks](pilot_results.md#when-copying-gives-the-wrong-answer)
found two ways to lose a correct answer. An unrelated word can appear twice,
or a question can require an answer absent from the prompt. This study trains
a decision on frozen Sora checkpoints and measures both errors.

## Data separation

Use the original English sample with the two eleven-muon seeds. Skip the
first 4,984 unused training rows reserved by earlier experiments. Take the
next 128 rows to fit the decision and 64 more to choose cutoffs. Reserve
128 validation windows after the 1,024 prefixes used in the reader studies.
Evaluate the first 96 targets of each selected English window. Count every
position, including those with weak or conflicting evidence.

Practice includes direct questions, irrelevant mentions, reversed facts,
swaps and changes in quantity. Calibration uses separate names. Retest the
earlier object and coin examples. Four new matched sets ask about unseen
roles and objects. The clean and noise versions preserve the answer.
An explicit update or a trade changes the answer. All new sets have 48
groups with four questions each. Report correct individual choices and
complete groups separately. The candidate list and the true next token
are available only when constructing supervision or scoring decisions.

The pilot is CPU-only. Use fresh output directories. No command starts
full training or changes the original model files.
