# Does a second final block help with words missing from the prefix?

The [peer experiment](peer.md) froze two 100M-token Sora pilots.
Both use 19,358,528 dense parameters. Each peer adds 571,072 parameters.
The decision adds 482. The complete model uses **19,930,082 parameters**.
Only one peer is needed at inference.

We trained a one-pass control and a recurrent peer on 131,072 targets
per base. Their starting predictions matched. The decision learned on
32,768 additional training targets. All English results below use the
same 16,384 validation targets. Each cell gives seed 1337 followed by
1338. See the [first report](../results/peer/english-1337.json) and
[second report](../results/peer/english-1338.json).

## Previously unseen tokens

For 11,188 of the targets the correct token never appeared earlier in
that window. We defined this group before scoring. It can include
parts of words. A correct prediction here does not imply the model
has learned a new fact.

| Decision at two passes | Fixes | Regressions | Net correct | Change in mean NLL |
| --- | ---: | ---: | ---: | ---: |
| Peer alone | 238 / 259 | 338 / 390 | -100 / -131 | +0.100805 / +0.121691 |
| Always blend 25% | 67 / 83 | 68 / 77 | -1 / +6 | +0.001117 / +0.004198 |
| Accept or keep | 8 / 23 | 3 / 21 | +5 / +2 | -0.000832 / +0.000285 |
| Also allow contrast | 15 / 26 | 9 / 26 | +6 / 0 | +0.001216 / +0.000417 |

The two-pass decision recovered some missing tokens on both seeds.
The improvement in mean negative log likelihood (NLL) did not repeat.
Lower NLL is better. The first seed accepted advice on 1,825 of all
16,384 positions, while the second accepted it on 4,890. This difference
in acceptance matters when interpreting the results.

## Does repeating help?

The single-pass control predicted 131 / 166 fewer tokens correctly
than dense when used alone. Its mean loss rose by 0.085901 / 0.098356.
The table compares depths of the recurrent peer on **all** targets.

| Passes | Peer alone, NLL change | Gated NLL change | Gated net correct | Gated net correct on absent tokens |
| --- | ---: | ---: | ---: | ---: |
| 1 | +0.102836 / +0.121287 | -0.000041 / +0.000316 | +6 / +5 | +4 / +5 |
| 2 | +0.095107 / +0.107436 | -0.000397 / +0.000142 | +7 / -2 | +5 / +2 |
| 4 | +0.104543 / +0.122014 | +0.000203 / +0.000229 | +9 / -9 | +5 / -3 |
| 8 | +0.110700 / +0.132487 | +0.000442 / +0.000083 | +9 / -7 | +7 / -2 |

The second pass improved the recurrent peer's own loss on both seeds.
The separately trained single-pass control still had lower loss.
Four and eight passes made the peer less accurate than two. More
computation did not reliably improve the final prediction.

The main two-pass decision fixed 12 / 43 dense errors and lost 5 / 45
correct predictions. Its paired standard errors for loss changes were
0.000310 / 0.000375 across 128 windows. It improved 67 / 60 windows.
Always blending at this depth raised mean NLL by 0.001625 / 0.002669.
The gate reduced this cost on both seeds. Neither seed showed a clear
loss improvement over the original dense model.

## Public validation screen

We scored 512 validation questions with 128 from each of ARC Easy,
PIQA, ARC Challenge and HellaSwag. The dense scores, input file hashes
and counts of answer tokens matched the earlier context review tests.
See the [first seed](../results/peer/transfer-1337.json) and
[second seed](../results/peer/transfer-1338.json). All numbers below
count correct answers.

| Method | One pass, 1337 / 1338 | Two passes, 1337 / 1338 |
| --- | ---: | ---: |
| Dense reference | 167 / 167 | 167 / 167 |
| Recurrent peer alone | 173 / 164 | 171 / 162 |
| Always blend 25% | 169 / 171 | 170 / 172 |
| Accept or keep | 168 / 168 | 168 / 165 |
| Also allow contrast | 163 / 168 | 164 / 167 |

The separately trained single-pass control scored 171 / 159 alone
and 170 / 167 when blended. The two-pass decision fixed 2 / 1 answers
and lost 1 / 3. Its benefit did not repeat across seeds. The fixed
two-pass blend fixed 7 / 8 and lost 4 / 3. We selected that blend
after this comparison for a separate check. It raised English NLL
on both seeds, so an accuracy gain on these questions alone would
not establish a better general language model.

## Greedy generation

We compared the original decoder and the two-pass decision on the same
16 English prompts per seed. Each continuation had 16 tokens. The
decision changed 1 / 3 continuations. Both methods repeated 6 / 0
four-token sequences out of 208 per seed. This small diagnostic covers
the accept-or-keep path only. It cannot measure long-form quality.

## Fixed blend on the other 640 questions

After seeing the 512-question screen we kept the recurrent checkpoint,
two passes and 25% blend fixed. We verified that all four tasks used
disjoint validation indices across samples. Both samples had already
been used in other Sora experiments. See the [1337](../results/peer/replication-1337.json)
and [1338](../results/peer/replication-1338.json) comparisons.

| Sample | Dense correct | Fixed blend correct | Net correct |
| --- | ---: | ---: | ---: |
| First 512 | 167 / 167 | 170 / 172 | +3 / +5 |
| Other 640 | 221 / 229 | 220 / 228 | -1 / -1 |
| Combined 1,152 | 388 / 396 | 390 / 400 | +2 / +4 |

The fixed blend corrected 8 / 7 answers and lost 9 / 8 on the second
sample. The first gain did not repeat. Combining the samples includes
the questions that influenced selection. The small pooled increase
cannot establish a leaderboard improvement.

## Decision

Keep the dense model as the default. The peer can recover some tokens
missing from the prefix. Its own predictions are weaker than dense,
and the gate cannot consistently tell which disagreements to trust.
Extra passes after the second did not address those problems.
No full training run or leaderboard submission was made.
