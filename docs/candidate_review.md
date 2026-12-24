# Can a second opinion improve the ranking of likely words?

Use the frozen Sora pilots that have seen 100M English tokens. The
draft still reads the entire visible prefix. A small reviewer can
redistribute the probability already assigned to the leading 16 tokens.
It cannot promote an answer outside those 16 or change the total
probability assigned to the rest of the vocabulary.

Every version sees rank, draft score, peak, distance from the peak
and entropy. Six versions have identical parameter counts. They use
different subsets of the following information.

| Name | Additional information |
| --- | --- |
| draft | None |
| near | Occurrences in the last 16 visible tokens |
| far | Occurrences before those 16 tokens |
| split | Both distance ranges in separate fields |
| layers | Relative scores from blocks 4, 7 and 10 |
| combined | Both distance ranges and all three earlier layers |

For each range, measure count, recency, matching previous tokens and
the best cosine similarity between the current final state and the
state just before an earlier occurrence. The intermediate scores use
the shared final normalization and embedding. Subtract the score of
the draft winner at that layer. The main model retains its normal
causal attention. The distance split applies to the reviewer only.

A separate network estimates the chance that the dense winner is
wrong. The optional guard allows an edit only when this probability
exceeds one half. Compare this choice with always applying the same
learned correction. Correctly predicting a mistake does not guarantee
that the proposed alternative is better.
