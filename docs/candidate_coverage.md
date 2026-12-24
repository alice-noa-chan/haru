# Can earlier blocks supply missing candidates?

The [value reviewer](value_results.md) keeps the final block's top
16 tokens. An edit cannot help a true answer outside that list.
Test the potential of adding guesses from blocks 4, 7 and 10 before
spending training time on a new reviewer.

```sh
python -m haru.candidate_coverage --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/value-lab/1337
```

Repeat with 1338 in both paths. Use rows 7168 through 7295 of
validation shuffle 671, beyond both value slices. Each row gives
128 targets. Apply the same final normalization and tied embedding
to each earlier block. Take its 16 highest scores. Merge those
tokens with the dense top 16 and remove duplicates at each position.
Compare with the same number of guesses from the final block alone.
Also merge all three lists together. Count targets already covered
separately from new hits. An absent token has not appeared in the
visible part of the window.

This is an upper bound on what a perfect selector could recover.
A hit says the list contains the true token. It says nothing about
whether a trained selector would rank that token first. The matched
comparison controls list size. Extra vocabulary projections still
cost compute.

## Results

Each cell gives seed 1337 followed by seed 1338. The dense top 16
already contained 11,478 / 11,413 out of 16,384 targets. The remaining
4,906 / 4,971 targets are the opportunity for a larger list. See
[1337](../results/value/coverage-1337.json) and
[1338](../results/value/coverage-1338.json).

| Earlier blocks | Mean union size | Extra hits from union | Extra hits from equal-size dense list |
| --- | ---: | ---: | ---: |
| 4 | 27.52 / 27.54 | 195 / 208 | 881 / 886 |
| 7 | 26.32 / 26.38 | 213 / 254 | 822 / 824 |
| 10 | 21.84 / 22.39 | 303 / 343 | 518 / 548 |
| All three | 32.00 / 32.00 | 408 / 430 | 1,135 / 1,146 |

With all three blocks the union found 137 / 157 targets that the
matched dense list missed. The dense list found 864 / 873 that the
union missed. For tokens absent from the visible prefix, the union
added 325 / 354 hits and the dense expansion added 978 / 992.

Start the next ranking comparison with the final block's top 32.
The matched dense list had a variable size at each position, so
the figures above are not scores for a fixed list of 32. Keep the
existing top 16 as the control. These measurements address which
tokens to include. Earlier layers may still help score them.
