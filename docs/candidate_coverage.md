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
