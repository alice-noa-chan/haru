# How much advice should Sora take?

Freeze the original two dense pilots and their peers. Run the same peer twice
for each token. Mix its logits into the draft at 0%, 12.5%, 25%, 50%, 75% or
100%. This isolates edit strength from the [depth experiment](peer_route_results.md).
The existing medium gate can only pick 0% or 25%.

## Plan before scoring

Fit on the same 32,768 training targets per seed as the depth experiment.
Keep training outcomes in a separate file. Only predictions are available to
the decision rule. Compare all fixed strengths, the existing gate and four
ways to select the strength with the best predicted loss reduction.

- Free allows any change.
- Balanced allows a new winner if its predicted chance of fixing an error
  exceeds its chance of losing a correct answer.
- Protected is the primary test. Require the first chance to exceed 1.25
  times the second. This gives extra weight to preserving correct drafts.
- Locked always preserves the original winner.

Keep dense as the default. To qualify for further tests, protected must fit
under 20 million parameters, lower mean negative log likelihood (NLL) versus
dense, fix more errors than it causes and lose no more correct answers than
the existing gate. Require all conditions on each seed, separately on the
pooled development rows and the new May rows. Other policies are diagnostic.

## Data

Run `python -m haru.blend_data` with the same paths as the depth evaluation
and a fresh output folder per seed. The three development sources each
provide 32 windows of 256 targets. They have been used for earlier decisions.
The [new May panel](../results/blend/panel.json) starts at document 768 in
the evaluation-only file. The 13-token overlap screen removed 33 of 192
candidates. Take the first 128 survivors. Their hosts are distinct and
absent from the three earlier May panels. This is another slice of the same
crawl. It cannot establish generalization to another time period.

## Learn from training rows only

Run `python -m haru.blend_fit runs/blend-1337` and repeat for 1338.
The command reads only the training tensors and their manifest. Two linear
models use 44 parameters in total. Both use ridge regression with penalty
0.05 on standardized features clipped to five standard deviations.

The first model predicts how much loss the full edit would save.
Let p and q be draft and peer probabilities. Add KL(p || q) to the observed
saving and divide by the square root of the sum of both KL directions
(floor the divisor at 0.01). Reverse this transformation at prediction time.
For weight w, multiply the predicted saving by w and subtract the difference
between the mixed log normalizer and the interpolated endpoint log normalizers.
That difference is known exactly from the logits. Ties favor less editing.

The second model uses only training examples where the winner changes.
It estimates how often the new and old winners are correct, with each
token's weight split equally among its proposed changes. Clamp the two
estimates to [0, 1]. These are regression estimates without a calibration
guarantee. The live `PeerBlend` takes only draft and peer logits. It still
needs two peer passes and evaluates six candidate distributions.

## Evaluate the frozen rule

Run `python -m haru.blend_eval runs/blend-1337` and repeat for 1338.
The parameter count replaces the old gate with the two new predictors.
The original gate is a control. Each report lists strengths in increasing
order. A change from one wrong answer to another counts as a change only.
The paired standard error uses window means. Read the training split as a
fit diagnostic. Only development and May determine the result.

## Check for overfitting after the first comparison

Run `python -m haru.blend_check runs/blend-1337` and repeat for 1338.
Hold out every fourth training window in turn. Fit on nested subsets of 48,
96 and 192 of the other windows, using the same fold order for both seeds.
Each size predicts all 32,768 targets once outside its fit. This separates
windows. It does not enforce document separation or retrain the dense pilot.

For a second control, keep each window's histogram of edit strengths and
assign those strengths randomly to positions within that window. Calculate
the exact expected loss and correct count by weighting each strength's
window average by its frequency. This measures whether the placement of
edits helps. The shuffled control does not enforce the protection rule.
Report uncertainty across windows. Overlapping training folds make those
standard errors descriptive. This diagnostic cannot change the original
[decision](peer_blend_results.md).

## Separate source and context effects

Run `python -m haru.blend_transfer runs/blend-1337` and repeat for 1338.
Fit the protected rule on 128 pilot windows and separately on 115 education
plus 13 June windows. Compare both with the original 256-window fit. Keep
the base and peer frozen. Each validation source uses the same rows for all
three fits. Score the first 128 targets separately because that matches the
training length. The second half keeps its full prefix. These are exploratory
checks on already scored rows. Do not use them to pick a new default.
