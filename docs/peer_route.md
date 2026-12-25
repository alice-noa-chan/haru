# Decide how much peer computation to request before the first pass

See the [routing results](peer_route_results.md) for accuracy, loss,
real CPU timings and the comparison of three training targets.

Use the original frozen [peer](peer.md) and its accept-or-keep gate.
The [scratch experiment](peer_training.md) needed an initial pass to
judge the advice. Here the dense draft alone can request zero, one,
two, four or eight passes. The effort setting is an upper bound.
The model can keep its draft even after computing advice.

## Collect training examples

For each seed use 128 original-source training rows starting at
offset 8,160 of the unused pilot shuffle. Add 115 education rows
and 13 June web rows from their training files. Take the first
128 targets in each row. Verify the base, peer, gate and original
tokenizer. Do not change those weights.

```sh
python -m haru.route_data --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --peer runs/peer-lab/1337 --education runs/education-extra --recent runs/recent-2026-25 --output runs/route-1337
```

Set both `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to four.
Repeat with 1338 in all paths. Use a new output folder. The stored
features describe the draft confidence, probability gaps, entropy,
current input token and hidden state change at the final block.
The correct next token is used only to label outcomes. Record
the gated loss at each allowed depth against that same token.
Computing every outcome for research costs more than routing a
single generation request.

## Decision before validation

Fit a linear estimate of the loss reduction from each gated depth
relative to no advice. Use standardized features clipped at five
standard deviations and a ridge penalty of 0.05 per target.
Subtract 0.0002 per requested pass before choosing the best score.
Keep the draft when all scores are nonpositive. For comparison,
also report decisions with no cost penalty.

The primary setting allows up to eight passes. Compare it with
dense and fixed medium, which always runs two peer passes.
Require lower mean loss than dense on both seeds and no more
loss than fixed medium while requesting fewer than two passes per
target on average. Check real execution time separately. Reuse
the [three development panels](fresh_long.md) and reserve different
May hosts for an additional check. Keep the default unchanged
unless the result transfers.

For the separate web panel use the [May preparation command](fresh_long.md#independent-may-web-check)
with `--start-document 256` and a new output file. This offset
counts documents in file order before checking token length.
The previous panel ends at document index 153. Check both lists
of host IDs for disjointness before scoring.

## Fit and bind the router

Run `python -m haru.route_fit --output runs/route-1337` and repeat
for seed 1338. Fit all four gains on each training token. Only
the ten inputs and the five losses are needed for the regression.
The intercept has no penalty. The layer adds 44 parameters. Store
the hashes of the original pilot, tokenizer, recurrent peer, gate
and training examples with its weights.

## Replay decisions

Run the collection command with `haru.route_eval` as the module and add
`--may D:/datasets/sora-pilot-public/ultra-fineweb-2026-21-hq-p0001-eval-only/english-eval-only.jsonl`.
The [additional panel](../results/route/may-panel.json) uses 128
distinct May hosts outside the previous sample. Of 192 candidate
windows, 19 shared a 13-token sequence with the training files.

The development result pools 32 windows from each of three sources.
The separate May check has 128 windows. Each window has 256 targets.
A paired error uses the mean loss difference in each window.
The shuffled comparison uses the exact expected loss of randomly
reassigning the same depth counts to the same tokens. It controls
for average requested passes. It is an offline comparison only.
Causal attention can make the actual cost of processing a batch
different from the sum of token requests.

## Generate with a depth ceiling

```sh
python -m haru.inference --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --peer runs/peer-lab/1337 --peer-router runs/route-1337 --effort xhigh --max-new-tokens 12 --prompt "The scientists brought a telescope to"
```

This opt-in path predicts only the final position of each prefix.
The dense trunk always runs. A zero decision skips the entire peer.
Group prefixes with the same positive request and run their peer
block exactly that many times. A selected pass still reads the
full prefix. The original acceptance gate can keep the draft.
Omit `--peer-router` for fixed-depth peer generation. Effort
`none` skips both the router and the peer.

## Check real generation cost

Run the training data command with `haru.route_bench` as the module
on an otherwise idle CPU. Take 16 prefixes per development source,
each 128 tokens long. Count actual calls to the peer block with a
temporary hook, then remove the hook. Compare the routed logits
with the fixed effort that calls the peer the same number of times.

Time one prediction at a time with no KV cache, rotating method
order across prefixes and four rounds. Report the median of the
four round means. Times include the dense prefix and peer decisions.
They exclude file loading, tokenization, model checks and sampling.
This test measures this machine's decoding path. It does not
measure batched throughput or GPU latency.

## Check a different training target on new hosts

Keep the training features, ridge penalty, effort ceiling and pass
cost unchanged. Fit two alternative rules. The error rule predicts
how often advice turns a wrong answer into a correct one minus the
reverse. The joint rule adds the zero-or-one error to next-token
loss with coefficient one. Both use only the original training labels.

Use the May preparation command with `--start-document 512`. Reserve
128 hosts outside both earlier panels. Use the same command as the
routing evaluation with `haru.route_confirm` as the module.
Require more correct tokens than dense, no increase in loss and
fewer than two average passes on both seeds. Do not tune the rules
on these answers. Report separately how many errors any allowed
depth could have fixed and how many correct answers any depth
could have lost. These counts use the answers after evaluation.

## Identify where suggestions disappear

Use `haru.route_audit` with the confirmation arguments. Keep the
same peer, data and four depths. Count how often the raw peer,
the 25% blend and the gated output could fix a dense error or
spoil a correct prediction. For each stage count a target once
across depths. The blend can make a third token win even when
neither individual prediction favored it most. Report raw-only
and blend-only corrections separately. This reuses the confirmation
data for diagnosis and makes no new model selection.
