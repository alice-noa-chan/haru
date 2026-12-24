# Can a second final block improve a frozen Sora pilot?

Run the first ten dense blocks once. Block 11 produces the original
draft. A separate causal block receives the same input and makes its
own prediction over all 8,192 tokens. It shares the frozen embedding.
It never reads the draft or receives a list of candidate answers.

Initialize the peer from the last block. Copy attention and normalization
weights. Keep the 192 feed-forward channels with the largest output
column norms. Copy the corresponding gate and value rows together.
Train the copy independently with ordinary next-token loss. The pilot
gives the initial weights. It does not provide teacher targets.

Reuse the same peer block for each refinement. Before repeating, average
the previous result with the original input to limit residual growth.
Use the existing causal SDPA path. Only the final peer prediction needs
a vocabulary projection when running one effort at inference.

Compare a single-pass control and a model trained at one, two, four
and eight passes. Both see the same tokens in the same order. More
passes cost extra computation. Compare the two heads at one pass to
separate the training schedule from extra inference work. The main
question is whether two passes plus a learned decision beat the original
draft on English words absent from the visible prefix. Check all tokens,
public questions and generation separately before changing defaults.

## Fit the two peers

```sh
python -m haru.peer_fit --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/peer-lab/1337
```

Repeat every command with 1338 in both paths. Use the first 1,024
training windows left after the pilot shuffle. Each batch has four
windows of 128 targets. The control always runs once. The other peer
cycles through one, two, four and eight passes. Only the last pass
in each update receives a prediction loss. Both optimizers use AdamW
at 0.001 with gradient clipping at 1. Compare checkpoints after 256
updates. Logged losses describe individual batches.

## Decide whether to use the second prediction

Compare confidence, top-two gaps, agreement, cross-scores, entropy
and both directions of KL divergence. Include the number of passes.
Only the two vocabulary distributions and the pass count enter the
decision. Each token has its own decision.

The default decision can keep the draft or move its logits 25% toward
the peer. A separate contrast experiment also allows moving 25% away
from it. The gate estimates the gain in target log probability from
each action. The draft has gain zero. If no allowed gain is positive,
keep the draft. The final distribution uses the entire vocabulary.

## Fit the decision

```sh
python -m haru.peer_decision --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/peer-lab/1337
```

Use the next 256 unused training windows after the 1,024 peer windows.
Allocate equal numbers to each positive depth. Compute the realized
change in log probability for each direction using the true next token.
Fit expected gains with squared error for six shuffled epochs. The gate
never receives the correct token as an input. Save the peer hash with
the decision weights to prevent mixing incompatible checkpoints.

## Generate with the peer

```sh
python -m haru.inference --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --peer runs/peer-lab/1337 --effort medium --max-new-tokens 12 --prompt "The scientists used a telescope to study the"
```

The folder must contain `repeat.pt` and its matching `decision.pt`.
Use none for original dense generation. Low, medium, high and xhigh
run one, two, four and eight peer passes. The CLI uses the keep-or-accept
gate. Contrast is an evaluation control. The peer cannot run with
another optional reviewer.

## Evaluate real English predictions

```sh
python -m haru.peer_measure --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/peer-lab/1337
```

Shuffle validation rows with NumPy seed 671. Take rows 6000 through
6127 and score 128 targets per row. Mark a target as absent if its
token ID never occurs in the visible prefix, including the first word.
This is a tokenizer-level test. New subword tokens can appear within
a familiar word. All methods use the same draft and target positions.

The once rows use the single-pass training control. Peer rows use the
recurrent head alone. Mix rows always move the draft one quarter toward
the peer. Gate rows can also keep the draft. Signed rows can additionally
move away. The number after each name gives the pass count. Report
the paired standard error over windows.

## Recheck the separate public sample

```sh
python -m haru.peer_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/peer-lab/1337 --exclude runs/haru4-data/exclude
```

Use the same separate 512 validation questions as the
[context review experiment](context_results.md). There are 128 questions
from each of ARC Easy, PIQA, ARC Challenge and HellaSwag. Compare
one and two passes with the frozen control and the original pilot.
Divide each option's summed log probability by its character count.
The accepted count records how many answer tokens used a nonzero
peer contribution. This is a local comparison on a reused sample.

The two-pass fixed blend gained three and five correct answers in
the 512-question screen. Repeat the command with `--replicate` to
score only dense and that blend on the earlier 640 questions. Keep
the peer weights, two passes, 25% blend and scoring rule unchanged.
The two samples are disjoint for this comparison. Earlier experiments
have used both samples, so neither is a fresh leaderboard evaluation.

## Check short greedy continuations

```sh
python -m haru.peer_generation --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/peer-lab/1337
```

Use the first 16 prompts from the earlier context review test.
Generate up to 16 new tokens per prompt with dense and medium.
Count repeated four-token sequences within each continuation and
how often the continuation changes. This small diagnostic cannot
estimate the quality of long writing. It uses shorter continuations
than the earlier context review experiment.
