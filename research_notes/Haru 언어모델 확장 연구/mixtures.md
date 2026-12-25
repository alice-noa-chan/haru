# How training data choices transfer as Haru grows

## Can a small run identify a useful mix at a billion parameters?

### Takeaway

Use proxy runs to shortlist mixtures. Check the order again after changing scale, training length or the evaluation target.

### Cited Findings

- RegMix trained 512 proxies with 1M non-embedding parameters for 1B tokens each. Its LightGBM regression achieved a Spearman correlation of 0.9712 for ranking unseen mixtures at 1B parameters and 25B tokens. The result measures validation loss ranking. The 1M label excludes embeddings. [RegMix, Table 2 and Section 4](https://arxiv.org/html/2407.01492v2)
- RegMix-D used checkpoints from proxy training and updated mixture choices with observed target losses. With 128 proxies and five switches, the mean on 13 tasks went from 47.43 ± 0.3 for static RegMix to 48.25 ± 0.1 for online RegMix-D at 1B parameters and 25B Pile tokens. These are standard deviations across five seeds. The 7B model trained on 100B tokens improved from 55.91 to 56.94 with this recipe in a single run. Some individual tasks declined. [Zhao et al., Findings of IJCNLP-AACL 2026, Table 1 and Section 4.3](https://aclanthology.org/2026.findings-aacl.84.pdf)
- A separate study fit loss curves on 412M to 1.4B models. Four 7B models each saw 150B tokens. Median CORE scores were 52 for the standard mix, 53 for uniform sampling, 56 when optimizing mean domain loss and 58 when optimizing validation loss on OpenHermes. Standard sampling won ARC-Challenge. Choosing a target changed the winner. [Scaling Laws for Optimal Data Mixtures, NeurIPS 2025, Tables 1 and 3](https://papers.nips.cc/paper_files/paper/2025/file/bc1d640f841f752c689aae20b31198c1-Paper-Conference.pdf)

### Inferences

- Use the same Korean tokenizer and document splits for a new proxy series. Match the number of training targets within each size. Compare a fixed mix with a staged alternative and record each domain's loss at the same fractions of training.
- Before funding the full run, repeat several candidates including a baseline and a deliberately different mixture at a larger intermediate size. Check rank consistency and the cost of choosing the small model's favorite instead of the larger model's favorite. Repeat close calls with multiple seeds.
- If tokenizers differ, compare bits per character on identical text. Report token counts independently. A frozen output adapter can cheaply expose tradeoffs but cannot validate full pretraining behavior.

### Gaps

- These papers do not establish an optimal story, general Korean, English or Japanese ratio for Haru. Reproducing hundreds of proxy runs would itself require a budget. A small hand-selected sweep is an adaptation of the idea.

## How should Haru protect stories when learning general Korean?

### Takeaway

Measure retention and adaptation separately. Include real task outcomes when deciding how much old data to replay.

### Cited Findings

- Data Mixing Laws tested continual training on Pythia-70M using Pile and Python mixtures. Four 10B-token runs let the researchers estimate a mixture that preserved Pile loss while improving Python. Their separate 1B, 100B-token RedPajama pretraining result concerned validation performance on the Pile. These experiments support different claims. [Data Mixing Laws, ICLR 2025, Figures 9 and 10](https://proceedings.iclr.cc/paper_files/paper/2025/file/cc84bfabe6389d8883fc2071c848f62a-Paper-Conference.pdf)
- Replay on Demand uses a reference model to score learnable new examples and oversamples old examples whose loss has grown. In legal adaptation of Nemotron-12B, validation loss increase dropped from 0.125 to 0.071 at similar adaptation compared with 10% replay. Task forgetting fell from 6.7 to 4.9 points. Training token budgets were matched, but scoring candidates cost extra. [Replay on Demand, September 2026 preprint, Sections 3 and 4.1](https://arxiv.org/html/2609.40089v1)
- A curriculum from Qwen3.5-4B transferred to Qwen3.5-35B-A3B, a mixture-of-experts model with about 3B active parameters. Compared with 32% fixed replay on German, adaptation loss went from 1.753 to 1.751 and validation forgetting from 0.027 to 0.024. Task forgetting worsened from 0.044 to 0.050. Lower was better for all three. [Replay on Demand, Table 1 and Appendix B](https://arxiv.org/html/2609.40089v1)
- The local Large readout experiment reduced textbook loss by 12.1% but raised story loss by 1.9%. The strict fact score stayed at 2/48. [Haru shared test measurements](../../results/haru_large_domain_shared.json)

### Inferences

- Keep the original checkpoint as the reference. Score its loss on a training-only story replay pool, then prioritize examples with higher loss after adaptation. Keep an equally sized random replay baseline and report the extra scoring time.
- Select settings using unseen validation documents, a predefined limit on story regression and a minimum paired-fact score. Keep the final comparison passages separate. Show tradeoffs when no setting meets all criteria.

### Gaps

- A lower story loss cannot verify creativity or instruction following. Native Korean readers still need to judge coherent continuations and constraints on fresh prompts. The cross-scale replay preprint does not establish the same effect on dense 100M models.

## How should limited Korean data be reused?

### Takeaway

Track unique data and repetitions per source at each scale. A single permanent target percentage can drive excessive reuse as the token budget grows.

### Cited Findings

- Across over 2,000 runs, a May 2026 preprint studied 101M to 805M non-embedding parameters. Its multilingual examples used German, French and Swahili with English. Mixed training sometimes tolerated 15 to 20 passes over scarce data. The best repetition level varied with model size, data availability and compute. [Scaling Laws for Mixture Pretraining Under Data Constraints, Sections 3 and 4](https://arxiv.org/html/2605.12715v1)

### Inferences

- For each source, divide scheduled token draws by available unique tokens after filtering. Compare this exposure with validation trajectories and memorization checks. Recalculate when changing tokenizer or token budget.

### Gaps

- The reported repetition levels are neither a Haru target nor a safety threshold. Korean text and billion-parameter dense models require direct validation.
