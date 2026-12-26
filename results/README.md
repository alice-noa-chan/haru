# Results

Machine-readable results for every measurement docs/RESEARCH.md and the project
README quote. `runs/` is excluded from Git because it holds checkpoints and
packed data, which left the documented figures with no checked-in source.

Each file records the seeds, step count, batch size, relation weight, tokenizer,
and full model configuration of every arm, plus per-seed validation losses,
paired deltas, strict pair accuracies, parameter counts, and measured FLOPs.

| File | Produced by | Reported in |
|---|---|---|
| `korean_budget.json` | `checks.korean_budget` | [Training token estimates](../docs/korean_results.md#how-much-data-is-available) |
| `korean_original.json` and `korean_candidates.json` | `checks.korean_sources` | [Original and corrected sources](../docs/korean_results.md) |
| `rule_candidates.json` | `haru.rule_candidates` | [Korean particle and duplicate checks](../docs/korean_results.md) |
| `korean_tokenizers.json` | `checks.korean_tokenizers` | [Same-size vocabulary comparison](../docs/korean_results.md#does-a-broader-vocabulary-help) |
| `cache_branches.json` | `checks.cache_branches` and a replay of `checks.focus_trial` | [Shared prompt check](../docs/dense_checks.md#several-endings-from-one-prefix) |
| `korean_context.json` | `checks.korean_context` | [Full context check](../docs/dense_checks.md#full-context-on-real-text) |
| `haru_story_corpus.json` | `haru.pack_stories`, `checks.pilot_data`, `checks.story_positions` and `haru.v4_pilot --check-only` | [Full local story data](../docs/dense_checks.md#full-local-korean-story-data) |
| `goal_order.json` | `checks.focus_trial` | [Current and former intentions](../docs/goal_order.md) |
| `story_source.json` | `checks.story_source` | [Full local source scan](../docs/models.md#prepare-independent-pilot-samples) |
| `story_purpose.json` | `checks.purpose_trial` and `checks.story_overlap` | [Opposite goals and reworded requests](../docs/story_purpose.md) |
| `haru_100m_recovery.json` | `haru.pilot_restart --profile haru-100m --small` | [CPU recovery check](../docs/dense_checks.md#does-a-100m-checkpoint-restore-both-optimizers) |
| `architecture_comparison_3seed.json` | `compare_architectures.py --scale small --steps 400 --seeds 3` | docs/RESEARCH.md, "Direction test" |
| `architecture_ablation_3seed.json` | `compare_architectures.py --scale small --steps 300 --seeds 3 --ablate` | docs/RESEARCH.md, "The result: row two fired"; README, "Result at compact scale" |
| `architecture_comparison_release.json` | `compare_architectures.py --scale release` (6,000 steps, 3 seeds) | docs/RESEARCH.md, "Release-scale result"; README, "Result at release scale" |
| `architecture_release_ablate_deepsup_6000steps_3seeds.json` | `compare_architectures.py --scale release --ablate --deep-supervision-arms` (6,000 steps, 3 seeds) | docs/RESEARCH.md, "Eight-arm release table" |
| `architecture_release_ablate_combine_6000steps_3seeds.json` | `compare_architectures.py --scale release --ablate --combine` (6,000 steps, 3 seeds) | docs/RESEARCH.md, "Does the combination compose" |
| `korean_benchmarks_v1.1.json` | `evaluate_korean.py runs/haru-v2-binding/transformers` | README, "Korean benchmarks" |
| `korean_benchmarks_v2.0_midtraining.json` | `evaluate_korean.py runs/haru-v2-unfolded/transformers` at 39.6% of the v2.0 budget | README, "Korean benchmarks"; a mid-training probe, not a release score |
| `korean_benchmarks_v2.0.json` | `evaluate_korean.py runs/haru-v2-unfolded/transformers` at the released step 32,500 checkpoint | README, "Korean benchmarks" |
| `korean_benchmarks_v2.0_step31000.json` | the same, at step 31,000; the second of two points used to decide whether more tokens were still buying benchmark accuracy | README, "Korean benchmarks" |
| `korean_benchmarks_minpeter_tiny-ko-20m-base.json` | same harness and task list, run locally on that model | README, "Against other sub-20M Korean models" |
| `korean_benchmarks_minpeter_tiny-ko-20m-sft.json` | same harness and task list, run locally on that model | README, "Against other sub-20M Korean models" |
| `korean_benchmarks_gaon12_haru_1.1.json` | v1.1 re-scored locally through the same harness as the comparison models; reproduces the published v1.1 figures to within 0.0002 per task | README, "Against other sub-20M Korean models" |
| `model_family_comparison.json` | `compare_models.py` over v1.0, v1.1, v2.0 and Tiny-Ko-Stories-35M | README, "Version comparison"; docs/RESEARCH.md, "On narrative text specifically" |
| `decontamination_textbooks.json` | `python -m tools.decontaminate data/textbooks.txt` | data/datasets.md, decontamination log |

The first two ran on CPU with the 8,192-entry tokenizer at reduced model scale
and are direction tests. The two release files ran on GPUs at the full
architecture with the 12,000-entry tokenizer.

The eight-arm file supersedes the three-arm one. Both were run at the same
budget, but only the eight-arm table includes the deep-supervision controls,
and it does not reproduce the three-arm table's compute-matched result.

Step counts, model scale, and tokenizer differ between the architecture files,
so figures may be compared within a file but never across them.

The benchmark and decontamination files are not architecture comparisons. The
first records where a released checkpoint stands against outside models; the
second records how much text a corpus lost to benchmark overlap, which must be
checked before any benchmark score from that corpus is believed.

Regenerating either command overwrites `runs/`, not this directory. Copy a new
result here deliberately, alongside the documentation change that cites it.


## v3 artifacts

v3 implementation and release status are recorded separately from historical
results. `hub_migration.json` records legacy repository revisions and file hashes.
Training logs, throughput, selection and validation artifacts originate in
`runs/haru-v3/` and are copied here only after verification. No untrained v3
checkpoint is presented as a release.
`data_preparation.json` records verified token stream hashes, tokenizer sample
sizes, the one-million-example rule overlay and expected domain exposure. It
contains preparation results; GPU throughput and final model quality are recorded
only after their measurements complete.
