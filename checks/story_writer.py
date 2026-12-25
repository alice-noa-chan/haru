"""Train small writing and selection heads, reload them and test free generation."""

from pathlib import Path

import torch

from checks.writing_data import check_split, demonstration, practice, scenes
from haru.goal_memory import GoalMemory
from haru.runtime import atomic_json
from haru.story_compose import compose, load_heads, load_inputs, parser
from haru.story_writing import fit_judge, fit_writer
from haru.utf8_sampling import utf8_table
from haru.v4_pilot import save_atomic


def assess(scene, output):
    targets = set(scene.answers())
    complete = {r["text"] for r in output["endings"] if r["stopped"]}
    selected = output["pick"]
    matched = len(complete.intersection(targets))
    return dict(
        owner=output["actor"] == scene.actor,
        valid_attempts=matched,
        both=matched == 2,
        picked=selected is not None and output["endings"][selected]["text"] in targets,
    )


@torch.inference_mode()
def judge_check(inputs, judge, scene):
    """Probe selection on known alternatives independently of what the writer produced."""
    wins = []
    for plan in (0, 1):
        row = demonstration(scene, plan)
        proposals = [(row.actor, row.body), *row.alternatives]
        features = inputs.judge_inputs(scene.request, proposals)
        scores = judge(*(x[None] for x in features))[0]
        wins.append((scores[0] > scores[1:]).tolist())
    return wins


def evaluate(inputs, writer, judge, held, transitions):
    records = []
    decisions = []
    for scene in held:
        output = compose(inputs, writer, judge, scene.request, transitions)
        decisions.extend(judge_check(inputs, judge, scene))
        records.append(
            dict(
                prompt=scene.request.prompt,
                expected=scene.answers(),
                output=output,
                metrics=assess(scene, output),
            )
        )
    summary = {k: sum(r["metrics"][k] for r in records) for k in records[0]["metrics"]}
    summary["requests"] = len(records)
    summary["pairs_both"] = sum(
        a["metrics"]["both"] and b["metrics"]["both"] for a, b in zip(records[::2], records[1::2], strict=True)
    )
    control = dict(comparisons=len(decisions), all=sum(map(all, decisions)))
    for key, column in zip(("actor", "goal", "item"), zip(*decisions, strict=True), strict=True):
        control[key] = sum(column)
    return dict(summary=summary, judge=control, samples=records)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs, binding = load_inputs(args)
    examples = practice()
    if args.goal_memory:
        inputs.goal_memory = GoalMemory(row.request.goal for row in examples)
    sets = {name: list(scenes(name)) for name in ("familiar", "combination", "paraphrase")}
    for split in ("combination", "paraphrase"):
        check_split(inputs.tokenizer, examples, sets[split])
    torch.manual_seed(args.seed)
    writer, losses = fit_writer(
        inputs, examples, steps=360, copy_word=args.copy_word, goal_only=args.goal_only, stream=args.stream
    )
    torch.manual_seed(args.seed + 1)
    judge, ranks = fit_judge(inputs, examples, steps=100, stream=args.stream)
    settings = dict(
        binding=binding,
        seed=args.seed,
        stream=args.stream,
        copy_word=args.copy_word,
        goal_only=args.goal_only,
        goal_memory=args.goal_memory,
        judge_seed=args.seed + 1,
        examples=len(examples),
        torch=str(torch.__version__),
        device=args.device,
        writer_steps=len(losses),
        judge_steps=len(ranks),
        writer_parameters=sum(p.numel() for p in writer.parameters()),
        judge_parameters=sum(p.numel() for p in judge.parameters()),
    )
    args.output.mkdir(parents=True)
    path = args.output / "heads.pt"
    save_atomic(
        path,
        dict(
            binding=binding,
            goal_only=writer.goal_only,
            goals=inputs.goal_memory.goals if inputs.goal_memory else [],
            tokens=writer.token_ids.tolist(),
            writer=writer.state_dict(),
            judge=judge.state_dict(),
        ),
    )
    writer, judge = load_heads(path, inputs, binding)
    transitions = utf8_table(inputs.tokenizer).to(inputs.device)
    training = dict(
        first_epoch=sum(losses[:6]) / 6, last_epoch=sum(losses[-6:]) / 6, first_ranking=ranks[0], last_ranking=ranks[-1]
    )
    print(training, flush=True)
    results = {}
    for split, held in sets.items():
        results[split] = evaluate(inputs, writer, judge, held, transitions)
        print(split, results[split]["summary"], results[split]["judge"], flush=True)
    atomic_json(args.output / "report.json", dict(settings=settings, training=training, results=results))


if __name__ == "__main__":
    p = parser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--stream", action="store_true", help="Recompute each feature batch instead of retaining it")
    p.add_argument("--copy-word", action="store_true", help="Learn when to repeat a word from the story")
    p.add_argument("--goal-only", action="store_true", help="Hide actor and object identities from the plan")
    p.add_argument("--goal-memory", action="store_true", help="Retrieve practice goals from shared Korean fragments")
    run(p.parse_args())
