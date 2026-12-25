"""Compare goal representations with identical writing and ranking weights."""

from pathlib import Path

import torch

from checks.purpose_cases import held_out, measure
from checks.purpose_practice import check_split, goal_pairs, practice
from checks.writing_transfer import NEW_GOALS
from haru.goal_memory import GoalMemory, PairedGoals
from haru.practice_batches import PracticeBatches
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.story_compose import compose, load_heads, load_inputs, parser
from haru.story_writing import Request, fit_judge, fit_writer, teacher_batch, weakest_action
from haru.utf8_sampling import utf8_table
from haru.v4_pilot import save_atomic


def evaluate(inputs, writer, judge, table, pairs):
    samples, totals = [], {}
    for split, pair in pairs:
        outputs = [compose(inputs, writer, judge, case.request, table) for case in pair]
        scores = measure(pair, outputs)
        scores["declined"] = sum(out.get("declined", False) for out in outputs)
        counts = totals.setdefault(split, {})
        for key, value in dict(pairs=1, **scores).items():
            counts[key] = counts.get(key, 0) + value
        samples.append(
            dict(split=split, prompts=[case.request.prompt for case in pair], outputs=outputs, scores=scores)
        )
    story = "세미가 수건을 가져왔어요. 세미는 우빈이에게 수건을 줬어요. 마침 수건을 들고 있던"
    probes = {goal: compose(inputs, writer, judge, Request(goal, story), table) for goal in NEW_GOALS}
    return dict(totals=totals, samples=samples, probes=probes)


def run(args):
    args.output.mkdir(parents=True)
    inputs, binding = load_inputs(args)
    rows = practice()
    pairs = list(held_out())
    check_split(inputs.tokenizer, rows, pairs)
    torch.manual_seed(args.seed)
    limit = 960 if args.adaptive else 480
    target = 0.8 if args.adaptive else None
    writer, losses = fit_writer(inputs, rows, steps=limit, copy_word=True, goal_only=True, min_probability=target)
    batches = PracticeBatches(rows, 8, lambda batch: teacher_batch(inputs, writer, batch), stream=True)
    minimum = weakest_action(writer, batches)
    torch.manual_seed(args.seed + 1)
    judge, ranks = fit_judge(inputs, rows, steps=100)
    path = args.output / "heads.pt"
    save_atomic(
        path,
        dict(
            binding=binding,
            goal_pairs=goal_pairs(),
            goal_only=True,
            tokens=writer.token_ids.tolist(),
            writer=writer.state_dict(),
            judge=judge.state_dict(),
        ),
    )
    writer, judge = load_heads(path, inputs, binding)
    table = utf8_table(inputs.tokenizer).to(inputs.device)
    settings = dict(
        binding=binding,
        heads=digest(path),
        seed=args.seed,
        examples=len(rows),
        torch=str(torch.__version__),
        device=args.device,
        writer_steps=len(losses),
        step_limit=limit,
        target_probability=target,
        minimum_probability=minimum,
        judge_steps=len(ranks),
        writer_loss=losses[-1],
        ranking_loss=ranks[-1],
    )
    results = {}
    for name, memory in [
        ("raw", None),
        ("fragments", GoalMemory(row.request.goal for row in rows)),
        ("paired", inputs.goal_memory),
        ("prefixes", PairedGoals(goal_pairs(), task_prefixes=True)),
    ]:
        inputs.goal_memory = memory
        results[name] = evaluate(inputs, writer, judge, table, pairs)
        print(name, results[name]["totals"], flush=True)
    atomic_json(args.output / "report.json", dict(settings=settings, results=results))


if __name__ == "__main__":
    p = parser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--adaptive", action="store_true", help="Check the weakest practice action every ten epochs")
    run(p.parse_args())
