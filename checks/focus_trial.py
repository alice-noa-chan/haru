"""Compare whole requests, a position shortcut and a learned sentence choice."""

import json
from pathlib import Path

from checks.goal_order import pairs
from checks.purpose_cases import held_out
from checks.purpose_practice import check_split, practice
from checks.purpose_trial import evaluate
from checks.writing_transfer import open_requests
from haru.goal_focus import GoalFocus, sentences
from haru.goal_memory import PairedGoals
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.story_compose import load_heads, load_inputs, parser
from haru.utf8_sampling import utf8_table


def examples():
    pairs = []
    for current, past in (("지금은", "처음에는"), ("이제는", "예전에는"), ("현재는", "그때는")):
        for activity in ("공원에서 뛰고 싶어요.", "책을 읽고 싶어요.", "산에 가고 싶어요."):
            pairs.append((f"{current} {activity}", f"{past} {activity}"))
    return pairs


class LastSentence:
    @staticmethod
    def select(text):
        return sentences(text)[-1]


def run(args):
    inputs, binding = load_inputs(args)
    writer, judge = load_heads(args.heads, inputs, binding, task_prefixes=True)
    if not isinstance(inputs.goal_memory, PairedGoals):
        raise ValueError("Use a paired writer checkpoint")
    families = inputs.goal_memory.families
    held = list(pairs())
    check_split(inputs.tokenizer, practice(), held)
    args.output.mkdir(parents=True)
    path = args.output / "focus.json"
    atomic_json(path, GoalFocus.fit(examples()).weights)
    learned = GoalFocus(json.loads(path.read_bytes()))
    table = utf8_table(inputs.tokenizer).to(inputs.device)
    controls = [("whole", None), ("last", LastSentence()), ("learned", learned)]
    results = {}
    single = [case.request.goal for _, pair in held_out() for case in pair] + [r.goal for r in open_requests()]
    for name, selector in controls:
        inputs.goal_memory = PairedGoals(families, task_prefixes=True, focus=selector)
        if name == "learned" and any(selector.select(text) != text for text in single):
            raise ValueError("The scorer changed a single goal")
        results[name] = evaluate(inputs, writer, judge, table, held)
        print(name, results[name]["totals"], flush=True)
    settings = dict(
        binding=binding,
        heads=digest(args.heads),
        focus=digest(path),
        practice_pairs=len(examples()),
        single_goals=len(single),
        device=args.device,
    )
    atomic_json(args.output / "report.json", dict(settings=settings, results=results))


if __name__ == "__main__":
    p = parser()
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
