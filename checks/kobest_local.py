"""Run all five KoBEST tasks from pinned local test files with lm-eval."""

import argparse
from importlib.metadata import version
from pathlib import Path

import torch

from checks.release_validation import sha256
from evaluate_korean import CHANCE_LEVEL, KOBEST_TASKS, build_harness_model
from haru.runtime import atomic_json

REVISION = "a5ea15e3ac77ed694b79f6204eb31889a2ba989f"
TESTS = {
    "boolq": (1404, "e6fb1bceab2e3e132119e7ce23d98c38e7700ce38bd0d00ec4f26c9a07d6b583"),
    "copa": (1000, "2912f4055e3fb170b94d0c25fef09a2015b5c61d99a1b6355d276d1099bd9f79"),
    "hellaswag": (500, "4e4a21822a18c8fa181a158ba1aaca8a28d6085b2b91861577d633a099997346"),
    "sentineg": (397, "0fe36f1348039878945a276ce84f87949b9d8ca6f21b375b94e156fbab1753fc"),
    "wic": (1260, "4cfe0308d434cf9935d29768de0a5ce6ff811b4095fecc26a95c01b5cb5ca0ec"),
}


def task_config(task, folder):
    import lm_eval
    from lm_eval.utils import load_yaml_config

    name = task.removeprefix("kobest_")
    path = (folder / f"{name}.jsonl").resolve()
    if sha256(path) != TESTS[name][1]:
        raise ValueError(f"Wrong KoBEST test file for {name}")
    config = load_yaml_config(str(Path(lm_eval.__file__).parent / "tasks" / "kobest" / f"{task}.yaml"))
    config.update(
        dataset_path="json",
        dataset_name=None,
        dataset_kwargs={"data_files": {"test": str(path)}},
        training_split=None,
        validation_split=None,
        num_fewshot=0,
        metric_list=[dict(metric="acc", aggregation="mean", higher_is_better=True)],
    )
    return config


def summary(scores):
    if set(scores) != set(KOBEST_TASKS):
        raise ValueError("All five tasks are required")
    for key, row in scores.items():
        if row["n"] != TESTS[key.removeprefix("kobest_")][0] or not 0 <= row["accuracy"] <= 1:
            raise ValueError(f"Incomplete or invalid score for {key}")
    return dict(
        dataset="skt/kobest_v1",
        revision=REVISION,
        lm_eval=version("lm_eval"),
        examples=sum(row["n"] for row in scores.values()),
        macro_accuracy=sum(row["accuracy"] for row in scores.values()) / len(scores),
        chance=sum(CHANCE_LEVEL.values()) / len(scores),
        tasks=scores,
    )


def run(folder, data):
    import lm_eval
    from lm_eval.api.task import ConfigurableTask

    torch.set_num_threads(4)
    lm = build_harness_model(folder, "cpu", 8)
    lm.model.config.use_cache = False
    scores = {}
    for task in KOBEST_TASKS:
        benchmark = ConfigurableTask(config=task_config(task, data))
        result = lm_eval.evaluate(lm=lm, task_dict={task: benchmark}, log_samples=False, bootstrap_iters=0)
        scores[task] = dict(accuracy=result["results"][task]["acc,none"], n=result["n-samples"][task]["effective"])
        print(task, scores[task], flush=True)
    return {**summary(scores), "weights_sha256": sha256(folder / "model.safetensors")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    atomic_json(args.output, run(args.folder, args.data))
