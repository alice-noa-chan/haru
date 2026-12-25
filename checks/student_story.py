"""Train the matched Haru student using the selected Large story checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from checks.main_story import monitor, verify
from checks.release_validation import evaluate, selected, sha256
from haru.runtime import atomic_json
from haru.story_distill import StoryDistillation, tokenizer_parts
from haru.v4_pilot import parser, read_rows, run

STUDENT_DATA = Path("runs/haru-v4-screened")
TEACHER_DATA = Path("runs/haru-screened")
TEACHER = Path("runs/haru_large-main")
OUTPUT = Path("runs/haru-student")
TEACHER_SHA = "131b7c2dffe7bb116b755b17c1bd4eb2b574da97504de60a680ef8e5d84f6962"


def prepare(device):
    digest = sha256(TEACHER / "best.pt")
    if digest != TEACHER_SHA:
        raise ValueError("Expected the selected Large v4 checkpoint")
    teacher, meta, report = selected("haru_large", TEACHER_DATA, TEACHER)
    student_meta = json.loads((STUDENT_DATA / "manifest.json").read_bytes())
    if student_meta["screen_sha256"] != meta["screen_sha256"]:
        raise ValueError("Expected the same screening decisions")
    return StoryDistillation(
        teacher.to(device),
        read_rows(STUDENT_DATA, student_meta, "train"),
        read_rows(TEACHER_DATA, meta, "train"),
        tokenizer_parts(STUDENT_DATA, TEACHER_DATA),
        dict(
            teacher_sha256=digest,
            teacher_tokenizer=meta["sha256"]["tokenizer.json"],
            teacher_train=meta["sha256"]["train.bin"],
            teacher_update=report["monitor"]["best_update"],
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    options = p.parse_args()
    if options.resume and not options.execute:
        p.error("Use --resume with --execute")
    if options.execute and (options.device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Use a BF16 GPU for the full student run")
    questions = json.loads(Path("runs/scale/haru-questions.json").read_bytes())
    args, plan = verify(STUDENT_DATA, OUTPUT, questions, options.resume)
    args.device = options.device
    if shutil.disk_usage(OUTPUT.parent).free < 4 * 2**30:
        raise RuntimeError("Allow space for the student weights and recovery snapshots")
    kd = prepare(options.device)
    print(json.dumps(kd.identity), flush=True)
    if not options.resume:
        check = parser().parse_args([*plan["flags"], "--check-only", "--check-longest", "--device", options.device])
        if options.device == "cpu":
            check.batch = check.microbatch = 2
        print(json.dumps(run(check, distillation=kd)), flush=True)
    if not options.execute:
        return
    run(args, on_checkpoint=monitor(OUTPUT, questions), distillation=kd)
    validation = evaluate("haru", OUTPUT, STUDENT_DATA, options.device)
    atomic_json(OUTPUT / "validation.json", validation)
    print(json.dumps(validation), flush=True)


if __name__ == "__main__":
    main()
