# Local Haru prompt comparison

Use the original dense checkpoints under runs. A positive effort needs
a separate review module. The released tokenizer and base tensors stay
unchanged. The existing pilot reviewer belongs to a different checkpoint.

After a full training pass, the default unused-row sampler cannot supply
another review set. Use the explicit training replay option. It checks
the original shuffle hash and draws without replacement only from rows
used in the base training schedule. Neither validation nor test rows
enter the reviewer fit.

```sh
python -m haru.train_reasoning --profile haru --base runs/haru-main/best.pt --data runs/haru-v4-screened --output runs/prompt-review/haru --updates 120 --batch 4 --seed 42 --replay-train
```

For the student, use the same profile and tokenizer with
runs/haru-student/best.pt and a distinct output folder. For Large, use
the haru_large profile, runs/haru_large-main/best.pt and runs/haru-screened.
The loader checks the base and tokenizer hashes before applying the
review weights. A short review fit is experimental.

For fixed efforts, the local generator caches the keys and values of
each extra pass separately. Adaptive stopping still recomputes the
prefix. Use `--no-cache` to check a prompt without incremental decoding.
