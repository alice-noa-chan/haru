# Reduce the AdamW rate after the early advantage

The [constant-rate pilots](long_rate.md) made faster early progress at
0.0012. Start each branch at update 1,280 with its original optimizer
and scaler state. Change only AdamW to 0.0008 from update 1,281.
Keep the original Muon rate, token order and validation rows.

Copy the saved step-1,280 file to a new folder as `resume.pt`. Use a
different folder for each seed and keep the original files unchanged.
A constant-rate checkpoint can change schedules only at the specified
boundary. Once saved, the new schedule must match on every resume.

```sh
python -m haru.v4_pilot --profile sora --data clean --output switch-1337 --seed 1337 --device cuda --batch 64 --updates 6104 --warmup 40 --eval-rows 1024 --muon-lr 0.01 --lr 0.0012 --checkpoint-every 320 --resume --switch-after 1280 --later-lr 0.0008 --stop-after 1920
```

Repeat with seed 1338. Compare step 1,600 and step 1,920 against both
constant-rate histories. Continue the branch if both seeds improve
validation NLL by at least 0.01 over the better control at step 1,920.
This measures English next-token prediction only.

## Local diagnostic when no T4 is available

Use the original model and optimizer states twice. Compare eight new
updates on the same 512 rows in CPU FP32. Each update accumulates
gradients over 16 groups of four windows. Score the first 128 validation
windows after one, four and eight updates. The two arms use the same
CPU implementation and omit FP16 scaling.

```sh
python -m haru.switch_check --data clean --start rate-1337/step1280.pt --output check-1337.json
```

Compare only within this experiment. It cannot replace the longer T4
experiment or be spliced into the historical FP16 loss curves.

## Immediate CPU results

Colab did not allocate a GPU for this follow-up. Both local runs used
the saved optimizer states from step 1,280. Each arm processed another
131,072 targets. Each evaluation used 32,768 targets. Numbers below
are switched minus constant 0.0012. See the
[window losses and checksums](../results/links/switch.json).

| Updates after switch | NLL change 1337 | NLL change 1338 | Net correct 1337 / 1338 |
| ---: | ---: | ---: | ---: |
| 1 | -0.000191 | +0.000120 | +11 / +11 |
| 4 | -0.001558 | -0.000895 | +3 / -6 |
| 8 | -0.003995 | -0.003334 | +29 / -12 |

After eight updates 108 and 104 of 128 windows improved. Both seeds
show a small early loss benefit, but their changes in correct token
counts disagree. The 640-update comparison remains unmeasured.
Keep the reference schedule unchanged.
