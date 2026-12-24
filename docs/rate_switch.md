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
