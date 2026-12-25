# Does the requested outcome change the ending?

The first writing trial could use the right object and still choose
the opposite action. In one example the request asked for more light
and the ending blocked the window. This check fixes the people, the
material, the handoff and the topic within each pair. It changes the
desired outcome. The two tasks involve admitting or blocking something
at a window and displaying or hiding an object.

There are eight direct pairs and eight reworded pairs. Both uses of
each topic are tested after a handoff and after a refusal. The actor
can change between pairs. It stays fixed within each pair.

Each request has two reference actions. The strict pair metric requires
four exact complete endings. The selected-pair metric requires one
correct pick for each direction. The opposite count records exact
matches to the other direction. A paraphrase can miss both reference
sets, so a low opposite count alone does not establish success.

The document audit in `checks.story_overlap` includes all 32 paired
requests and the five open requests used by both writing trials.
Run it on both the pilot and the intended training data. A clean result
only rules out complete normalized prompt matches.

## Practice both outcomes

Run this experiment with a frozen decoder and a matching pointer.
Choose a fresh output directory for each seed.

```text
python -m checks.purpose_trial --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --pointer runs/story-copy-latest/pointer.pt --output runs/purpose-41 --seed 41
```

The 64 demonstrations cover 16 goals, two handoff outcomes and two
plans. Each wrong direction used by the judge is correct for another
request with the same story. The split check excludes evaluation
goals, prompts and actor-free endings, including the judge's foils.
The eight action phrases are deliberately shared. This tests when
to use a known action. It cannot measure invention.

The experiment saves a separate writer and judge. It reloads the same
weights for raw goal embeddings and for fragment retrieval. Both see
the original story and goal in the decoder. Five earlier open requests
are recorded separately for inspection.

## Separate the task from the direction

The saved purpose heads also include the 16 goals grouped into pairs.
This adds supervision about which requests are related. For each task
we count the words and two- or three-syllable fragments in its examples.
For direction we subtract the counts for the second side from the first
side across all pairs. Each side has the same number of examples. A
shared topic contributes zero to this difference. A short word such
as `안` can contribute even if it has only one syllable.

At inference the task with the largest overlap wins. Only terms of
at least two syllables vote for a task. The sign of the
direction score selects one of its first two practice goals. The writer
and judge use that goal vector. The decoder still reads the original
request. A tie on either decision leaves the endings empty and sets
`declined`. Such requests count as failures. Older heads keep their
original behavior. This classifier has four possible outcomes and
cannot detect every request outside that set.

The fourth comparison limits task evidence to the first two and three
syllables of each word. Direction still uses the whole request. This
keeps the shared ending of `내려오지` and `들어오지` from identifying a
window task. Use `--task-prefixes` with `haru.story_compose` and a
purpose checkpoint to try it. This option was added after inspecting
the kitten example. Treat that example as a regression check.

## Check the weakest writing action

A small batch average can hide a missing syllable or an early stop.
Use `--adaptive` to check the probability of every demonstrated action
at the same weights after each ten epochs. Stop when the lowest is at
least 0.8 or after 960 updates. The normal comparison uses 480 updates.
The report includes the final minimum even when the budget runs out.
These probabilities use the correct prefix and include the full
vocabulary mass. Free generation still needs a separate check. This
rule is for tiny demonstrations and does not set the dense training
schedule.
