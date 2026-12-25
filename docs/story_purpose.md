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

The document audit in `checks.story_overlap` includes all 32 requests.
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
