<p align="center">
  <img src="assets/haru.png" alt="Haru" width="420">
</p>

# Haru v4

Haru writes short stories in Korean. Give it the opening of a scene and it
will continue the story. Start with [Haru v4](https://huggingface.co/alice-noa-chan/haru_4)
for a compact model or choose [Large](https://huggingface.co/alice-noa-chan/haru_4_large)
for the strongest story prediction in this release.

[Download v4.0.0](https://github.com/alice-noa-chan/haru/releases/tag/v4.0.0) · [Hugging Face collection](https://huggingface.co/collections/alice-noa-chan/haru-6abb683d0a8b9677162d7704) · [Evaluation](docs/prompt_comparison.md)

## Choose a model

| Model | Parameters | Use |
| --- | ---: | --- |
| [Haru v4](https://huggingface.co/alice-noa-chan/haru_4) | 19,358,528 | Recommended starting point for Korean stories |
| [Haru v4 Large](https://huggingface.co/alice-noa-chan/haru_4_large) | 98,761,216 | Three training epochs and the lowest story loss |
| [Haru v4 Student](https://huggingface.co/alice-noa-chan/haru_4_student) | 19,358,528 | Experimental model distilled from the first Large checkpoint |
| [Haru v4 Reasoning](https://huggingface.co/alice-noa-chan/haru_4_reasoning) | 241,985 or 959,105 extra | Optional reviewer for each model |

## Try Haru v4

Use Python 3.11 or newer. From the repository root, install the dependencies
and run the example below. Enter a Korean story opening when prompted.

```sh
python -m pip install -r requirements.txt
```

```python
from haru.hub_inference import load_release
from haru.inference import generate

model, tokenizer = load_release("haru_4")
opening = input("Story opening in Korean: ")
print(generate(model, tokenizer, opening, max_new_tokens=48))
```

The loader verifies checksums before loading the tokenizer and Safetensors
weights. Each model card also includes a Transformers example. Use plain
text without a chat template.

### Optional review

The CLI accepts `none` (default), `low`, `medium`, `high` and `xhigh` for
0, 1, 2, 4 and 8 extra passes. Replace the quoted text with your own opening.

```sh
python -m haru.hub_inference --model haru_4_large --effort low --prompt "YOUR KOREAN STORY OPENING"
```

The CLI downloads the matching reviewer only when needed. In our
[review comparison](docs/prompt_comparison.md), additional passes changed
some continuations but did not improve accuracy on paired questions.

### Offline use

Download a model ZIP from the [release](https://github.com/alice-noa-chan/haru/releases/tag/v4.0.0)
and verify it against `SHA256SUMS.txt`. Extract each ZIP into a folder
named after the archive, without its extension. For example, use
`models/haru_4/model.safetensors` and, for review,
`models/haru_4_reasoning/haru_4.safetensors`. Add `--local-dir models`
to the CLI command and select the model you extracted.

## Results and limitations

On 9,078 held-out stories, Large perplexity fell from 6.70 after one epoch
to 6.12 after three. Large still answered both versions of only 2 of 48
paired questions correctly. The models can lose track of objects, contradict
earlier events or produce inappropriate text. Review stories before sharing
them with children.

- [Training and data preparation](docs/main_story.md)
- [Large training and evaluation](docs/large_continuation.md)
- [Student distillation](docs/haru_student.md)
- [Export and verification](docs/haru_v4_export.md)

## License and data

The source code, weights and reviewers use the [MIT License](LICENSE).
Training used a screened, deduplicated split of
[Tiny-Ko-Stories](https://huggingface.co/datasets/psymon/Tiny-Ko-Stories).
The dataset retains its [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
Training data is distributed separately.
