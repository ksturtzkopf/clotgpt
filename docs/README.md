# clotgpt in detail

## Training runs

Tiny Shakespeare, one character per token, on an Apple M1 Pro with six threads while other programs
were running:

| Run | Parameters | Steps | Time | Training loss | Validation loss |
|---|---:|---:|---:|---:|---:|
| `./clotgpt train` | 0.80M | 2,000 | 44 s | 1.764 | 1.896 |
| `./clotgpt train --n-embd 192 --block-size 128 --batch-size 24 --dropout 0.1 --max-iters 3000` | 1.81M | 3,000 | 9 min 7 s | 1.374 | 1.602 |

nanoGPT's README reports 1.88 for the first run's settings, and a best validation loss of 1.4697 for its
6-layer, 384-wide model trained on an A100. Each loss here is the mean over 20 random batches, so it
moves a little between evaluations.

## Blood against nanoGPT

`nanogpt/` is nanoGPT at commit `3adf61e`. This trains both with the settings of the second run above,
then compares them. It needs [uv](https://docs.astral.sh/uv/), which fetches PyTorch.

```sh
eval/compare.sh               # DEVICE=mps eval/compare.sh runs nanoGPT on a Mac's GPU
```

After 3,000 steps, in nats per character over the whole of each text:

| | Blood | nanoGPT |
|---|---:|---:|
| Training text | 1.3529 | 1.3506 |
| Validation text | 1.5693 | 1.5594 |

Each starts from its own random weights and draws its own random batches, so the two are close but not
equal. nanoGPT trained again from two other seeds scored 1.5480 and 1.5605 on the validation text.

### Word by word

A word's log perplexity is `-ln P(word | the text before it)`: the sum over its characters, averaged over
everywhere it occurs in the training text. Blood scores both models, so they are measured in the same way.

- [words.md](words.md) has the words at frequency ranks 1, 2, 4, 8 and so on. Each cell is Blood, then
  nanoGPT.
- [words.csv](words.csv) has all 13,705 distinct words, in the order they first appear.

![Every distinct word placed by its log perplexity under nanoGPT and under Blood, after 250 and 3,000 steps](compare-every-word.svg)

## How the gradients are computed

The model is a graph of matrix operations that is built once and shared by every thread. Each thread
has its own tape of values and gradients. `backward` walks the graph from the loss to the weights, and
each operation turns `dL/d(output)` into `dL/d(input)`. Attention has no backward code of its own: it is
made of `block`, `matmul_t`, `scale`, `causal_softmax`, `matmul` and `tile`, and its gradient follows
from theirs.

- Each VJP is compared with central differences in `model/graph_tests.blood`, and the whole model's gradient
  in `model/model_tests.blood`.
- Against nanoGPT's own `model.py` in PyTorch 2.5.1, with the same weights and batches, all 27 gradient
  tensors agreed to a relative error of 5.3e-7 or less. After 20 AdamW steps with clipping, no weight
  differed by more than 7e-6. That script is not part of this repository.

## Differences from nanoGPT

- Layers have no biases, which is nanoGPT's training default (`bias=False`).
- A checkpoint keeps the weights but not the optimizer's state, so a run cannot be resumed.
- Every sequence in a batch has its own tape memory. nanoGPT's GPU settings (6 layers, 384 wide, 256
  context, batch of 64) would need about 13 GB, so they are not practical on a 16 GB machine.
- Generation re-reads the whole context for each character.
