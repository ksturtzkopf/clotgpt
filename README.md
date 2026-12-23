# clotgpt

[nanoGPT](https://github.com/karpathy/nanoGPT) written from scratch in
[Blood](https://github.com/anomalyco/blood): the matrix multiply, the backpropagation, the model, the
optimizer and the training loop, using only Blood's standard library.

It learns Shakespeare one character at a time, and keeps pace with the original:

![Loss over training steps for Blood and nanoGPT, on training batches and on the validation text](docs/compare-loss.svg)

## Run it

You need [Blood](https://github.com/anomalyco/blood#get-started). This was built with version 0.0.19.

```sh
mkdir -p data/shakespeare_char
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o data/shakespeare_char/input.txt

blood build -o ./clotgpt
./clotgpt train                       # about a minute on an M1 Pro
./clotgpt sample --start "ROMEO:"
./clotgpt plot                        # draws the loss, attention and surprise in out/
```

`./clotgpt train --help` lists every setting, and `blood test` runs the tests.

## Against nanoGPT

The same 1.81M-parameter model, trained for 3,000 steps by each, in nats per character (lower is better):

| | Blood | nanoGPT |
|---|---:|---:|
| Training text | 1.353 | 1.351 |
| Validation text | 1.569 | 1.559 |

`compare/run.sh` trains both and redraws these plots. [The full comparison](docs/README.md) has the log
perplexity of all 13,705 words in the training text.

![Log perplexity of the average word and seven others under both models as training goes on](docs/compare-words.svg)

## How it works

| File | What it does |
|---|---|
| `kernels.blood` | SIMD loops: matrix multiply, softmax, GELU, layer norm, AdamW |
| `graph.blood` | Automatic differentiation: 12 operations, each with a forward pass and a hand-written VJP |
| `model.blood` | The transformer, built from those operations |
| `trainer.blood` | Splits each batch over threads, sums the gradients and updates the weights |

Every VJP is tested against finite differences, and the gradients match nanoGPT's in PyTorch to within
`f32` rounding.

[`nanogpt/`](nanogpt) is an unmodified copy of nanoGPT by Andrej Karpathy, under its
[MIT license](nanogpt/LICENSE).
