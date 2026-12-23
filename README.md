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

`eval/compare.sh` trains both and redraws these plots. [The full comparison](docs/README.md) has the log
perplexity of all 13,705 words in the training text.

![Log perplexity of the average word and seven others under both models as training goes on](docs/compare-words.svg)

## How it works

| Where | What it does |
|---|---|
| [`model/`](model) | The network and everything it is computed with |
| `kernels.blood` | SIMD loops: matrix multiply, softmax, GELU, layer norm, AdamW |
| `graph.blood` | Automatic differentiation: 12 operations, each with a forward pass and a hand-written VJP |
| `model.blood` | The transformer, built from those operations |
| `checkpoint.blood` | Trained models as files |
| [`training/`](training) | Fitting it to a text |
| `train.blood` | The training loop |
| `trainer.blood` | One step: splits the batch over threads, sums the gradients and updates the weights |
| `data.blood` | Characters to tokens, and random batches |
| [`eval/`](eval) | Using and measuring trained models |
| `sampler.blood` | Writes text |
| `words.blood` | The log perplexity of every word |
| `plot.blood`, `compare_plots.blood` | The plots, as SVG |
| `compare.sh`, `nanogpt.py` | Train nanoGPT the same way and compare |

Every VJP is tested against finite differences, and the gradients match nanoGPT's in PyTorch to within
`f32` rounding.

## License

[MIT](LICENSE). [`nanogpt/`](nanogpt) is an unmodified copy of nanoGPT by Andrej Karpathy, under its own
[MIT license](nanogpt/LICENSE).
