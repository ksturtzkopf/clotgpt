# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "numpy", "requests"]
# ///
"""Runs nanoGPT's own train.py, unmodified, and writes its results the way `clotgpt train` does.

    uv run eval/nanogpt.py OUT_DIR [train.py options, such as --device=mps]

OUT_DIR gets loss.csv and eval.csv, and model-STEP.bin for every evaluation after step 0, so clotgpt
can score and plot nanoGPT's models exactly as it does its own.
"""

import os
import re
import runpy
import shutil
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
NANOGPT = ROOT / "nanogpt"
DATA = NANOGPT / "data" / "shakespeare_char"


def export(checkpoint: dict, vocab: bytes, path: Path) -> None:
    """Writes the format that model/checkpoint.blood describes. clotgpt keeps `y = x W`, so nn.Linear's
    weights, which PyTorch keeps as `y = x W'`, are transposed."""
    args, weights = checkpoint["model_args"], checkpoint["model"]
    assert not args["bias"], "clotgpt's layers have no biases"
    names = ["transformer.wte.weight", "transformer.wpe.weight"]
    for layer in range(args["n_layer"]):
        parts = ["ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj"]
        names += [f"transformer.h.{layer}.{part}.weight" for part in parts]
    names.append("transformer.ln_f.weight")
    assert set(names) == set(weights) - {"lm_head.weight"}, "unexpected weights"

    shape = [args[k] for k in ("n_layer", "n_head", "n_embd", "block_size", "vocab_size")]
    with open(path, "wb") as f:
        f.write(b"CLOTGPT1" + struct.pack("<5Q", *shape) + vocab)
        for name in names:
            w = weights[name].detach().cpu()
            linear = ".attn." in name or ".mlp." in name
            f.write((w.T if linear else w).contiguous().numpy().astype("<f4").tobytes())


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    text = ROOT / "data" / "shakespeare_char" / "input.txt"
    if not (DATA / "train.bin").exists():
        shutil.copy(text, DATA / "input.txt")
        runpy.run_path(str(DATA / "prepare.py"))
    vocab = bytes(sorted(set(text.read_bytes())))

    # train.py reports only by printing and saving, so those two calls are where its results are caught.
    losses, evals = ["iter,loss"], ["iter,train_loss,val_loss"]

    def log(line: str) -> None:
        print(line, flush=True)
        if m := re.match(r"iter (\d+): loss ([\d.]+)", line):
            losses.append(",".join(m.groups()))
        elif m := re.match(r"step (\d+): train loss ([\d.]+), val loss ([\d.]+)", line):
            evals.append(",".join(m.groups()))

    torch.save = lambda checkpoint, _: export(checkpoint, vocab, out / f"model-{checkpoint['iter_num']}.bin")
    options = [f"--out_dir={out}", "--compile=False", "--always_save_checkpoint=True", "--log_interval=1"]
    sys.argv = ["train.py", "config/train_shakespeare_char.py", *options, *sys.argv[2:]]
    sys.path.insert(0, str(NANOGPT))
    os.chdir(NANOGPT)
    runpy.run_path("train.py", init_globals={"print": log}, run_name="__main__")

    (out / "loss.csv").write_text("\n".join(losses) + "\n")
    (out / "eval.csv").write_text("\n".join(evals) + "\n")


if __name__ == "__main__":
    main()
