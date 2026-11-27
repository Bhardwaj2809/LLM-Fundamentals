# LLM Fundamentals

An educational repository for exploring decoder-only Transformer language models. The main project is a compact GPT-style model implemented in PyTorch and trained on the Tiny Shakespeare text dataset. The `nanoGPT/` directory includes a separate nanoGPT reference implementation with its own README and MIT license.

## MiniGPT

The `src/` package covers:

- GPT-2 byte-pair tokenization with `tiktoken`
- Next-token dataset batching and train/validation splits
- Causal self-attention, Transformer blocks, and autoregressive sampling
- Training with AdamW and validation-loss checkpointing

### Setup

Use Python 3.10 or newer. Install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a CUDA-specific PyTorch build, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose the appropriate package for your system.

### Run

Run these commands from the repository root:

```powershell
python -m src.config
python -m src.dataset
python -m src.model
python -m src.train --max-iters 5000 --eval-iters 100
```

Training reads `data/input.txt` and saves the best validation checkpoint to `checkpoints/minigpt.pt`. Checkpoints and other generated binary files are ignored by Git.

The Python files in `src/` can also be run directly, for example `python src/train.py`. The model exposes a `generate()` method for autoregressive sampling; `src/generate.py` does not yet provide a command-line interface.

## nanoGPT reference

The `nanoGPT/` directory is maintained separately from the MiniGPT package. See [`nanoGPT/README.md`](nanoGPT/README.md) for its setup and usage instructions and [`nanoGPT/LICENSE`](nanoGPT/LICENSE) for its license.
