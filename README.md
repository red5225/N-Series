# N-Series

N-0.0.1-0001-0.1M is the first from-scratch CPU language-model prototype. It does not load Qwen weights and does not use PyTorch.

## Initial architecture

A byte-level causal next-token model with learned token embeddings, a fixed context window, one tanh hidden layer, and a 256-way softmax output. This is a deliberately small first milestone, not yet a Transformer. Parameters start randomly and learn from your local text corpus.

## Requirements

- macOS 12 Monterey or newer
- Apple Command Line Tools (install with `xcode-select --install`)
- Apple's `clang++` compiler
- No Homebrew, CMake, PyTorch, or external ML framework required

## Build on your Mac

```sh
sh scripts/build.sh
```

## Train locally

```sh
sh scripts/train.sh data/sample.txt
```

Training outputs, including the checkpoint `n_series.chk`, are written to:

```
~/Documents/N-Series-Training
```

You can pass a different corpus, epoch count, and learning rate:

```sh
sh scripts/train.sh /path/to/corpus.txt 20 0.03
```

## Generate

After training, run:

```sh
cd ~/Documents/N-Series-Training
/path/to/N-Series/build/n_series generate n_series.chk "Once upon a time" 300
```

Replace `/path/to/N-Series` with the folder where you cloned this repository.

## Performance

The release build uses `-O3 -march=native` and Apple's Clang compiler. It has no external ML framework dependencies and trains on the Intel CPU. This first implementation is a compact MLP language model, not a Transformer or a Qwen reproduction. Keep the initial corpus small while validating the training pipeline.

## Roadmap

- [x] From-scratch parameter initialization and training loop
- [x] Byte-level tokenizer
- [x] Checkpoint save/load and text generation
- [ ] Mini-batch gradient accumulation
- [ ] Multi-layer causal Transformer
- [ ] Accelerate-backed matrix kernels
- [ ] Validation split, metrics, and resumable training
