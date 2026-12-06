# N-Series

N-0.0.1-0001-0.1M is the first fully custom, from-scratch CPU language-model prototype. It does not load Qwen weights and does not use PyTorch.

## Initial architecture

A byte-level causal next-token model with learned token embeddings, a fixed context window, a tanh hidden layer, and a 256-way softmax output. This is a deliberately small first milestone, not yet a Transformer. Every parameter starts randomly and learns from your local text corpus.

## Requirements

- macOS 12 Monterey or newer
- Xcode Command Line Tools (`xcode-select --install`)
- CMake 3.16+

## Build on your Mac

```sh
sh scripts/build.sh
```

## Train locally

```sh
sh scripts/train.sh data/sample.txt
```

Or directly:

```sh
./build/n_series train data/sample.txt 20 0.03
```

Arguments are corpus path, epochs, and learning rate. The model writes `n_series.chk` in the current directory.

## Generate

```sh
./build/n_series generate n_series.chk "Once upon a time" 300
```

## Performance

The release build uses `-O3 -march=native` on macOS and optional OpenMP when available. It has no external ML framework dependencies and trains on the Intel CPU. This first implementation is a compact MLP language model, not a Transformer and not a Qwen reproduction. Keep initial corpora small; this prototype is for validating the training pipeline.

## Roadmap

- [x] From-scratch parameter initialization and training loop
- [x] Byte-level tokenizer
- [x] Checkpoint save/load and text generation
- [ ] Mini-batch gradient accumulation
- [ ] Multi-layer causal Transformer
- [ ] Accelerate-backed matrix kernels
- [ ] Validation split, metrics, and resumable training
