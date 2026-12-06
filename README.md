# N-Series

N-0.0.1-0001-0.1M is the first fully custom, from-scratch CPU language-model prototype. It does not load Qwen weights and does not use PyTorch.

## Initial architecture

A byte-level causal next-token model with learned token embeddings, a fixed context window, a tanh hidden layer, and a 256-way softmax output. This is a deliberately small first milestone, not yet a Transformer. It initializes every parameter randomly and learns only from the local text corpus.

## Requirements

- macOS 12 Monterey or newer
- Xcode Command Line Tools (`xcode-select --install`)
- CMake 3.16+

## Build

```sh
./scripts/build.sh
```

## Train

```sh
./scripts/train.sh data/sample.txt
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

## Performance notes

The build uses native CPU optimization (`-O3 -march=native`) and optional OpenMP when available. Training is intentionally dependency-free and CPU-compatible with Intel Macs. Start with small plain-text corpora. Larger corpora and wider models will require substantially more time and memory.

## Roadmap

- [x] From-scratch parameter initialization and training loop
- [x] Byte-level tokenizer
- [x] Checkpoint save/load and text generation
- [ ] Mini-batch gradient accumulation
- [ ] Multi-layer causal Transformer
- [ ] Efficient matrix kernels using Apple's Accelerate framework
- [ ] Validation split, metrics, and resumable training

This first prototype is a compact neural language model, not a Qwen reproduction.