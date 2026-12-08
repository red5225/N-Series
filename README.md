# N-Series

An independent from-scratch CPU language-model research project targeting Intel Macs and macOS Monterey.

**Current status:** native tensor primitives, causal multi-head attention reference kernel, and Python byte-level data tools. This is not yet a trained language model. Reverse-mode autodiff and the learned transformer/training loop are the next milestones.

## Principles
- No PyTorch, TensorFlow, pretrained weights, or copied model implementations.
- Python handles data preparation and experiment orchestration.
- C provides low-level memory helpers; C++17 implements numerical kernels.
- Portable scalar CPU implementation first; SIMD only after correctness tests.
- Small reproducible experiments suitable for a memory-constrained Intel Mac.

## Build on macOS
Install Apple's Command Line Tools (the full Xcode application is not required).

    git clone https://github.com/red5225/N-Series.git
    cd N-Series
    sh scripts/build.sh
    ./build/nseries self-test

Python 3.9+ is used for the standard-library-only data utilities.

    python3 python/data_tools.py inspect data/sample.txt
    python3 -m unittest discover -s tests -v

## Native commands
- nseries self-test: verifies tensor operations and causal masking.
- nseries inspect <text-file>: reports byte and token counts.

## Roadmap
1. [x] C allocation helpers and C++ tensor primitives.
2. [x] Causal multi-head attention reference kernel.
3. [x] Byte-level tokenizer and next-token dataset utilities.
4. [ ] Reverse-mode automatic differentiation.
5. [ ] Learned embeddings and transformer block.
6. [ ] Cross-entropy, AdamW, and gradient checks.
7. [ ] End-to-end next-token training and checkpoints.
8. [ ] Sampling, evaluation, and model export.

See docs/architecture.md for the design and implementation plan.