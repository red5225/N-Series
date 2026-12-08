# Architecture and roadmap

## Implemented in this commit

- C11 allocation and string-copy helpers.
- C++17 contiguous row-major FP32 2D tensors.
- Tensor addition, matrix multiplication, transpose, ReLU, and numerically stable row-wise softmax.
- Forward-only causal multi-head scaled dot-product attention.
- Python UTF-8 byte tokenizer and sliding next-token windows.

The attention reference kernel accepts Q, K, and V with shape [sequence, model_dimension]. It splits the feature dimension into heads and excludes keys at positions later than the current query. Learned projections and gradients are not implemented yet.

## Proposed first decoder configuration

| Setting | Value |
|---|---:|
| Vocabulary | 256 byte values |
| Blocks | 2 |
| Model dimension | 64 |
| Attention heads | 4 |
| Context | 128 |
| Feed-forward width | 256 |
| Precision | FP32 |

These are target settings, not a trained model or existing weights.

## Training implementation sequence

1. Reverse-mode autodiff with numerical gradient checks.
2. Embedding lookup/scatter gradients and learned position embeddings.
3. Learned Q/K/V projections, attention output projection, residual paths, RMSNorm, and feed-forward layers.
4. Stable log-softmax/cross-entropy and AdamW.
5. Next-token training, deterministic checkpoints, and resume support.
6. Generation, evaluation, and model export.

## Intel Mac performance

Portable scalar code is the correctness baseline. Runtime-detect AVX2 before using optimized kernels; do not compile the entire binary with machine-specific instructions if portability matters. Keep context and batch size configurable. An Intel MacBook Air has limited sustained CPU and thermal headroom, so start with short experiments.
