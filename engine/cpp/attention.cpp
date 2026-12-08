#include "ns_attention.hpp"
#include <cmath>
#include <stdexcept>
namespace ns {
Tensor causal_attention(const Tensor &q, const Tensor &k, const Tensor &v, std::size_t heads) {
    if (q.rows() != k.rows() || q.rows() != v.rows() ||
        q.cols() != k.cols() || q.cols() != v.cols())
        throw std::invalid_argument("q, k, and v must have identical shapes");
    if (heads == 0 || q.cols() % heads != 0)
        throw std::invalid_argument("model dimension must be divisible by heads");
    const std::size_t seq = q.rows(), dim = q.cols() / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    Tensor out(seq, q.cols());
    for (std::size_t h = 0; h < heads; ++h) {
        const std::size_t off = h * dim;
        for (std::size_t t = 0; t < seq; ++t) {
            float maximum = -1.0e30f;
            for (std::size_t j = 0; j <= t; ++j) {
                float score = 0.0f;
                for (std::size_t d = 0; d < dim; ++d) score += q(t, off+d) * k(j, off+d);
                maximum = std::max(maximum, score * scale);
            }
            double denom = 0.0;
            for (std::size_t j = 0; j <= t; ++j) {
                float score = 0.0f;
                for (std::size_t d = 0; d < dim; ++d) score += q(t, off+d) * k(j, off+d);
                denom += std::exp(score * scale - maximum);
            }
            for (std::size_t d = 0; d < dim; ++d) {
                double value = 0.0;
                for (std::size_t j = 0; j <= t; ++j) {
                    float score = 0.0f;
                    for (std::size_t x = 0; x < dim; ++x) score += q(t, off+x) * k(j, off+x);
                    value += std::exp(score * scale - maximum) / denom * v(j, off+d);
                }
                out(t, off+d) = static_cast<float>(value);
            }
        }
    }
    return out;
}
}
