#ifndef NS_ATTENTION_HPP
#define NS_ATTENTION_HPP
#include "ns_tensor.hpp"
namespace ns {
// Forward-only reference causal multi-head scaled dot-product attention.
// Inputs q, k, v have shape [sequence, model_dimension].
Tensor causal_attention(const Tensor &q, const Tensor &k, const Tensor &v, std::size_t heads);
}
#endif
