#include "ns_tensor.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace ns {
Tensor::Tensor(std::size_t rows, std::size_t cols, float fill)
    : rows_(rows), cols_(cols), values_(rows * cols, fill) {
    if (rows == 0 || cols == 0) throw std::invalid_argument("tensor dimensions must be nonzero");
}
float &Tensor::operator()(std::size_t r, std::size_t c) {
    if (r >= rows_ || c >= cols_) throw std::out_of_range("tensor index");
    return values_[r * cols_ + c];
}
float Tensor::operator()(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) throw std::out_of_range("tensor index");
    return values_[r * cols_ + c];
}
static void same_shape(const Tensor &a, const Tensor &b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        throw std::invalid_argument("tensor shapes do not match");
}
Tensor add(const Tensor &a, const Tensor &b) {
    same_shape(a, b); Tensor out(a.rows(), a.cols());
    for (std::size_t i = 0; i < out.size(); ++i) out.values()[i] = a.values()[i] + b.values()[i];
    return out;
}
Tensor matmul(const Tensor &a, const Tensor &b) {
    if (a.cols() != b.rows()) throw std::invalid_argument("matmul dimensions do not align");
    Tensor out(a.rows(), b.cols());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t k = 0; k < a.cols(); ++k) {
            float x = a(i, k);
            for (std::size_t j = 0; j < b.cols(); ++j) out(i, j) += x * b(k, j);
        }
    return out;
}
Tensor transpose(const Tensor &x) {
    Tensor out(x.cols(), x.rows());
    for (std::size_t i = 0; i < x.rows(); ++i)
        for (std::size_t j = 0; j < x.cols(); ++j) out(j, i) = x(i, j);
    return out;
}
Tensor relu(const Tensor &x) {
    Tensor out(x.rows(), x.cols());
    for (std::size_t i = 0; i < x.size(); ++i) out.values()[i] = std::max(0.0f, x.values()[i]);
    return out;
}
Tensor softmax_rows(const Tensor &x) {
    Tensor out(x.rows(), x.cols());
    for (std::size_t i = 0; i < x.rows(); ++i) {
        float m = x(i, 0);
        for (std::size_t j = 1; j < x.cols(); ++j) m = std::max(m, x(i, j));
        double sum = 0.0;
        for (std::size_t j = 0; j < x.cols(); ++j) {
            out(i, j) = std::exp(x(i, j) - m); sum += out(i, j);
        }
        for (std::size_t j = 0; j < x.cols(); ++j) out(i, j) = static_cast<float>(out(i, j) / sum);
    }
    return out;
}
float max_abs_difference(const Tensor &a, const Tensor &b) {
    same_shape(a, b); float result = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i)
        result = std::max(result, std::fabs(a.values()[i] - b.values()[i]));
    return result;
}
}
