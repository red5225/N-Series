#ifndef NS_TENSOR_HPP
#define NS_TENSOR_HPP
#include <cstddef>
#include <vector>
namespace ns {
class Tensor {
public:
    Tensor() = default;
    Tensor(std::size_t rows, std::size_t cols, float fill = 0.0f);
    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t size() const noexcept { return values_.size(); }
    float &operator()(std::size_t row, std::size_t col);
    float operator()(std::size_t row, std::size_t col) const;
    const std::vector<float> &values() const noexcept { return values_; }
    std::vector<float> &values() noexcept { return values_; }
private:
    std::size_t rows_ = 0, cols_ = 0;
    std::vector<float> values_;
};
Tensor add(const Tensor &a, const Tensor &b);
Tensor matmul(const Tensor &a, const Tensor &b);
Tensor transpose(const Tensor &input);
Tensor relu(const Tensor &input);
Tensor softmax_rows(const Tensor &input);
float max_abs_difference(const Tensor &a, const Tensor &b);
}
#endif
