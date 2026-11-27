#include <cmath>
#include <torch/extension.h>

template <typename scalar_t>
void silu_and_mul_impl(
  scalar_t* __restrict__ out_ptr,
  const scalar_t* __restrict__ input_ptr,
  const int num_tokens,
  const int d) {
  #pragma omp parallel for collapse(2)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    for (int idx = 0; idx < d; ++idx) {
      const float x = (float) input_ptr[token_idx * 2 * d + idx];
      const float y = (float) input_ptr[token_idx * 2 * d + d + idx];
      // x * sigmoid(x) * y
      out_ptr[token_idx * d + idx] =
        (scalar_t) (x / (1.0f + std::exp(-x)) * y);
    }
  }
}

void silu_and_mul(
  torch::Tensor& out,      // [num_tokens, d]
  torch::Tensor& input)    // [num_tokens, 2 * d]
{
  TORCH_CHECK(input.is_cpu(), "input must be a CPU tensor");
  TORCH_CHECK(out.is_cpu(), "out must be a CPU tensor");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(input.size(1) % 2 == 0,
              "input.size(1) must be even, got ", input.size(1));
  const int num_tokens = input.size(0);
  const int d = input.size(1) / 2;
  TORCH_CHECK(out.dim() == 2 && out.size(0) == num_tokens && out.size(1) == d,
              "out must have shape [num_tokens, d]");

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    input.scalar_type(),
    "silu_and_mul_cpu",
    [&] {
      silu_and_mul_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        num_tokens,
        d);
    });
}
