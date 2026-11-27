#include <cmath>
#include <torch/extension.h>

template <typename scalar_t>
void rms_norm_impl(
  scalar_t* __restrict__ out_ptr,
  const scalar_t* __restrict__ input_ptr,
  const scalar_t* __restrict__ weight_ptr,
  const float epsilon,
  const int num_tokens,
  const int hidden_size) {
  #pragma omp parallel for
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    // First pass: accumulate the sum of squares in float.
    float variance = 0.0f;
    for (int idx = 0; idx < hidden_size; ++idx) {
      const float x = (float) input_ptr[token_idx * hidden_size + idx];
      variance += x * x;
    }
    variance = variance / hidden_size;
    const float s_variance = 1.0f / std::sqrt(variance + epsilon);

    // Second pass: normalize and scale.
    for (int idx = 0; idx < hidden_size; ++idx) {
      const float x = (float) input_ptr[token_idx * hidden_size + idx];
      out_ptr[token_idx * hidden_size + idx] =
        (scalar_t) (x * s_variance * (float) weight_ptr[idx]);
    }
  }
}

void rms_norm(
  torch::Tensor& out,      // [num_tokens, hidden_size]
  torch::Tensor& input,    // [num_tokens, hidden_size]
  torch::Tensor& weight,   // [hidden_size]
  float epsilon) {
  TORCH_CHECK(input.is_cpu(), "input must be a CPU tensor");
  TORCH_CHECK(out.is_cpu(), "out must be a CPU tensor");
  TORCH_CHECK(weight.is_cpu(), "weight must be a CPU tensor");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  const int num_tokens = input.size(0);
  const int hidden_size = input.size(1);
  TORCH_CHECK(out.dim() == 2 && out.size(0) == num_tokens &&
              out.size(1) == hidden_size,
              "out must have shape [num_tokens, hidden_size]");
  TORCH_CHECK(weight.size(0) == hidden_size,
              "weight must have shape [hidden_size]");

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    input.scalar_type(),
    "rms_norm_cpu",
    [&] {
      rms_norm_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        weight.data_ptr<scalar_t>(),
        epsilon,
        num_tokens,
        hidden_size);
    });
}
