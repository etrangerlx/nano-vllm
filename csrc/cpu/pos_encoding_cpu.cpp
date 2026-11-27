#include <torch/extension.h>
#include <cmath>

// CPU implementation of GPT-NeoX style rotary embedding.
// Reference: csrc/pos_encoding_kernels.cu (CUDA version).
//
// positions:     [num_tokens] (int64)
// query:         [num_tokens, num_heads * head_size], stride(0) may exceed
//                num_heads * head_size when sliced from a fused qkv tensor
// key:           [num_tokens, num_heads * head_size]
// cos_sin_cache: [max_position, rot_dim], cos in [0, rot_dim / 2),
//                sin in [rot_dim / 2, rot_dim)

template <typename scalar_t>
void rotary_embedding_neox_impl(
  scalar_t* __restrict__ query_ptr,
  scalar_t* __restrict__ key_ptr,
  const scalar_t* __restrict__ cos_sin_cache_ptr,
  const int64_t* __restrict__ positions_ptr,
  const int num_tokens,
  const int rot_dim,
  const int num_heads,
  const int head_size,
  const int stride) {
  const int embed_dim = rot_dim / 2;
  const int n = num_heads * embed_dim;

  #pragma omp parallel for collapse(2)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    for (int i = 0; i < n; ++i) {
      const int head_idx = i / embed_dim;
      const int rot_offset = i % embed_dim;
      const int x_index = rot_offset;
      const int y_index = embed_dim + rot_offset;

      const int64_t pos = positions_ptr[token_idx];
      const scalar_t* cache_ptr = cos_sin_cache_ptr + pos * rot_dim;
      const float cos = static_cast<float>(cache_ptr[x_index]);
      const float sin = static_cast<float>(cache_ptr[y_index]);

      const int token_head = token_idx * stride + head_idx * head_size;

      const float q_x = static_cast<float>(query_ptr[token_head + x_index]);
      const float q_y = static_cast<float>(query_ptr[token_head + y_index]);
      query_ptr[token_head + x_index] = static_cast<scalar_t>(q_x * cos - q_y * sin);
      query_ptr[token_head + y_index] = static_cast<scalar_t>(q_y * cos + q_x * sin);

      const float k_x = static_cast<float>(key_ptr[token_head + x_index]);
      const float k_y = static_cast<float>(key_ptr[token_head + y_index]);
      key_ptr[token_head + x_index] = static_cast<scalar_t>(k_x * cos - k_y * sin);
      key_ptr[token_head + y_index] = static_cast<scalar_t>(k_y * cos + k_x * sin);
    }
  }
}

void rotary_embedding_neox(
  torch::Tensor& positions,
  torch::Tensor& query,
  torch::Tensor& key,
  int head_size,
  torch::Tensor& cos_sin_cache)
{
  TORCH_CHECK(positions.is_cpu(), "positions must be a CPU tensor");
  TORCH_CHECK(query.is_cpu(), "query must be a CPU tensor");
  TORCH_CHECK(key.is_cpu(), "key must be a CPU tensor");
  TORCH_CHECK(cos_sin_cache.is_cpu(), "cos_sin_cache must be a CPU tensor");
  TORCH_CHECK(positions.is_contiguous(), "positions must be contiguous");
  TORCH_CHECK(cos_sin_cache.is_contiguous(), "cos_sin_cache must be contiguous");

  int num_tokens = query.size(0);
  int rot_dim = cos_sin_cache.size(1);
  int num_heads = query.size(1) / head_size;
  int stride = query.stride(0);
  TORCH_CHECK(stride == key.stride(0));

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    query.scalar_type(),
    "rotary_embedding_neox_cpu",
    [&] {
      rotary_embedding_neox_impl<scalar_t>(
        query.data_ptr<scalar_t>(),
        key.data_ptr<scalar_t>(),
        cos_sin_cache.data_ptr<scalar_t>(),
        positions.data_ptr<int64_t>(),
        num_tokens,
        rot_dim,
        num_heads,
        head_size,
        stride);
    });
}
