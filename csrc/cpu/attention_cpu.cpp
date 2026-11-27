#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <vector>

template <typename scalar_t>
void single_query_cached_kv_attention_impl(
  scalar_t* __restrict__ out_ptr,
  const scalar_t* __restrict__ q_ptr,
  const scalar_t* __restrict__ k_cache_ptr,
  const scalar_t* __restrict__ v_cache_ptr,
  const float scale,
  const int* __restrict__ block_tables_ptr,
  const int* __restrict__ context_lens_ptr,
  const int num_seqs,
  const int num_heads,
  const int head_size,
  const int q_stride,
  const int max_num_blocks_per_seq,
  const int head_size_x,
  const int x,
  const int block_size) {
  #pragma omp parallel for collapse(2)
  for (int s = 0; s < num_seqs; ++s) {
    for (int h = 0; h < num_heads; ++h) {
      const int context_len = context_lens_ptr[s];
      const int* block_table =
          block_tables_ptr + s * max_num_blocks_per_seq;
      const scalar_t* q_row =
          q_ptr + (int64_t)s * q_stride + (int64_t)h * head_size;

      std::vector<float> q_vec(head_size);
      for (int o = 0; o < head_size; ++o) {
        q_vec[o] = static_cast<float>(q_row[o]);
      }

      // Compute the scaled dot-product logits in FP32.
      std::vector<float> logits(context_len);
      for (int j = 0; j < context_len; ++j) {
        const int block_number = block_table[j / block_size];
        const int block_offset = j % block_size;
        // key_cache layout: [num_blocks, num_heads, head_size/x, block_size, x]
        const scalar_t* k_base = k_cache_ptr +
            ((int64_t)block_number * num_heads + h) * head_size_x *
                block_size * x +
            (int64_t)block_offset * x;
        float logit = 0.f;
        for (int o = 0; o < head_size; ++o) {
          const scalar_t* k_elem =
              k_base + (int64_t)(o / x) * block_size * x + (o % x);
          logit += q_vec[o] * static_cast<float>(*k_elem);
        }
        logits[j] = scale * logit;
      }

      // Numerically stable softmax in FP32.
      const float qk_max = context_len > 0
          ? *std::max_element(logits.begin(), logits.end())
          : 0.f;
      float exp_sum = 0.f;
      for (int j = 0; j < context_len; ++j) {
        const float p = std::exp(logits[j] - qk_max);
        logits[j] = p;
        exp_sum += p;
      }
      const float inv_sum = 1.f / exp_sum;

      // Weighted sum of the values in FP32, then cast back to scalar_t.
      scalar_t* out_row =
          out_ptr + ((int64_t)s * num_heads + h) * head_size;
      for (int o = 0; o < head_size; ++o) {
        float acc = 0.f;
        for (int j = 0; j < context_len; ++j) {
          const int block_number = block_table[j / block_size];
          const int block_offset = j % block_size;
          // value_cache layout: [num_blocks, num_heads, head_size, block_size]
          const scalar_t* v_elem = v_cache_ptr +
              ((int64_t)block_number * num_heads + h) * head_size *
                  block_size +
              (int64_t)o * block_size + block_offset;
          acc += logits[j] * static_cast<float>(*v_elem);
        }
        out_row[o] = static_cast<scalar_t>(acc * inv_sum);
      }
    }
  }
}

void single_query_cached_kv_attention(
  torch::Tensor& out,             // [num_seqs, num_heads, head_size]
  torch::Tensor& query,           // [num_seqs, num_heads, head_size]
  torch::Tensor& key_cache,       // [num_blocks, num_heads, head_size/x, block_size, x]
  torch::Tensor& value_cache,     // [num_blocks, num_heads, head_size, block_size]
  float scale,
  torch::Tensor& block_tables,    // [num_seqs, max_num_blocks_per_seq]
  torch::Tensor& context_lens,    // [num_seqs]
  int block_size,
  int max_context_len) {
  TORCH_CHECK(out.is_cpu() && query.is_cpu() && key_cache.is_cpu() &&
                  value_cache.is_cpu() && block_tables.is_cpu() &&
                  context_lens.is_cpu(),
              "all tensors must be on CPU");
  TORCH_CHECK(out.is_contiguous() && key_cache.is_contiguous() &&
                  value_cache.is_contiguous(),
              "out/key_cache/value_cache must be contiguous");
  TORCH_CHECK(block_tables.is_contiguous() && context_lens.is_contiguous(),
              "block_tables/context_lens must be contiguous");
  TORCH_CHECK(
      block_tables.scalar_type() == at::ScalarType::Int &&
          context_lens.scalar_type() == at::ScalarType::Int,
      "block_tables/context_lens must be of type int32");
  TORCH_CHECK(out.sizes() == query.sizes(),
              "out must have the same shape as query");

  const int num_seqs = query.size(0);
  const int num_heads = query.size(1);
  const int head_size = query.size(2);
  // NOTE: Because q is split from a qkv tensor, it may not be contiguous.
  const int q_stride = query.stride(0);
  const int max_num_blocks_per_seq = block_tables.size(1);
  const int head_size_x = key_cache.size(2); // head_size / x
  const int x = key_cache.size(4);
  const int* context_lens_ptr = context_lens.data_ptr<int>();

  // max_context_len is only used for validation in the naive CPU kernel.
  int max_ctx_len = 0;
  for (int s = 0; s < num_seqs; ++s) {
    max_ctx_len = std::max(max_ctx_len, context_lens_ptr[s]);
  }
  TORCH_CHECK(max_context_len >= max_ctx_len,
              "max_context_len must be no less than max(context_lens)");

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half, at::ScalarType::BFloat16,
    query.scalar_type(), "single_query_cached_kv_attention_cpu",
    [&]() {
      single_query_cached_kv_attention_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        query.data_ptr<scalar_t>(),
        key_cache.data_ptr<scalar_t>(),
        value_cache.data_ptr<scalar_t>(),
        scale,
        block_tables.data_ptr<int>(),
        context_lens_ptr,
        num_seqs,
        num_heads,
        head_size,
        q_stride,
        max_num_blocks_per_seq,
        head_size_x,
        x,
        block_size);
    });
}
