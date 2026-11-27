#include <torch/extension.h>

#include <cmath>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

void swap_blocks(
  torch::Tensor& src,
  torch::Tensor& dst,
  const std::map<int64_t, int64_t>& block_mapping) {
  TORCH_CHECK(src.device().is_cpu(), "src must be on CPU");
  TORCH_CHECK(dst.device().is_cpu(), "dst must be on CPU");

  void* src_ptr = src.data_ptr();
  void* dst_ptr = dst.data_ptr();

  const int64_t block_size_in_bytes = src.element_size() * src[0].numel();
  // NOTE: This can be slow if the number of blocks is large.
  for (const auto& pair : block_mapping) {
    const int64_t src_block_number = pair.first;
    const int64_t dst_block_number = pair.second;
    const int64_t src_offset = src_block_number * block_size_in_bytes;
    const int64_t dst_offset = dst_block_number * block_size_in_bytes;
    std::memcpy(
      static_cast<char*>(dst_ptr) + dst_offset,
      static_cast<char*>(src_ptr) + src_offset,
      block_size_in_bytes);
  }
}

template <typename scalar_t>
void copy_blocks_impl(
  std::vector<torch::Tensor>& key_caches,
  std::vector<torch::Tensor>& value_caches,
  const std::vector<std::pair<int64_t, int64_t>>& block_pairs,
  const int64_t numel_per_block) {
  const int num_layers = static_cast<int>(key_caches.size());
  const int num_pairs = static_cast<int>(block_pairs.size());

  #pragma omp parallel for collapse(2) schedule(static)
  for (int layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
    for (int pair_idx = 0; pair_idx < num_pairs; ++pair_idx) {
      scalar_t* key_cache_ptr = key_caches[layer_idx].data_ptr<scalar_t>();
      scalar_t* value_cache_ptr = value_caches[layer_idx].data_ptr<scalar_t>();
      const int64_t src_block_offset =
        block_pairs[pair_idx].first * numel_per_block;
      const int64_t dst_block_offset =
        block_pairs[pair_idx].second * numel_per_block;
      for (int64_t i = 0; i < numel_per_block; ++i) {
        key_cache_ptr[dst_block_offset + i] = key_cache_ptr[src_block_offset + i];
      }
      for (int64_t i = 0; i < numel_per_block; ++i) {
        value_cache_ptr[dst_block_offset + i] = value_cache_ptr[src_block_offset + i];
      }
    }
  }
}

void copy_blocks(
  std::vector<torch::Tensor>& key_caches,
  std::vector<torch::Tensor>& value_caches,
  const std::map<int64_t, std::vector<int64_t>>& block_mapping) {
  int num_layers = key_caches.size();
  TORCH_CHECK(num_layers == value_caches.size());
  if (num_layers == 0) {
    return;
  }
  for (int layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
    TORCH_CHECK(key_caches[layer_idx].device().is_cpu(),
                "key_caches must be on CPU");
    TORCH_CHECK(value_caches[layer_idx].device().is_cpu(),
                "value_caches must be on CPU");
  }

  // Expand block_mapping into (src_block, dst_block) pairs, in the same way
  // as the CUDA version (no from_blob/GPU pointer arrays needed on CPU).
  std::vector<std::pair<int64_t, int64_t>> block_pairs;
  for (const auto& pair : block_mapping) {
    const int64_t src_block_number = pair.first;
    for (const int64_t dst_block_number : pair.second) {
      block_pairs.emplace_back(src_block_number, dst_block_number);
    }
  }

  const int64_t numel_per_block = key_caches[0][0].numel();

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    key_caches[0].scalar_type(), "copy_blocks_cpu", [&] {
      copy_blocks_impl<scalar_t>(key_caches, value_caches, block_pairs,
                                 numel_per_block);
    });
}

template <typename scalar_t>
void reshape_and_cache_impl(
  scalar_t* __restrict__ key_ptr,
  scalar_t* __restrict__ value_ptr,
  scalar_t* __restrict__ key_cache_ptr,
  scalar_t* __restrict__ value_cache_ptr,
  const int* __restrict__ slot_mapping_ptr,
  const int num_tokens,
  const int num_heads,
  const int head_size,
  const int block_size,
  const int x,
  const int64_t key_stride,
  const int64_t value_stride) {
  const int64_t n = static_cast<int64_t>(num_heads) * head_size;
  #pragma omp parallel for schedule(static)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    const int64_t slot_idx = slot_mapping_ptr[token_idx];
    const int64_t block_idx = slot_idx / block_size;
    const int64_t block_offset = slot_idx % block_size;

    for (int64_t i = 0; i < n; ++i) {
      const int64_t src_key_idx = token_idx * key_stride + i;
      const int64_t src_value_idx = token_idx * value_stride + i;

      const int64_t head_idx = i / head_size;
      const int64_t head_offset = i % head_size;
      const int64_t x_idx = head_offset / x;
      const int64_t x_offset = head_offset % x;

      const int64_t tgt_key_idx =
        block_idx * num_heads * (head_size / x) * block_size * x
        + head_idx * (head_size / x) * block_size * x
        + x_idx * block_size * x
        + block_offset * x
        + x_offset;
      const int64_t tgt_value_idx =
        block_idx * num_heads * head_size * block_size
        + head_idx * head_size * block_size
        + head_offset * block_size
        + block_offset;

      key_cache_ptr[tgt_key_idx] = key_ptr[src_key_idx];
      value_cache_ptr[tgt_value_idx] = value_ptr[src_value_idx];
    }
  }
}

void reshape_and_cache(
  torch::Tensor& key,           // [num_tokens, num_heads, head_size]
  torch::Tensor& value,         // [num_tokens, num_heads, head_size]
  torch::Tensor& key_cache,     // [num_blocks, num_heads, head_size/x, block_size, x]
  torch::Tensor& value_cache,   // [num_blocks, num_heads, head_size, block_size]
  torch::Tensor& slot_mapping)  // [num_tokens]
{
  TORCH_CHECK(key.device().is_cpu(), "key must be on CPU");
  TORCH_CHECK(value.device().is_cpu(), "value must be on CPU");
  TORCH_CHECK(key_cache.device().is_cpu(), "key_cache must be on CPU");
  TORCH_CHECK(value_cache.device().is_cpu(), "value_cache must be on CPU");
  TORCH_CHECK(slot_mapping.device().is_cpu(), "slot_mapping must be on CPU");
  TORCH_CHECK(key_cache.is_contiguous(), "key_cache must be contiguous");
  TORCH_CHECK(value_cache.is_contiguous(), "value_cache must be contiguous");
  TORCH_CHECK(slot_mapping.is_contiguous(), "slot_mapping must be contiguous");

  int num_tokens = key.size(0);
  int num_heads = key.size(1);
  int head_size = key.size(2);
  int block_size = key_cache.size(3);
  int x = key_cache.size(4);

  // key/value may be non-contiguous (e.g. sliced from fused qkv), so use
  // their dim-0 strides.
  const int64_t key_stride = key.stride(0);
  const int64_t value_stride = value.stride(0);

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    key.scalar_type(),
    "reshape_and_cache_cpu",
    [&] {
      reshape_and_cache_impl<scalar_t>(
        key.data_ptr<scalar_t>(),
        value.data_ptr<scalar_t>(),
        key_cache.data_ptr<scalar_t>(),
        value_cache.data_ptr<scalar_t>(),
        slot_mapping.data_ptr<int>(),
        num_tokens,
        num_heads,
        head_size,
        block_size,
        x,
        key_stride,
        value_stride);
    });
}

template <typename scalar_t>
void gather_cached_kv_impl(
  scalar_t* __restrict__ key_ptr,
  scalar_t* __restrict__ value_ptr,
  const scalar_t* __restrict__ key_cache_ptr,
  const scalar_t* __restrict__ value_cache_ptr,
  const int* __restrict__ slot_mapping_ptr,
  const int num_tokens,
  const int num_heads,
  const int head_size,
  const int block_size,
  const int x,
  const int64_t key_stride,
  const int64_t value_stride) {
  const int64_t n = static_cast<int64_t>(num_heads) * head_size;
  #pragma omp parallel for schedule(static)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    const int64_t slot_idx = slot_mapping_ptr[token_idx];
    const int64_t block_idx = slot_idx / block_size;
    const int64_t block_offset = slot_idx % block_size;

    for (int64_t i = 0; i < n; ++i) {
      const int64_t tgt_key_idx = token_idx * key_stride + i;
      const int64_t tgt_value_idx = token_idx * value_stride + i;

      const int64_t head_idx = i / head_size;
      const int64_t head_offset = i % head_size;
      const int64_t x_idx = head_offset / x;
      const int64_t x_offset = head_offset % x;

      const int64_t src_key_idx =
        block_idx * num_heads * (head_size / x) * block_size * x
        + head_idx * (head_size / x) * block_size * x
        + x_idx * block_size * x
        + block_offset * x
        + x_offset;
      const int64_t src_value_idx =
        block_idx * num_heads * head_size * block_size
        + head_idx * head_size * block_size
        + head_offset * block_size
        + block_offset;

      key_ptr[tgt_key_idx] = key_cache_ptr[src_key_idx];
      value_ptr[tgt_value_idx] = value_cache_ptr[src_value_idx];
    }
  }
}

void gather_cached_kv(
  torch::Tensor& key,           // [out] [num_tokens, num_heads, head_size]
  torch::Tensor& value,         // [out] [num_tokens, num_heads, head_size]
  torch::Tensor& key_cache,     // [in]  [num_blocks, num_heads, head_size/x, block_size, x]
  torch::Tensor& value_cache,   // [in]  [num_blocks, num_heads, head_size, block_size]
  torch::Tensor& slot_mapping)  // [in]  [num_tokens]
{
  TORCH_CHECK(key.device().is_cpu(), "key must be on CPU");
  TORCH_CHECK(value.device().is_cpu(), "value must be on CPU");
  TORCH_CHECK(key_cache.device().is_cpu(), "key_cache must be on CPU");
  TORCH_CHECK(value_cache.device().is_cpu(), "value_cache must be on CPU");
  TORCH_CHECK(slot_mapping.device().is_cpu(), "slot_mapping must be on CPU");
  TORCH_CHECK(key_cache.is_contiguous(), "key_cache must be contiguous");
  TORCH_CHECK(value_cache.is_contiguous(), "value_cache must be contiguous");
  TORCH_CHECK(slot_mapping.is_contiguous(), "slot_mapping must be contiguous");

  int num_tokens = key.size(0);
  int num_heads = key.size(1);
  int head_size = key.size(2);
  int block_size = key_cache.size(3);
  int x = key_cache.size(4);

  // key/value may be non-contiguous (e.g. sliced from fused qkv), so use
  // their dim-0 strides.
  const int64_t key_stride = key.stride(0);
  const int64_t value_stride = value.stride(0);

  AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    key.scalar_type(),
    "gather_cached_kv_cpu",
    [&] {
      gather_cached_kv_impl<scalar_t>(
        key.data_ptr<scalar_t>(),
        value.data_ptr<scalar_t>(),
        key_cache.data_ptr<scalar_t>(),
        value_cache.data_ptr<scalar_t>(),
        slot_mapping.data_ptr<int>(),
        num_tokens,
        num_heads,
        head_size,
        block_size,
        x,
        key_stride,
        value_stride);
    });
}
