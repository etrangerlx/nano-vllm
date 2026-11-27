# CPU 算子实现 Spec

## Why
当前项目所有模型推理算子均为 CUDA 实现(csrc/*.cu),只能在 GPU 上运行。需要在无 GPU 或调试场景下使用 CPU C++ 实现同样的算子,并通过宏/环境变量与 CUDA 实现隔离,使同一代码库可按构建配置选择 CPU 或 CUDA 后端。

## What Changes
- 新增 `csrc/cpu/` 目录,用 C++(OpenMP 并行)实现 5 个扩展模块的全部 10 个算子:
  - `csrc/cpu/activation_cpu.cpp`:`silu_and_mul`
  - `csrc/cpu/cache_cpu.cpp`:`swap_blocks`、`copy_blocks`、`reshape_and_cache`、`gather_cached_kv`
  - `csrc/cpu/layernorm_cpu.cpp`:`rms_norm`
  - `csrc/cpu/pos_encoding_cpu.cpp`:`rotary_embedding_neox`
  - `csrc/cpu/attention_cpu.cpp`:`single_query_cached_kv_attention`(朴素串行实现,语义与 CUDA paged attention v1 一致)
- 修改 `setup.py`:新增环境变量 `VLLM_TARGET_DEVICE`(取值 `cuda`/`cpu`,默认 `cuda`):
  - `cuda`(默认):行为与现状完全一致,构建 CUDAExtension(.cpp + .cu),不做任何改动
  - `cpu`:跳过 CUDA 检查,改用 `CppExtension`,编译源为现有 `csrc/*.cpp` + `csrc/cpu/*_cpu.cpp`,并定义宏 `-DVLLM_CPU_OPS` 用于源码内 CPU/CUDA 隔离
- 编译产物模块名保持不变(`vllm.cache_ops`、`vllm.attention_ops`、`vllm.pos_encoding_ops`、`vllm.layernorm_ops`、`vllm.activation_ops`),Python 调用层无需任何改动
- 新增 CPU 算子测试 `tests/kernels/test_cpu_ops.py`:覆盖全部 10 个算子,以纯 torch 参考实现做正确性比对;若检测到 GPU 可用,额外做 CPU 输出 vs CUDA 输出的交叉一致性比对
- **不修改**现有 `csrc/*.cpp`、`csrc/*.cu` 及任何 Python 推理代码

## Impact
- Affected specs: 无既有 spec,新建 `implement-cpu-ops`
- Affected code:
  - 新增:`csrc/cpu/activation_cpu.cpp`、`csrc/cpu/cache_cpu.cpp`、`csrc/cpu/layernorm_cpu.cpp`、`csrc/cpu/pos_encoding_cpu.cpp`、`csrc/cpu/attention_cpu.cpp`
  - 新增:`tests/kernels/test_cpu_ops.py`
  - 修改:`setup.py`(新增 CPU 构建分支)
- 范围之外(Out of Scope):全模型端到端 CPU 推理(Python 侧 worker/model_loader 的设备选择、xformers 的 prompt attention 均依赖 CUDA,不在本次范围内);本 spec 仅覆盖算子层

## ADDED Requirements

### Requirement: CPU 算子实现
系统 SHALL 在 `csrc/cpu/` 下提供与 CUDA 版本语义一致的 CPU C++ 实现覆盖全部 10 个算子,支持 float32/half/bfloat16 三种 dtype,处理与 CUDA 版本相同的张量布局(stride、paged KV cache 布局 `[num_blocks, num_heads, head_size/x, block_size, x]` 等),并对 CPU 设备与非连续输入做 TORCH_CHECK 校验。

#### Scenario: silu_and_mul 在 CPU 上计算正确
- **WHEN** 调用 `activation_ops.silu_and_mul(out, x)`,x 为 CPU 上的 `[num_tokens, 2d]` 张量
- **THEN** `out[t, i] == silu(x[t, i]) * x[t, d + i]`,与 `F.silu(x1) * x2` 参考值在容差内一致

#### Scenario: rms_norm 在 CPU 上计算正确
- **WHEN** 调用 `layernorm_ops.rms_norm(out, input, weight, epsilon)`,张量均在 CPU
- **THEN** `out[t, i] == (input[t, i] * rsqrt(mean(input[t,:]^2) + epsilon)) * weight[i]`,在容差内一致

#### Scenario: rotary_embedding_neox 在 CPU 上计算正确
- **WHEN** 调用 `pos_encoding_ops.rotary_embedding_neox(positions, query, key, head_size, cos_sin_cache)`,张量均在 CPU
- **THEN** query/key 按 GPT-NeoX 旋转位置编码就地更新,与 torch 参考实现(或 CUDA 输出)在容差内一致

#### Scenario: cache 系列算子在 CPU 上计算正确
- **WHEN** 分别调用 `swap_blocks`/`copy_blocks`/`reshape_and_cache`/`gather_cached_kv`,张量均在 CPU
- **THEN** 块搬运、块复制、paged KV 写入与读取回填的结果与参考实现逐元素一致

#### Scenario: single_query_cached_kv_attention 在 CPU 上计算正确
- **WHEN** 调用 `attention_ops.single_query_cached_kv_attention(out, query, key_cache, value_cache, scale, block_tables, context_lens, block_size, max_context_len)`,张量均在 CPU
- **THEN** 输出与逐 token 朴素 attention 参考(softmax(q·kᵀ·scale)·v,按 block_table 从 paged cache 取 K/V)在容差(atol=1e-3)内一致

### Requirement: CUDA/CPU 构建隔离
系统 SHALL 通过环境变量 `VLLM_TARGET_DEVICE` + 宏 `VLLM_CPU_OPS` 在构建期隔离 CUDA 与 CPU:
- `VLLM_TARGET_DEVICE=cpu` 时 SHALL 使用 CppExtension 构建 CPU 版本,不依赖 nvcc/CUDA
- 默认或 `VLLM_TARGET_DEVICE=cuda` 时 SHALL 保持现有 CUDA 构建完全不变
- `VLLM_CPU_OPS` 宏 SHALL 作为源码内 CPU/CUDA 分支的隔离标志

#### Scenario: CPU 构建成功且无需 CUDA
- **WHEN** 在 conda 环境 env_vllm 中执行 `VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace`
- **THEN** 5 个 `vllm.*_ops` 模块编译为 CPU 版 .so 并生成在 `vllm/` 源目录下,构建过程不要求 nvcc

#### Scenario: CUDA 构建行为不变
- **WHEN** 不设置 `VLLM_TARGET_DEVICE` 或设为 `cuda` 构建
- **THEN** setup.py 走原有 CUDAExtension 流程,源文件与产物与现状一致

### Requirement: CPU 算子测试验证
系统 SHALL 提供覆盖全部 10 个算子的 CPU 测试(`tests/kernels/test_cpu_ops.py`),以纯 torch 参考实现校验正确性;当 GPU 可用时 SHALL 额外比对 CPU 输出与 CUDA 输出的一致性;测试 SHALL 以 `python tests/kernels/test_cpu_ops.py` 直接运行并通过。

#### Scenario: 全部 CPU 算子测试通过
- **WHEN** 在 env_vllm 环境中以 CPU 构建产物运行 `python tests/kernels/test_cpu_ops.py`
- **THEN** 覆盖 float32/half/bfloat16 与多组形状的全部断言通过,无失败

#### Scenario: CPU 与 CUDA 输出交叉一致(GPU 可用时)
- **WHEN** 机器存在 GPU 且 CUDA 构建可用
- **THEN** 相同输入下 CPU 版与 CUDA 版算子输出在容差内一致(atol=1e-3, rtol=1e-5)
