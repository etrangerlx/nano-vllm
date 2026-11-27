# Tasks

- [x] Task 1: setup.py 增加 CPU 构建分支(环境变量 + 宏隔离)
  - [x] SubTask 1.1: 读取环境变量 `VLLM_TARGET_DEVICE`(默认 `cuda`);`cpu` 时跳过 CUDA 检查与 nvcc 校验
  - [x] SubTask 1.2: `cpu` 时用 `torch.utils.cpp_extension.CppExtension` 构建 5 个模块,源为 `csrc/*.cpp` + `csrc/cpu/*_cpu.cpp`,加 `-DVLLM_CPU_OPS`(及 `-fopenmp`)宏;`cuda` 时保持现有 CUDAExtension 配置不变(经 git diff 确认逐字一致)
- [x] Task 2: 实现 CPU 算子 `csrc/cpu/activation_cpu.cpp` 与 `csrc/cpu/layernorm_cpu.cpp`
  - [x] SubTask 2.1: `silu_and_mul`:OpenMP 逐 token 循环,`out[t,i] = x/(1+exp(-x)) * y`,float32 计算再转回目标 dtype
  - [x] SubTask 2.2: `rms_norm`:逐 token 用 float 累加方差,`out = x * rsqrt(mean(x²)+ε) * w`,float32 中间计算
  - [x] SubTask 2.3: 均含 CPU 设备 TORCH_CHECK、AT_DISPATCH(float/half/bfloat16)与连续性处理
- [x] Task 3: 实现 CPU 算子 `csrc/cpu/pos_encoding_cpu.cpp`
  - [x] SubTask 3.1: `rotary_embedding_neox`:按 CUDA kernel 相同索引(x/y 半旋转维度、stride、per-head)就地更新 query/key
- [x] Task 4: 实现 CPU 算子 `csrc/cpu/cache_cpu.cpp`
  - [x] SubTask 4.1: `swap_blocks`:按 block_mapping 逐块 memcpy(仅 CPU↔CPU)
  - [x] SubTask 4.2: `copy_blocks`:按 key/value cache 指针列表与 block_mapping 逐元素复制
  - [x] SubTask 4.3: `reshape_and_cache`:按 CUDA kernel 的索引映射(含 x 维 packing)写入 paged KV cache,支持 key/value stride
  - [x] SubTask 4.4: `gather_cached_kv`:反向索引映射,从 paged cache 读回连续 K/V
- [x] Task 5: 实现 CPU 算子 `csrc/cpu/attention_cpu.cpp`
  - [x] SubTask 5.1: `single_query_cached_kv_attention`:逐 seq/_head 遍历 context_len(经 block_table 取 paged K/V),scale 后 softmax,加权求和 V,float32 累加
- [x] Task 6: CPU 构建 + 编写并运行测试验证
  - [x] SubTask 6.1: `VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace` 编译通过,产出 5 个 CPU 版 .so
  - [x] SubTask 6.2: 编写 `tests/kernels/test_cpu_ops.py`:10 个算子的 CPU 正确性测试(torch 参考实现),覆盖 float/half/bfloat16 与多形状
  - [x] SubTask 6.3: `python tests/kernels/test_cpu_ops.py` 全部通过(3 次连续运行通过)
  - [x] SubTask 6.4: GPU 可用时 CPU vs CUDA 输出交叉比对全部一致(30 组输出)
  - [x] SubTask 6.5: 回归验证 `VLLM_TARGET_DEVICE` 默认/cuda 路径:git diff 确认 CUDA 分支源文件与 flags 与改动前逐字一致

# Task Dependencies
- Task 2~5 相互独立,可并行;均只依赖 Task 1 确定的源文件布局约定
- Task 6 依赖 Task 1~5 全部完成
