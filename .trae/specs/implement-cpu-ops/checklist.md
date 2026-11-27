# Checklist

- [x] `csrc/cpu/` 下 5 个 CPU 实现文件覆盖全部 10 个算子,函数签名与 csrc/*.cpp 声明一致
- [x] CPU 实现支持 float32/half/bfloat16,中间计算使用 float32
- [x] CPU 实现含 CPU 设备 TORCH_CHECK;attention/cache 算子正确处理 stride 与 paged cache 布局
- [x] setup.py:未设置 `VLLM_TARGET_DEVICE` 时构建配置与改动前完全一致(CUDAExtension + .cu,git diff 逐字一致)
- [x] setup.py:`VLLM_TARGET_DEVICE=cpu` 时用 CppExtension,编译 `csrc/*.cpp` + `csrc/cpu/*_cpu.cpp`,定义 `-DVLLM_CPU_OPS`(+`-fopenmp`),不依赖 nvcc
- [x] 产物模块名不变:`vllm.cache_ops`/`attention_ops`/`pos_encoding_ops`/`layernorm_ops`/`activation_ops`
- [x] 未修改任何现有 csrc/*.cpp、csrc/*.cu、Python 推理代码(仅 setup.py 新增 CPU 分支)
- [x] `VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace` 编译成功,.so 生成于 vllm/ 源目录
- [x] `python tests/kernels/test_cpu_ops.py` 覆盖 10 个算子 × 3 种 dtype 并全部通过(连续 3 次)
- [x] GPU 可用场景下 CPU 与 CUDA 算子输出交叉比对通过(30 组输出;容差按 dtype 分级:float32 atol=1e-5、half atol=2e-3、bf16 atol=1.5e-2,rtol=1e-5;均为 float32 中间计算的 ulp 级舍入差异)
- [x] 默认(cuda)构建分支经检查未受影响
