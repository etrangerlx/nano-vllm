# 更新构建/编译/测试文档 Spec

## Why
项目已完成算子层与端到端的 CPU/CUDA 双路径支持(构建期开关 `VLLM_TARGET_DEVICE`、运行时开关 `VLLM_DEVICE`),但 `docs/source` 中没有任何关于如何构建、编译与测试验证的文档,用户无法得知 CPU 构建方式与测试方法。

## What Changes
- 新增文档页 `docs/source/getting_started/build_and_test.rst`(英文 RST,与现有文档风格一致),内容包括:
  - 从源码构建:CUDA 构建(默认)与 CPU 构建(`VLLM_TARGET_DEVICE=cpu`,含 `-DVLLM_CPU_OPS`、`-fopenmp`、无需 GPU/nvcc)
  - in-place 构建(`python setup.py build_ext --inplace`)与 `pip install -e .` 两种方式,以及构建产物(.so)所在位置
  - 运行时设备选择:`VLLM_DEVICE`(`cuda` 默认 / `cpu`),及其与构建期 `VLLM_TARGET_DEVICE` 的优先级关系
  - 算子级测试:`python tests/kernels/test_cpu_ops.py`(含 PYTHONPATH 注意事项:从项目根运行,避免误用 site-packages 的 CUDA vllm)
  - 端到端推理测试:`examples/offline_inference.py` 在 CPU(`VLLM_DEVICE=cpu`)与默认 CUDA 下的运行方式
- 更新 `docs/source/getting_started/installation.rst`:在 Build from source 部分补充 `VLLM_TARGET_DEVICE` 设备选择说明并链接新页面
- 更新 `docs/source/index.rst`:在 Getting Started toctree 注册 `getting_started/build_and_test`

## Impact
- Affected specs: 无(纯文档变更,不涉及既有 spec 的能力需求)
- Affected code:
  - 新增 `docs/source/getting_started/build_and_test.rst`
  - 修改 `docs/source/getting_started/installation.rst`(仅追加设备构建说明)
  - 修改 `docs/source/index.rst`(仅追加 toctree 条目)
- 不改动任何 Python/C++ 源码

## ADDED Requirements

### Requirement: 构建文档
文档 SHALL 描述两种目标设备的源码构建方式:
- CUDA 构建(默认):`python setup.py build_ext --inplace` 或 `pip install -e .`
- CPU 构建:`VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace`,并说明其宏/编译选项与无需 GPU 的特点

#### Scenario: 用户按文档执行 CPU 构建
- **WHEN** 用户按文档执行 `VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace`
- **THEN** 在 `vllm/` 源目录产出 5 个 CPU 版算子模块 .so(cache_ops/attention_ops/pos_encoding_ops/layernorm_ops/activation_ops)

### Requirement: 运行时设备选择文档
文档 SHALL 说明运行时环境变量 `VLLM_DEVICE` 的取值(`cuda` 默认 / `cpu`)与优先级(`VLLM_DEVICE` > `VLLM_TARGET_DEVICE` > 默认 `cuda`)。

#### Scenario: 用户按文档运行 CPU 端到端推理
- **WHEN** 用户按文档执行 `VLLM_DEVICE=cpu python examples/offline_inference.py`(PYTHONPATH 指向项目根)
- **THEN** opt-125m 在 CPU 上完成生成并打印 4 条 prompt 的输出

### Requirement: 测试文档
文档 SHALL 说明算子级测试的运行方式与导入陷阱(sys.path 解析优先级,需保证项目根优先于 site-packages)。

#### Scenario: 用户按文档运行算子测试
- **WHEN** 用户按文档从项目根执行 `python tests/kernels/test_cpu_ops.py`
- **THEN** 测试加载源码目录的 CPU 构建(而非 site-packages 的 CUDA 版),全部算子测试通过
