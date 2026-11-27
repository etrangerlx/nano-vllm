# Tasks

- [x] Task 1: 新增 `docs/source/getting_started/build_and_test.rst`
  - [x] SubTask 1.1: 编写"Build from source"章节:CUDA 默认构建与 `VLLM_TARGET_DEVICE=cpu` CPU 构建(命令、宏/编译选项说明、无需 GPU/nvcc、产物 .so 位置、in-place 与 `pip install -e .` 两种方式)
  - [x] SubTask 1.2: 编写"Runtime device selection"章节:`VLLM_DEVICE` 取值与优先级(`VLLM_DEVICE` > `VLLM_TARGET_DEVICE` > 默认 `cuda`)
  - [x] SubTask 1.3: 编写"Testing"章节:算子级测试 `tests/kernels/test_cpu_ops.py` 运行方式与 PYTHONPATH/sys.path 导入陷阱说明;端到端测试 `examples/offline_inference.py` 在 CPU(`VLLM_DEVICE=cpu`)与默认 CUDA 下的运行方式
- [x] Task 2: 更新 `docs/source/getting_started/installation.rst`
  - [x] SubTask 2.1: 在 Build from source 部分追加 `VLLM_TARGET_DEVICE` 设备选择说明,并链接 `build_and_test` 页面
- [x] Task 3: 更新 `docs/source/index.rst` 并验证文档
  - [x] SubTask 3.1: 在 Getting Started toctree 中注册 `getting_started/build_and_test`
  - [x] SubTask 3.2: 验证:三份文档中的每条命令与项目实际行为一致(至少抽查 CPU 构建、`VLLM_DEVICE` 默认值、算子测试可运行);若环境有 sphinx 则编译一次确认 RST 语法无误

# Task Dependencies
- Task 2、Task 3 的 SubTask 3.1 依赖 Task 1(链接与注册目标需先存在)
- Task 3 的 SubTask 3.2 依赖 Task 1、2 全部完成
