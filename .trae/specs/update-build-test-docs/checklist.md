# Checklist

- [x] `docs/source/getting_started/build_and_test.rst` 存在,含 Build from source / Runtime device selection / Testing 三部分
- [x] 文档中 CUDA 构建命令与 `setup.py` 实际行为一致(默认 `VLLM_TARGET_DEVICE=cuda`)
- [x] 文档中 CPU 构建命令 `VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace` 与实际行为一致,并说明宏/选项与产物 .so
- [x] 文档正确说明 `VLLM_DEVICE` 优先级:`VLLM_DEVICE` > `VLLM_TARGET_DEVICE` > 默认 `cuda`(与 `vllm/utils.py::get_device` 一致)
- [x] 文档包含算子测试运行方式及 sys.path 导入陷阱说明
- [x] 文档包含端到端推理测试在 CPU 与 CUDA 下的运行方式
- [x] `installation.rst` 的 Build from source 部分已追加设备选择说明并链接新页面,原有内容未被删除或改写
- [x] `index.rst` toctree 已注册 `getting_started/build_and_test`,原有条目未变
- [x] 文档中抽查的命令经实际运行验证有效(CPU 构建/测试或等价检查)
- [x] RST 语法正确(sphinx 可编译,或结构/链接经人工核对)
