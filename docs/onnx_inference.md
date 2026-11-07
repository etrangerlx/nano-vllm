# ONNX / ONNX Runtime 推理原理

## 1. ONNX 是什么

ONNX（Open Neural Network Exchange）是一种开放的模型交换格式，核心是把
训练好的模型表示为一个**静态计算图**：

- **节点（Node）**：算子（MatMul、Add、LayerNormalization……），有名称、
  输入输出、属性；
- **边（ValueInfo / Tensor）**：节点之间流动的张量，形状和 dtype 在图中声明；
- **初始izers**：常量张量，即模型权重（大模型通常存为外部数据文件
  `model.onnx_data`，图文件本身只有几 MB）；
- **图（Graph）**：节点的拓扑排序集合，外加输入/输出签名。

图可以嵌套：少数高阶/控制流算子（`If`、`Loop`、`Scan`）的图体会以
**子图（subgraph）** 形式作为算子属性存在。纯前馈的 Transformer
单步 forward 不含控制流，因此导出结果是**一张扁平主图，没有子图**
（Qwen3-0.6B 实测：7667 个节点，0 个控制流算子，0 个子图）。

ONNX 只定义"算什么"，不负责"怎么算"——执行交给推理引擎。

## 2. ONNX Runtime 的执行流程

ONNX Runtime（ORT）加载模型后按以下步骤工作：

```
model.onnx
   │  ① 解析图、类型/形状推导（shape inference）
   ▼
② 图优化（graph optimizations，分级 O1~O4）
   - 常量折叠（constant folding）：编译期算掉只依赖常量的子表达式
   - 算子融合（fusion）：如 MatMul+Add → Gemm，Attention/RoPE 融合算子
   - 冗余消除：去掉无用 Cast/Transpose、死节点
   ▼
③ 算子分配（partitioning / placement）
   - 按优先级把每个算子分配给能执行它的 Execution Provider (EP)
   - CUDA EP 不支持的算子回退 CPU EP，图被切成若干分区交替执行，
     分区边界产生 host↔device 拷贝（应尽量减少）
   ▼
④ 执行：内核调用（cuBLAS/cuDNN/MLAS 等后端）逐算子计算
```

**Execution Provider（EP）** 是 ORT 的后端抽象：

- `CPUExecutionProvider`：一定可用，x86 上走 MLAS/oneDNN 内核；
- `CUDAExecutionProvider` / `TensorrtExecutionProvider`：NVIDIA GPU
  （需要安装 `onnxruntime-gpu` 而非 `onnxruntime`）；
- 创建 `InferenceSession` 时按列表顺序声明优先级，如
  `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`。

查看模型实际落在哪些 EP 上：`sess.get_providers()`；
每个算子的归属可在 SessionOptions 中开 profiling 或 verbose 日志观察。

### 2.1 算子分配：节点是怎么被分给各个 EP 的

每个 EP 在注册时提供一张 **kernel 注册表**，匹配条件包括：
算子类型 + domain + opset 版本区间 + **输入 dtype**。分配按 `providers`
列表的优先级从高到低进行，但两类 EP 的机制不同：

- **Kernel-based EP**（CPU、CUDA）：ORT 按拓扑序**逐节点**查询注册表，
  节点分给优先级最高的、有匹配 kernel 的 EP；
- **Compiling EP**（TensorRT、OpenVINO、QNN 等）：ORT 调用其
  `GetCapability()` 接口，EP 返回自己能整体接管的**子图集合**，
  这些子图被整体交给 EP 编译成单个"融合节点"执行。

任何节点在所有非 CPU EP 上都找不到 kernel 时，由 CPU EP 兜底——CPU EP
的算子覆盖最全，所以表现为"回退 CPU"；若连 CPU 都不支持（如 dtype 无人
实现）则加载即报错。

### 2.2 图切分：分配结果如何影响执行

节点归属确定后，图被切成若干**同 EP 连续分区**。执行按拓扑序依次跑各
分区，分区边界处的中间张量必须跨设备搬运：

```
[CUDA 分区] → (D2H memcpy) → [CPU 分区] → (H2D memcpy) → [CUDA 分区] → ...
```

- 每次切换带来一次同步 + host↔device 拷贝，延迟 µs~ms 级；
- 大模型 prefill 一次执行，几十次切换尚可容忍；但 **decode 每生成
  一个 token 就完整跑一遍图**，分区越多，每步的固定开销越大——这是
  小模型用 ORT-GPU 推理时常见的性能杀手；
- 切分数量取决于"回退算子"的分布：零星散布的 CPU 算子会把图切得很碎。

常见的 CUDA EP 回退原因：

| 原因 | 典型表现 |
|---|---|
| dtype 不支持 | int64 的 Shape/Gather/Unsqueeze 等 shape 计算算子大量回退 |
| 算子无 CUDA kernel | 冷门或新算子、某些控制流算子 |
| opset 版本超范围 | EP 尚未跟上导出所用的 opset |
| bf16 覆盖差 | bf16 图回退远多于 fp16/fp32，建议导出前转 dtype |

### 2.3 如何观察和控制切分

观察手段：

```python
so = ort.SessionOptions()
so.log_severity_level = 0                 # verbose：逐节点打印 provider 归属与分区
so.optimized_model_filepath = "opt.onnx"  # dump 优化+分配后的图，节点带 provider 属性
so.enable_profiling = True                # run 后 sess.end_profiling() 得 json，可见 memcpy 次数
sess = ort.InferenceSession("model.onnx", so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

控制手段：

```python
# 禁止 CPU 回退：有不支持的算子直接报错，用于暴露隐性回退
sess.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
# TensorRT 等 compiling EP 可在 provider_options 中调节切分粒度
# 如 ("TensorrtExecutionProvider", {"trt_max_partition_iterations": ...})
```

导出侧的减少回退手段：统一权重与激活 dtype（fp16/fp32）、选择各 EP 都
支持的 opset、用 `optimum-cli --optimize O2` 让融合先发生（融合算子通常
有 CUDA kernel，可减少碎算子数量）。

### 2.4 本次 Qwen3-0.6B 的实际情况

当前环境安装的是 CPU 版 `onnxruntime`（`get_providers()` 只有
`CPUExecutionProvider`），整图一个分区，不存在切分。若换装
`onnxruntime-gpu` 并启用 CUDA EP：fp32 主干算子（MatMul/Gemm、Add、Mul
等）全部有 CUDA kernel；但导出图中大量的 shape 计算小算子（Shape、
Gather、Unsqueeze、Concat 的 int64 路径，本次实测 Top-15 算子中占了
相当比例）会回退 CPU，形成"GPU 主干 + CPU 碎算子"交替的多分区结构，
这也是多数 Transformer 直接导出后在 ORT-GPU 上的典型形态。

## 3. 动态轴与形状

导出时用符号维度（如 `batch_size`、`sequence_length`）替代固定整数，
同一张图即可服务任意 batch 和序列长度。ORT 在每次 `run()` 时按实际输入
形状完成剩余的形状推导与内核选择，无需重新编译。

## 4. 生成式模型的 KV cache 导出模式

自回归生成把计算分成两个阶段，但**共用同一张 ONNX 图**：

```
Prefill（首步）                    Decode（之后每步）
input_ids:  [B, S]                 input_ids:  [B, 1]   ← 上一步采样出的 token
past seq = 0（空 cache）            past seq = S + t
      │                                  │
      ▼                                  ▼
 logits[..., -1]                    logits[..., -1]
 present.* = 全部 K/V               present.* = 旧 cache 拼接本步 K/V
      │                                  │
      └── 采样出第 1 个 token ────────────┘
```

- 导出任务选 `text-generation-with-past`，KV cache 成为显式输入
  `past_key_values.*` 和输出 `present.*`；
- 每一步把上一步输出的 `present.*` 重命名回 `past_key_values.*` 喂入，
  同时更新 `attention_mask`（长度 +1）和 `position_ids`（+1）；
- cache 张量形状如 `[B, num_kv_heads, past_len, head_dim]`，第 3 维是动态轴，
  prefill 时传长度为 0 的空张量即可；
- 采样（argmax/top-k/top-p）不在图内，由 Python 侧完成——这正是导出图
  不含控制流子图的原因。

## 5. 数值一致性

导出本质是把 PyTorch 算子一对一映射为 ONNX 算子，fp32 下与原模型
logits 的最大误差通常在 1e-4 量级（本次 Qwen3-0.6B 实测 6.5e-5，
top-1 token 完全一致）。误差来源是浮点求和顺序、融合后精度路径不同。
转 fp16 后误差会增大，但对生成任务一般无感。

## 6. 性能定位

ORT 通用图执行缺乏 PagedAttention、连续批处理（continuous batching）、
前缀缓存等 LLM 专用优化，吞吐明显低于 vLLM / nano-vllm。适用场景：
跨平台部署、无 vLLM 依赖的环境、正确性交叉验证、边缘设备。若要在 ORT
体系内做高性能生成，可用 `onnxruntime-genai`（自带生成循环、融合算子
和 GPU 优化）。
