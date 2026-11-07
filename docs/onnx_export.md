# Qwen3-0.6B 导出 ONNX

## 环境依赖

在 `env_nanovllm` 中安装：

```bash
pip install onnx "optimum[onnxruntime]"
```

注意：`optimum-onnx` 当前（0.1.0）不支持 transformers 5.x，安装时会把
transformers 降级到 4.57.6、huggingface_hub 降级到 0.36.2、tokenizers 降级到 0.22.2。
已验证不影响 nano-vllm 的使用。

## 导出命令

```bash
optimum-cli export onnx \
  --model /workspace/models/Qwen3-0.6B \
  --task text-generation-with-past \
  --no-post-process \
  ./qwen3_onnx
```

参数说明：

| 参数 | 作用 |
|---|---|
| `--task text-generation-with-past` | 必须带 `-with-past`，把 KV cache 导出为模型的输入/输出，否则无法做增量推理 |
| `--no-post-process` | 跳过导出后的 merge/optimize 后处理（本次验证用原始导出图） |
| `--dtype {fp32,fp16,bf16}` | 可选，默认随权重。Qwen3 官方权重为 bf16，ORT 对 bf16 支持差，建议 fp32 或 fp16 |

## 导出产物

```
qwen3_onnx/
├── model.onnx            # 计算图（opset 18，约 1.4MB）
├── model.onnx_data       # 外部权重数据（fp32，约 3GB）
├── config.json / generation_config.json
└── tokenizer.json / vocab.json / merges.txt ...  # 分词器文件
```

导出过程会自动用 PyTorch 原模型做数值校验，各输出（含 28 层 KV cache）
最大误差约 1e-4 ~ 5e-4，属 fp32 正常范围。

## 导出后的模型签名

- 输入 59 个：
  - `input_ids`: `[batch_size, sequence_length]`
  - `attention_mask`: `[batch_size, past_sequence_length + sequence_length]`
  - `position_ids`: `[batch_size, sequence_length]`
  - `past_key_values.{0..27}.{key,value}`: `[batch_size, 8, past_sequence_length, 128]`
- 输出 57 个：`logits` + `present.{0..27}.{key,value}`
- `batch_size` / `sequence_length` / `past_sequence_length` 均为动态轴，
  prefill 与 decode 共用同一张图。

## 已知坑

`optimum-onnx 0.1.0` 的 `ORTModelForCausalLM` 按 `hidden_size / num_attention_heads = 64`
初始化 KV cache，而 Qwen3 实际 `head_dim = 128`（config 中单独指定），直接
`model.generate()` 会报维度不匹配：

```
Got invalid dimensions for input: past_key_values.9.value
index: 3 Got: 64 Expected: 128
```

绕过方法：不用 `ORTModelForCausalLM`，直接用 `onnxruntime.InferenceSession`
手写自回归循环，参考仓库根目录的 `onnx_infer_check.py`。
