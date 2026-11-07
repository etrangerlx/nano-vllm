"""验证 Qwen3-0.6B 导出的 ONNX 模型：
1. 图结构检查：节点数、算子统计、是否存在 If/Loop/Scan 等子图
2. onnxruntime 加载 + 自回归生成推理验证
"""
import time
from collections import Counter

import onnx
import onnxruntime as ort
import torch
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForCausalLM

MODEL_DIR = "/workspace/project/nano-vllm/qwen3_onnx"

# ============ 1. 图结构检查 ============
print("=" * 60)
print("[1] ONNX 图结构检查")
print("=" * 60)
m = onnx.load(f"{MODEL_DIR}/model.onnx", load_external_data=False)
g = m.graph

op_counts = Counter(n.op_type for n in g.node)
print(f"IR version: {m.ir_version}, opset: {[ (o.domain or 'ai.onnx', o.version) for o in m.opset_import ]}")
print(f"主图节点总数: {len(g.node)}")
print(f"输入: {[i.name for i in g.input][:6]} ... (共 {len(g.input)} 个)")
print(f"输出数量: {len(g.output)}")

# 检查含子图的控制流/高阶算子
CONTROL_OPS = {"If", "Loop", "Scan", "SequenceMap"}
control_nodes = [n for n in g.node if n.op_type in CONTROL_OPS]
print(f"\n控制流算子 (If/Loop/Scan): {len(control_nodes)} 个")

# 递归统计所有层级的子图
def count_subgraphs(graph, depth=0):
    total = 0
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                total += 1
                total += count_subgraphs(attr.g, depth + 1)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                total += len(attr.graphs)
    return total

print(f"全图嵌套子图总数: {count_subgraphs(g)}")

print("\nTop-15 算子分布:")
for op, cnt in op_counts.most_common(15):
    print(f"  {op:25s} x {cnt}")

# ============ 2. onnxruntime 推理 ============
print("\n" + "=" * 60)
print("[2] onnxruntime 推理验证 (CPUExecutionProvider)")
print("=" * 60)

# 先看原始 session 的输入输出签名
sess = ort.InferenceSession(f"{MODEL_DIR}/model.onnx", providers=["CPUExecutionProvider"])
ins = sess.get_inputs()
print(f"ORT 输入 ({len(ins)} 个):")
for i in ins[:8]:
    print(f"  {i.name:30s} {i.shape}")
print(f"  ... 其余 {len(ins) - 8} 个为 past_key_values.*")
print(f"实际使用 EP: {sess.get_providers()}")

# 手写自回归生成循环（绕开 optimum 0.1.0 的 cache shape bug：
# 它按 hidden/num_heads=64 初始化 KV cache，而 Qwen3 head_dim=128）
import numpy as np

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM = 28, 8, 128
EOS = tokenizer.eos_token_id

def generate(text, max_new_tokens=64):
    enc = tokenizer(text, return_tensors="np")
    input_ids = enc["input_ids"].astype(np.int64)
    attn = enc["attention_mask"].astype(np.int64)
    batch, seq = input_ids.shape
    past = {f"past_key_values.{i}.{kv}": np.zeros((batch, NUM_KV_HEADS, 0, HEAD_DIM), np.float32)
            for i in range(NUM_LAYERS) for kv in ("key", "value")}
    pos = np.broadcast_to(np.arange(seq, dtype=np.int64)[None], (batch, seq)).copy()
    out_names = [o.name for o in sess.get_outputs()]
    generated = []
    t0 = time.time()
    for _ in range(max_new_tokens):
        outs = sess.run(None, {"input_ids": input_ids, "attention_mask": attn,
                               "position_ids": pos, **past})
        next_id = int(outs[0][0, -1].argmax())
        if next_id == EOS:
            break
        generated.append(next_id)
        past = {name.replace("present", "past_key_values", 1): val
                for name, val in zip(out_names[1:], outs[1:])}
        input_ids = np.array([[next_id]], dtype=np.int64)
        attn = np.concatenate([attn, np.ones((batch, 1), np.int64)], axis=1)
        pos = (pos[:, -1:] + 1)
    dt = time.time() - t0
    return generated, dt

prompts = [
    "Give me a short introduction to large language model.",
    "用一句话介绍什么是大语言模型。",
]
for prompt in prompts:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    gen, dt = generate(text)
    print(f"\nPrompt: {prompt}")
    print(f"Output: {tokenizer.decode(gen, skip_special_tokens=True)}")
    print(f"({len(gen)} tokens, {dt:.1f}s, {len(gen)/dt:.1f} tok/s on CPU)")

# ============ 3. 与 PyTorch 原始模型对比 top-1 ============
print("\n" + "=" * 60)
print("[3] 与 PyTorch 原始模型 logits 对比")
print("=" * 60)
from transformers import AutoModelForCausalLM

hf_model = AutoModelForCausalLM.from_pretrained("/workspace/models/Qwen3-0.6B", torch_dtype=torch.float32)
hf_model.eval()

text = "The capital of France is"
ids = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    ref = hf_model(**ids).logits[0, -1]

# ORT 前向（补齐 position_ids 和空 past）
import numpy as np
b, s = ids["input_ids"].shape
ort_inputs = {
    "input_ids": ids["input_ids"].numpy(),
    "attention_mask": ids["attention_mask"].numpy(),
    "position_ids": np.broadcast_to(np.arange(s, dtype=np.int64)[None], (b, s)).copy(),
}
ort_inputs.update({f"past_key_values.{i}.{kv}": np.zeros((b, NUM_KV_HEADS, 0, HEAD_DIM), np.float32)
                   for i in range(NUM_LAYERS) for kv in ("key", "value")})
ort_out = sess.run(None, ort_inputs)
onnx_logits = torch.from_numpy(ort_out[0][0, -1])

diff = (ref - onnx_logits).abs().max().item()
agree = (ref.argmax() == onnx_logits.argmax()).item()
print(f"max |logit diff| = {diff:.6f}, top-1 token 一致: {agree}")
print(f"HF top-1: {tokenizer.decode(ref.argmax())!r} | ONNX top-1: {tokenizer.decode(onnx_logits.argmax())!r}")
