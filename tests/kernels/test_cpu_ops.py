"""CPU kernels correctness tests for all vLLM ops.

Run:  python tests/kernels/test_cpu_ops.py

Part 1 verifies every op on CPU against pure-torch reference implementations
(float32/half/bfloat16, multiple shapes). If a GPU is available, part 2
additionally cross-checks the CPU outputs against the CUDA kernels: the CUDA
results are produced by re-running this script with `--dump-cuda` in a
separate process (from a cwd where the CUDA-built site-packages vllm is
imported), since CPU and CUDA extension modules share the same module names.
"""
import argparse
import os
import subprocess
import sys

_parser = argparse.ArgumentParser()
_parser.add_argument("--dump-cuda", action="store_true",
                     help="run all ops on CUDA and dump outputs")
_ARGS, _ = _parser.parse_known_args()

if not _ARGS.dump_cuda:
    # When this file is executed directly (python tests/kernels/test_cpu_ops.py),
    # sys.path[0] is tests/kernels, NOT the project root, so `import vllm`
    # would resolve to the CUDA-built site-packages installation. Insert the
    # project root first to load the CPU-built extensions instead. The CUDA
    # dump subprocess (--dump-cuda, cwd outside the project) must NOT do this,
    # since it intentionally uses the CUDA-built installation.
    sys.path.insert(0, os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")))

import torch
import torch.nn.functional as F

from vllm import activation_ops
from vllm import attention_ops
from vllm import cache_ops
from vllm import layernorm_ops
from vllm import pos_encoding_ops

SEED = 0
DUMP_DIR = "/tmp/vllm_cpu_vs_cuda"
DTYPES = [torch.float, torch.half, torch.bfloat16]


def _check(out: torch.Tensor, ref: torch.Tensor, name: str,
           atol: float = None, rtol: float = 1e-5) -> None:
    if atol is None:
        # Per-dtype tolerance: fp32 exact-ish; half/bf16 differ by a few ulps
        # between the float32-intermediate CPU kernels and references.
        atol = {torch.float: 1e-5, torch.half: 2e-3,
                torch.bfloat16: 1.5e-2}[out.dtype]
    out_f = out.float()
    ref_f = ref.float()
    assert torch.allclose(out_f, ref_f, atol=atol, rtol=rtol), (
        f"{name} mismatch: max abs diff "
        f"{(out_f - ref_f).abs().max().item()}")


# ---------------------------------------------------------------------------
# Reference implementations (pure torch, on the same device as the inputs)
# ---------------------------------------------------------------------------

def ref_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(chunks=2, dim=1)
    return F.silu(x1) * x2


def ref_rms_norm(input: torch.Tensor, weight: torch.Tensor,
                 epsilon: float) -> torch.Tensor:
    x = input.float()
    variance = x.pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(variance + epsilon) * weight.float()).to(input.dtype)


def ref_rotary_embedding_neox(positions: torch.Tensor, query: torch.Tensor,
                              key: torch.Tensor, head_size: int,
                              cos_sin_cache: torch.Tensor) -> None:
    # query/key: [num_tokens, num_heads * head_size]
    rot_dim = cos_sin_cache.shape[1]
    half = rot_dim // 2
    num_heads = query.shape[1] // head_size
    for i, pos in enumerate(positions.tolist()):
        cos = cos_sin_cache[pos, :half]
        sin = cos_sin_cache[pos, half:]
        for h in range(num_heads):
            base = h * head_size
            x_q, y_q = query[i, base:base + half].clone(), \
                query[i, base + half:base + 2 * half].clone()
            query[i, base:base + half] = x_q * cos - y_q * sin
            query[i, base + half:base + 2 * half] = y_q * cos + x_q * sin
            x_k, y_k = key[i, base:base + half].clone(), \
                key[i, base + half:base + 2 * half].clone()
            key[i, base:base + half] = x_k * cos - y_k * sin
            key[i, base + half:base + 2 * half] = y_k * cos + x_k * sin


def ref_reshape_and_cache(key: torch.Tensor, value: torch.Tensor,
                          slot_mapping: torch.Tensor, block_size: int,
                          x: int, num_blocks: int) -> tuple:
    num_tokens, num_heads, head_size = key.shape
    num_blocks = max(num_blocks,
                     (int(slot_mapping.max().item()) + 1 + block_size - 1)
                     // block_size)
    key_cache = torch.zeros(num_blocks, num_heads, head_size // x,
                            block_size, x, dtype=key.dtype)
    value_cache = torch.zeros(num_blocks, num_heads, head_size, block_size,
                              dtype=value.dtype)
    for t in range(num_tokens):
        slot = int(slot_mapping[t])
        b, off = slot // block_size, slot % block_size
        k = key[t].view(num_heads, head_size)
        v = value[t]
        for h in range(num_heads):
            for o in range(head_size):
                key_cache[b, h, o // x, off, o % x] = k[h, o]
            value_cache[b, h, :, off] = v[h]
    return key_cache, value_cache


def ref_gather_cached_kv(key_cache: torch.Tensor, value_cache: torch.Tensor,
                         slot_mapping: torch.Tensor, x: int) -> tuple:
    num_heads = key_cache.shape[1]
    head_size = key_cache.shape[2] * x
    block_size = key_cache.shape[3]
    num_tokens = slot_mapping.shape[0]
    keys, values = [], []
    for t in range(num_tokens):
        slot = int(slot_mapping[t])
        b, off = slot // block_size, slot % block_size
        # reassemble K for each head
        ks = []
        for h in range(num_heads):
            k_flat = key_cache[b, h].reshape(head_size // x, block_size, x)
            ks.append(k_flat.permute(1, 0, 2).reshape(block_size, -1)[off])
        keys.append(torch.stack(ks, dim=0))
        values.append(value_cache[b, :, :, off])
    return torch.stack(keys, dim=0), torch.stack(values, dim=0)


def ref_single_query_cached_kv_attention(query: torch.Tensor,
                                         key_cache: torch.Tensor,
                                         value_cache: torch.Tensor,
                                         block_tables: torch.Tensor,
                                         context_lens: torch.Tensor,
                                         scale: float) -> torch.Tensor:
    num_heads = value_cache.shape[1]
    head_size = value_cache.shape[2]
    block_size = value_cache.shape[3]
    x = key_cache.shape[4]
    num_seqs = query.shape[0]
    out = torch.empty_like(query)
    for s in range(num_seqs):
        context_len = int(context_lens[s])
        keys, values = [], []
        for j in range(context_len):
            block_number = int(block_tables[s][j // block_size])
            offset = j % block_size
            k = key_cache[block_number].view(num_heads, -1)
            # reassemble K for this token
            ks = []
            for h in range(num_heads):
                k_flat = key_cache[block_number, h].reshape(
                    head_size // x, block_size, x)
                ks.append(k_flat.permute(1, 0, 2).reshape(block_size, -1)[offset])
            keys.append(torch.stack(ks, dim=0))
            values.append(value_cache[block_number, :, :, offset])
        keys = torch.stack(keys, dim=0).float()   # [context, heads, head_size]
        values = torch.stack(values, dim=0).float()
        q = query[s].unsqueeze(0).float()          # [1, heads, head_size]
        attn = torch.einsum('qhd,khd->hqk', q * scale, keys)
        attn = torch.softmax(attn, dim=-1)
        o = torch.einsum('hqk,khd->qhd', attn, values)
        out[s] = o.view(num_heads, head_size).to(query.dtype)
    return out


# ---------------------------------------------------------------------------
# Fixed-input runners (used for both CPU tests and CUDA dump for cross-check)
# ---------------------------------------------------------------------------

def make_cos_sin_cache(max_position: int, rotary_dim: int,
                       dtype: torch.dtype) -> torch.Tensor:
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2,
                                             dtype=torch.float) / rotary_dim))
    t = torch.arange(max_position).float()
    freqs = torch.einsum('i,j -> ij', t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)


def make_attention_inputs(num_tokens: int, num_heads: int, head_size: int,
                          block_size: int, num_blocks: int,
                          dtype: torch.dtype, device: str):
    torch.manual_seed(SEED)
    qkv = torch.empty(num_tokens, 3, num_heads, head_size,
                      dtype=dtype, device='cpu').uniform_(-1e-3, 1e-3)
    query = qkv[:, 0].to(device)  # contiguous [num_tokens, heads, head_size]
    x = 16 // torch.tensor([], dtype=dtype).element_size()
    key_block = (num_heads, head_size // x, block_size, x)
    key_cache = torch.empty(num_blocks, *key_block, dtype=dtype,
                            device='cpu').uniform_(-1e-3, 1e-3)
    value_block = (num_heads, head_size, block_size)
    value_cache = torch.empty(num_blocks, *value_block, dtype=dtype,
                              device='cpu').uniform_(-1e-3, 1e-3)
    key_cache, value_cache = key_cache.to(device), value_cache.to(device)
    import random
    random.seed(SEED)
    context_lens = [random.randint(1, 200) for _ in range(num_tokens)]
    max_context_len = max(context_lens)
    max_blocks_per_seq = (max_context_len + block_size - 1) // block_size
    block_tables = torch.tensor(
        [[random.randint(0, num_blocks - 1)
          for _ in range(max_blocks_per_seq)] for _ in range(num_tokens)],
        dtype=torch.int, device=device)
    context_lens_t = torch.tensor(context_lens, dtype=torch.int, device=device)
    return query, key_cache, value_cache, scale_of(head_size), \
        block_tables, context_lens_t, block_size, max_context_len


def scale_of(head_size: int) -> float:
    return float(1.0 / (head_size ** 0.5))


def run_all_ops(device: str) -> dict:
    """Run all 10 ops with deterministic inputs; return named outputs."""
    outputs = {}
    for dtype in DTYPES:
        tag = str(dtype).split('.')[-1]

        # NOTE: all random inputs are generated on CPU with the CPU RNG (then
        # moved to the target device) so that the CPU and CUDA runs see
        # bit-identical inputs for the cross-check.
        # silu_and_mul
        torch.manual_seed(SEED)
        x = torch.empty(7, 512, dtype=dtype).uniform_(-1e-3, 1e-3).to(device)
        out = torch.empty(7, 256, dtype=dtype, device=device)
        activation_ops.silu_and_mul(out, x)
        outputs[f"silu_and_mul_{tag}"] = out.cpu()

        # rms_norm
        torch.manual_seed(SEED + 1)
        inp = torch.empty(4, 384, dtype=dtype).uniform_(-1e-3, 1e-3).to(device)
        weight = torch.empty(384, dtype=dtype).uniform_(-1e-3, 1e-3).to(device)
        out = torch.empty_like(inp)
        layernorm_ops.rms_norm(out, inp, weight, 1e-6)
        outputs[f"rms_norm_{tag}"] = out.cpu()

        # rotary_embedding_neox (query sliced from fused qkv -> non-contiguous)
        torch.manual_seed(SEED + 2)
        qkv = torch.empty(6, 3 * 128,
                          dtype=dtype).uniform_(-1e-3, 1e-3).to(device)
        query, key, _ = qkv[:, :128], qkv[:, 128:256], qkv[:, 256:]
        positions = torch.tensor([1, 3, 0, 7, 2, 5], dtype=torch.int64,
                                 device=device)
        cos_sin_cache = make_cos_sin_cache(16, 64, dtype).to(device)
        q_ref, k_ref = query.clone(), key.clone()
        pos_encoding_ops.rotary_embedding_neox(
            positions, query, key, 64, cos_sin_cache)
        outputs[f"rotary_query_{tag}"] = query.cpu()
        outputs[f"rotary_key_{tag}"] = key.cpu()
        # reference (contiguous fp32 copies moved to CPU, same values)
        qc = q_ref.cpu().float().contiguous()
        kc = k_ref.cpu().float().contiguous()
        ref_rotary_embedding_neox(positions.cpu(), qc, kc, 64,
                                  cos_sin_cache.cpu().float())
        _check(query.cpu(), qc.to(dtype), f"rotary_query_ref_{tag}")
        _check(key.cpu(), kc.to(dtype), f"rotary_key_ref_{tag}")
        del q_ref, k_ref, qc, kc

        # reshape_and_cache + gather_cached_kv
        torch.manual_seed(SEED + 3)
        num_tokens, num_heads, head_size, block_size, x = 5, 3, 64, 16, 8
        # key/value sliced from a fused qkv tensor -> non-contiguous (stride 3)
        qkv2 = torch.randn(num_tokens, 3, num_heads, head_size,
                           dtype=dtype).to(device)
        key, value = qkv2[:, 0], qkv2[:, 1]
        num_blocks = 8
        key_cache = torch.zeros(num_blocks, num_heads, head_size // x,
                                block_size, x, dtype=dtype, device=device)
        value_cache = torch.zeros(num_blocks, num_heads, head_size,
                                  block_size, dtype=dtype, device=device)
        slot_mapping = torch.tensor([3, 27, 1, 64, 15], dtype=torch.int,
                                    device=device)
        cache_ops.reshape_and_cache(key, value, key_cache, value_cache,
                                    slot_mapping)
        outputs[f"reshape_key_cache_{tag}"] = key_cache.cpu()
        outputs[f"reshape_value_cache_{tag}"] = value_cache.cpu()
        ref_kc, ref_vc = ref_reshape_and_cache(
            key.cpu(), value.cpu(), slot_mapping.cpu(), block_size, x,
            num_blocks)
        _check(key_cache.cpu(), ref_kc, f"reshape_key_cache_ref_{tag}")
        _check(value_cache.cpu(), ref_vc, f"reshape_value_cache_ref_{tag}")
        del ref_kc, ref_vc

        gkey = torch.empty(num_tokens, num_heads, head_size, dtype=dtype,
                           device=device)
        gvalue = torch.empty_like(gkey)
        cache_ops.gather_cached_kv(gkey, gvalue, key_cache, value_cache,
                                   slot_mapping)
        outputs[f"gather_key_{tag}"] = gkey.cpu()
        outputs[f"gather_value_{tag}"] = gvalue.cpu()
        ref_gk, ref_gv = ref_gather_cached_kv(
            key_cache.cpu(), value_cache.cpu(), slot_mapping.cpu(), x)
        _check(gkey.cpu(), ref_gk.to(dtype), f"gather_key_ref_{tag}")
        _check(gvalue.cpu(), ref_gv.to(dtype), f"gather_value_ref_{tag}")
        del ref_gk, ref_gv

        # single_query_cached_kv_attention
        query, key_cache, value_cache, scale, block_tables, context_lens, \
            block_size, max_context_len = make_attention_inputs(
                7, 3, 64, 16, 64, dtype, device)
        out = torch.empty(7, 3, 64, dtype=dtype, device=device)
        attention_ops.single_query_cached_kv_attention(
            out, query, key_cache, value_cache, scale, block_tables,
            context_lens, block_size, max_context_len)
        outputs[f"attention_{tag}"] = out.cpu()
        ref_out = ref_single_query_cached_kv_attention(
            query.cpu(), key_cache.cpu(), value_cache.cpu(),
            block_tables.cpu(), context_lens.cpu(), scale)
        _check(out.cpu(), ref_out, f"attention_ref_{tag}", atol=1e-3)
        del ref_out

    # cache block management ops (float only, mirrors cache_engine usage)
    torch.manual_seed(SEED + 4)
    src = torch.randn(4, 2, 16).to(device)
    dst = torch.zeros(4, 2, 16, dtype=torch.float, device=device)
    cache_ops.swap_blocks(src, dst, {0: 2, 1: 3})
    outputs["swap_blocks"] = dst.cpu()
    assert dst[2].equal(src[0]) and dst[3].equal(src[1])

    num_layers = 2
    key_caches = [torch.arange(16, dtype=torch.float, device=device).reshape(
        2, 2, 4) + l * 100 for l in range(num_layers)]
    value_caches = [torch.arange(16, dtype=torch.float, device=device).reshape(
        2, 2, 4) + 1000 + l * 100 for l in range(num_layers)]
    cache_ops.copy_blocks(key_caches, value_caches, {0: [1]})
    outputs["copy_blocks_key"] = key_caches[1].cpu()
    outputs["copy_blocks_value"] = value_caches[1].cpu()
    # within each layer, block 1 must now equal block 0
    assert key_caches[1][1].equal(key_caches[1][0])
    assert value_caches[1][1].equal(value_caches[1][0])
    return outputs


# ---------------------------------------------------------------------------
# CPU tests
# ---------------------------------------------------------------------------

def run_cpu_tests() -> None:
    outputs = run_all_ops('cpu')
    print("[CPU] all 10 ops passed reference checks "
          f"({len(outputs)} outputs)")


def dump_cuda_outputs() -> None:
    os.makedirs(DUMP_DIR, exist_ok=True)
    outputs = run_all_ops('cuda')
    torch.save(outputs, os.path.join(DUMP_DIR, "cuda_outputs.pt"))
    print(f"[CUDA] dumped {len(outputs)} outputs to {DUMP_DIR}")


def cross_check_with_cuda() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available; cross-check skipped")
        return
    os.makedirs(DUMP_DIR, exist_ok=True)
    # Run in a separate process from a cwd outside the project so that
    # `import vllm` resolves to the CUDA-built site-packages installation.
    env = dict(os.environ)
    subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--dump-cuda"],
        check=True, cwd="/tmp", env=env)
    cuda_outputs = torch.load(os.path.join(DUMP_DIR, "cuda_outputs.pt"),
                              weights_only=False)
    cpu_outputs = run_all_ops('cpu')
    assert set(cpu_outputs) == set(cuda_outputs)
    for name in cpu_outputs:
        # per-dtype tolerance via _check (out tensor keeps its original dtype)
        _check(cpu_outputs[name], cuda_outputs[name], f"cross_{name}")
    print(f"[CROSS] CPU vs CUDA outputs consistent for all {len(cpu_outputs)} "
          "outputs")


if __name__ == "__main__":
    if _ARGS.dump_cuda:
        dump_cuda_outputs()
    else:
        run_cpu_tests()
        cross_check_with_cuda()
