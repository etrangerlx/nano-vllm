import itertools

import torch
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from nanovllm.layers.rotary_embedding import MRotaryEmbedding, apply_rotary_emb


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """视觉编码器的轴向 RoPE：cos/sin 覆盖整个 head_dim（不用旋转一半）。"""
    q_dtype, k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.float(), sin.float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(q_dtype), k_embed.to(k_dtype)


def vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """视觉编码器的 (h, w) 位置编号，按 spatial-merge 块顺序排列。"""
    position_ids = []
    for t, h, w in grid_thw.tolist():
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h), torch.arange(w), indexing="ij"
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def vision_cu_seqlens(grid_thw: torch.Tensor) -> torch.Tensor:
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0), value=0)


def get_rope_index(
    input_ids: list[int] | torch.Tensor,
    mm_token_type_ids: list[int] | torch.Tensor,
    image_grid_thw: torch.Tensor,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, int]:
    """单序列版本的 Qwen3-VL M-RoPE 位置编号。

    返回 position_ids [3, L] 和 rope_delta（用于生成阶段补位置）。
    """
    token_ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else list(input_ids)
    token_types = mm_token_type_ids.tolist() if isinstance(mm_token_type_ids, torch.Tensor) else list(mm_token_type_ids)
    grid_iter = iter(image_grid_thw.tolist())

    current_pos = 0
    pieces = []
    for modality, group in itertools.groupby(enumerate(token_types), lambda x: x[1]):
        group = list(group)
        start_idx = group[0][0]
        end_idx = group[-1][0] + 1
        length = end_idx - start_idx
        if modality == 0:    # text
            pieces.append(torch.arange(length).view(1, -1).expand(3, -1) + current_pos)
            current_pos += length
        else:    # image / video
            t, h, w = next(grid_iter)
            pos_t = torch.arange(t)
            pos_h = torch.arange(h // spatial_merge_size) + current_pos
            pos_w = torch.arange(w // spatial_merge_size) + current_pos
            grid_t, grid_h, grid_w = torch.meshgrid(pos_t, pos_h, pos_w, indexing="ij")
            vision_pos = torch.stack([grid_t, grid_h, grid_w], dim=0).reshape(3, -1)
            vision_pos[0] += current_pos
            pieces.append(vision_pos)
            current_pos += max(h, w) // spatial_merge_size

    position_ids = torch.cat(pieces, dim=1).reshape(3, -1)
    rope_delta = int(position_ids.max()) + 1 - len(token_ids)
    return position_ids, rope_delta


class Qwen3VLVisionPatchEmbed(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(self.proj.weight.dtype))
        return hidden_states.view(-1, self.embed_dim)


class Qwen3VLVisionRotaryEmbedding(nn.Module):

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (base**(torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [N, 2] -> (h, w)
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq  # [N, 2, head_dim // 4]
        freq_hw = torch.cat((freqs[:, 0], freqs[:, 1]), dim=-1)  # [N, head_dim // 2]
        freq = torch.cat((freq_hw, freq_hw), dim=-1)  # [N, head_dim]
        return freq.cos().unsqueeze(1), freq.sin().unsqueeze(1)


class Qwen3VLVisionMLP(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3VLVisionPatchMerger(nn.Module):

    def __init__(self, config, use_postshuffle_norm: bool = False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x)
        x = x.view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


class Qwen3VLVisionAttention(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        outputs = []
        for q_i, k_i, v_i in zip(
            torch.split(q, lengths), torch.split(k, lengths), torch.split(v, lengths)
        ):
            o_i = F.scaled_dot_product_attention(
                q_i.transpose(0, 1).unsqueeze(0),
                k_i.transpose(0, 1).unsqueeze(0),
                v_i.transpose(0, 1).unsqueeze(0),
                scale=self.scaling,
                is_causal=False,
            )
            outputs.append(o_i.squeeze(0).transpose(0, 1))
        output = torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
        return self.proj(output.flatten(1, -1))


class Qwen3VLVisionBlock(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config)
        self.mlp = Qwen3VLVisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, cos, sin)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3VLVisionModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Qwen3VLVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(
            config.hidden_size // config.num_heads,
            base=config.rope_parameters.get("rope_theta", 10000.0),
        )
        self.blocks = nn.ModuleList([Qwen3VLVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = list(config.deepstack_visual_indexes)
        self.deepstack_merger_list = nn.ModuleList([
            Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=True)
            for _ in range(len(self.deepstack_visual_indexes))
        ])

    def interpolate_pos_embed(self, grid_thw: torch.Tensor) -> torch.Tensor:
        weight = self.pos_embed.weight
        side = self.num_grid_per_side
        hidden = weight.shape[-1]
        merge = self.spatial_merge_size
        table = weight.float().reshape(side, side, hidden).permute(2, 0, 1).unsqueeze(0)
        embeds = []
        for t, h, w in grid_thw.tolist():
            up = F.interpolate(table, size=(h, w), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
            block = (h // merge, merge, w // merge, merge, hidden)
            up = up.reshape(block).permute(0, 2, 1, 3, 4).flatten(0, 3)
            embeds.append(up.repeat(t, 1))
        return torch.cat(embeds, dim=0)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.patch_embed(pixel_values)
        pos_embeds = self.interpolate_pos_embed(grid_thw).to(hidden_states.dtype)
        hidden_states = hidden_states + pos_embeds

        cos, sin = self.rotary_pos_emb(vision_position_ids(grid_thw, self.spatial_merge_size))
        cu_seqlens = vision_cu_seqlens(grid_thw)

        deepstack_features = []
        for layer_idx, block in enumerate(self.blocks):
            hidden_states = block(hidden_states, cu_seqlens, cos, sin)
            if layer_idx in self.deepstack_visual_indexes:
                merger = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_idx)]
                deepstack_features.append(merger(hidden_states))

        merged_hidden_states = self.merger(hidden_states)
        return merged_hidden_states, deepstack_features


class Qwen3VLAttention(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        tp_size = 1
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = getattr(config, "head_dim", config.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.qkv_bias = getattr(config, "attention_bias", False)

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=self.qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=self.qkv_bias,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

    def forward(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim))
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        o = self.attn(q, k, v)
        return self.o_proj(o.flatten(1, -1))


class Qwen3VLMLP(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(config.hidden_size, [config.intermediate_size] * 2, bias=False)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=False)
        assert config.hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen3VLDecoderLayer(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = Qwen3VLAttention(config)
        self.mlp = Qwen3VLMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(cos, sin, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3VLTextModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3VLDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rope_parameters = config.rope_parameters
        self.rotary_emb = MRotaryEmbedding(
            config.head_dim,
            rotary_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=rope_parameters.get("rope_theta", 1000000),
            mrope_section=rope_parameters.get("mrope_section", [24, 20, 20]),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        visual_pos_mask: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        deepstack_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        if image_embeds is not None:
            hidden_states = hidden_states.masked_scatter(visual_pos_mask.unsqueeze(-1), image_embeds.to(hidden_states.dtype))
        cos, sin = self.rotary_emb(positions)
        residual = None
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, residual = layer(cos, sin, hidden_states, residual)
            if deepstack_embeds is not None and layer_idx < len(deepstack_embeds):
                hidden_states = hidden_states.clone()
                hidden_states[visual_pos_mask] += deepstack_embeds[layer_idx].to(hidden_states.dtype)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3VLModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.visual = Qwen3VLVisionModel(config.vision_config)
        self.language_model = Qwen3VLTextModel(config.text_config)

    def encode_images(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        return self.visual(pixel_values, grid_thw)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        visual_pos_mask: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        deepstack_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.language_model(input_ids, positions, visual_pos_mask, image_embeds, deepstack_embeds)


class Qwen3VLForConditionalGeneration(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config) -> None:
        super().__init__()
        self.model = Qwen3VLModel(config)
        self.lm_head = ParallelLMHead(config.text_config.vocab_size, config.text_config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.language_model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        visual_pos_mask: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        deepstack_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, visual_pos_mask, image_embeds, deepstack_embeds)

    def encode_images(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        return self.model.encode_images(pixel_values, grid_thw)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
