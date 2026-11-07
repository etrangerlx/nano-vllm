import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoProcessor, AutoTokenizer
import torch
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.models.qwen3_vl import get_rope_index


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        self.model_runner = ModelRunner(config, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.is_multimodal = config.hf_config.model_type == "qwen3_vl"
        self.processor = AutoProcessor.from_pretrained(config.model) if self.is_multimodal else None
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams, mm_inputs: dict | None = None):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        if self.is_multimodal:
            hf_config = self.config.hf_config
            if mm_inputs is None:
                seq.position_ids = torch.arange(seq.num_prompt_tokens).view(1, -1).expand(3, -1)
                seq.visual_pos_mask = torch.zeros(seq.num_prompt_tokens, dtype=torch.bool)
            else:
                seq.mm_inputs = mm_inputs
                token_types = mm_inputs["mm_token_type_ids"]
                if isinstance(token_types, torch.Tensor):
                    token_types = token_types[0] if token_types.ndim == 2 else token_types
                seq.position_ids, seq.rope_delta = get_rope_index(
                    prompt,
                    token_types,
                    mm_inputs["image_grid_thw"],
                    hf_config.vision_config.spatial_merge_size,
                )
                seq.visual_pos_mask = torch.tensor(
                    [token_id == hf_config.image_token_id for token_id in prompt], dtype=torch.bool
                )
        self.scheduler.add(seq)
        return seq

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        return seqs, token_ids, is_prefill

    def is_finished(self):
        return self.scheduler.is_finished()

    def _generate_loop(self, seqs: list[Sequence]) -> list[list[int]]:
        order = [seq.seq_id for seq in seqs]
        outputs = {seq_id: [] for seq_id in order}
        while not self.is_finished():
            step_seqs, token_ids, is_prefill = self.step()
            for seq, token_id in zip(step_seqs, token_ids):
                outputs[seq.seq_id].append(token_id)
                if seq.seq_id == order[0]:
                    print(self.tokenizer.decode(token_id), end="", flush=True)
        return [outputs[seq_id] for seq_id in order]

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        seqs = [self.add_request(prompt, sp) for prompt, sp in zip(prompts, sampling_params)]
        outputs = self._generate_loop(seqs)
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs

    def _prepare_vl_inputs(self, messages: list[dict]) -> tuple[list[int], dict | None]:
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt = inputs["input_ids"][0].tolist()
        mm_inputs = None
        if "pixel_values" in inputs:
            mm_inputs = {
                "pixel_values": inputs["pixel_values"],
                "image_grid_thw": inputs["image_grid_thw"],
                "mm_token_type_ids": inputs["mm_token_type_ids"][0].tolist(),
            }
        return prompt, mm_inputs

    def generate_vl(
        self,
        conversations: list[dict] | list[list[dict]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        """多模态生成。conversations 可以是单条（list[dict]），也可以是一批。"""
        if isinstance(conversations[0], dict):
            conversations = [conversations]
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(conversations)
        seqs = []
        for conversation, sp in zip(conversations, sampling_params):
            prompt, mm_inputs = self._prepare_vl_inputs(conversation)
            seqs.append(self.add_request(prompt, sp, mm_inputs=mm_inputs))
        outputs = self._generate_loop(seqs)
        return [
            {"text": self.tokenizer.decode(token_ids, skip_special_tokens=True), "token_ids": token_ids}
            for token_ids in outputs
        ]
