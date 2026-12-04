import argparse
import json
import sys
import time
from typing import AsyncGenerator, Optional

if __name__ == "__main__" and any(
    arg in ("-h", "--help") for arg in sys.argv[1:]
):
    from vllm.engine.arg_utils import AsyncEngineArgs

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    AsyncEngineArgs.add_cli_args(parser)
    parser.parse_args()

import psutil
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import Response, StreamingResponse
import uvicorn

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.sampling_params import SamplingParams
from vllm.utils import random_uuid

TIMEOUT_KEEP_ALIVE = 5 # seconds.
TIMEOUT_TO_PREVENT_DEADLOCK = 1 # seconds
app = FastAPI()


class Metrics:
    """Collects per-process CPU/memory stats and request-level
    latency/throughput stats (TTFT and decode tokens/s)."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        # Prime the counters so that later interval=None calls report
        # utilization since the previous call instead of 0.0.
        self.process.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        self.num_finished_requests = 0
        self.total_ttft = 0.0
        self.total_gen_tokens = 0
        self.total_decode_time = 0.0

    def record_request(
        self, ttft: float, gen_tokens: int, decode_time: float
    ) -> None:
        self.num_finished_requests += 1
        self.total_ttft += ttft
        self.total_gen_tokens += gen_tokens
        self.total_decode_time += decode_time

    def snapshot(self) -> dict:
        process_cpu = self.process.cpu_percent(interval=None)
        system_cpu = psutil.cpu_percent(interval=None)
        rss = self.process.memory_info().rss
        vm = psutil.virtual_memory()
        avg_ttft = (
            self.total_ttft / self.num_finished_requests
            if self.num_finished_requests else 0.0)
        avg_decode_throughput = (
            self.total_gen_tokens / self.total_decode_time
            if self.total_decode_time else 0.0)
        return {
            "cpu_utilization_percent": {
                "system": round(system_cpu, 1),
                "process": round(process_cpu, 1),
            },
            "cpu_memory": {
                "system_total_gb": round(vm.total / 2**30, 2),
                "system_used_percent": vm.percent,
                "process_rss_gb": round(rss / 2**30, 3),
            },
            "requests": {
                "num_finished": self.num_finished_requests,
                "avg_ttft_ms": round(avg_ttft * 1000, 2),
                "avg_decode_tokens_per_s": round(avg_decode_throughput, 2),
            },
        }


metrics = Metrics()


@app.get("/metrics")
async def get_metrics() -> Response:
    """Return CPU/memory utilization and aggregate request statistics."""
    return Response(content=json.dumps(metrics.snapshot()))


@app.post("/generate")
async def generate(request: Request) -> Response:
    """Generate completion for the request.

    The request should be a JSON object with the following fields:
    - prompt: the prompt to use for the generation.
    - stream: whether to stream the results or not.
    - other fields: the sampling parameters (See `SamplingParams` for details).
    """
    request_dict = await request.json()
    prompt = request_dict.pop("prompt")
    stream = request_dict.pop("stream", False)
    request_dict.pop("model", None)
    sampling_params = SamplingParams(**request_dict)
    request_id = random_uuid()
    results_generator = engine.generate(prompt, sampling_params, request_id)
    start_time = time.perf_counter()
    first_token_time: Optional[float] = None

    # Streaming case
    async def stream_results() -> AsyncGenerator[bytes, None]:
        nonlocal first_token_time
        async for request_output in results_generator:
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            num_tokens = sum(
                len(output.token_ids)
                for output in request_output.outputs)
            decode_time = now - first_token_time
            prompt = request_output.prompt
            text_outputs = [
                prompt + output.text
                for output in request_output.outputs
            ]
            ret = {
                "text": text_outputs,
                "metrics": {
                    "ttft_ms": round((first_token_time - start_time) * 1000, 2),
                    "decode_tokens": num_tokens,
                    "decode_tokens_per_s": round(
                        num_tokens / decode_time, 2) if decode_time else 0.0,
                },
            }
            yield (json.dumps(ret) + "\0").encode("utf-8")

    async def abort_request() -> None:
        await engine.abort(request_id)

    if stream:
        background_tasks = BackgroundTasks()
        # Abort the request if the client disconnects.
        background_tasks.add_task(abort_request)
        return StreamingResponse(stream_results(), background=background_tasks)

    # Non-streaming case
    final_output = None
    async for request_output in results_generator:
        if await request.is_disconnected():
            # Abort the request if the client disconnects.
            await engine.abort(request_id)
            return Response(status_code=499)
        now = time.perf_counter()
        if first_token_time is None:
            first_token_time = now
        final_output = request_output
        final_num_tokens = sum(
            len(output.token_ids)
            for output in request_output.outputs)

    assert final_output is not None
    ttft = first_token_time - start_time
    decode_time = time.perf_counter() - first_token_time
    metrics.record_request(ttft, final_num_tokens, decode_time)
    prompt = final_output.prompt
    text_outputs = [
        prompt + output.text
        for output in final_output.outputs
    ]
    ret = {
        "text": text_outputs,
        "metrics": {
            "ttft_ms": round(ttft * 1000, 2),
            "decode_tokens": final_num_tokens,
            "decode_tokens_per_s": round(
                final_num_tokens / decode_time, 2) if decode_time else 0.0,
        },
    }
    return Response(content=json.dumps(ret))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser = AsyncEngineArgs.add_cli_args(parser)
    args = parser.parse_args()

    engine_args = AsyncEngineArgs.from_cli_args(args)
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    uvicorn.run(app, host=args.host, port=args.port, log_level="debug",
                timeout_keep_alive=TIMEOUT_KEEP_ALIVE)
