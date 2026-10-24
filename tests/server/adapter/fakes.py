"""Spawn-safe native API doubles. No torch, DeepInfer, or group D policies."""

import os
import time
from types import SimpleNamespace

from superinfer.engine import deepinfer_adapter as adapter
from superinfer.engine.ipc import WorkerFailed


class SamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Policy:
    def __init__(self, **kwargs):
        self.calls = []

    def choose(self, request, ranks):
        self.calls.append((request, ranks))
        return ranks[(len(self.calls) - 1) % len(ranks)].dp_rank


def prompt_array(ids):
    return ids


class FakeNativeEngine:
    def __init__(self, config, rank):
        self.parallel_config = SimpleNamespace(data_parallel_size=1)
        self.cache_config = SimpleNamespace(num_gpu_blocks=32, block_size=8)
        self.model_config = SimpleNamespace(max_model_len=config.max_model_len or 64)
        self.scheduler = self
        self.requests = {}
        self.rank = rank
        self.role = config.role
        self.env = config.env
        self.closed = False

    def add_request(self, **kwargs):
        request_id = kwargs["request_id"]
        if request_id == "crash":
            os._exit(7)
        if request_id == "failure":
            raise RuntimeError("fake native failure")
        self.requests[request_id] = (kwargs, 0)
        return SimpleNamespace(request_id=request_id)

    def abort_request(self, request_ids):
        for request_id in request_ids:
            self.requests.pop(request_id, None)

    def has_unfinished_requests(self):
        return bool(self.requests)

    def step(self):
        time.sleep(0.025)
        outputs = []
        for request_id, (request, offset) in list(self.requests.items()):
            sampling = request["sampling_params"]
            prompt = request["prompt_token_ids"]
            budget = min(sampling.max_tokens, self.model_config.max_model_len - len(prompt))
            finished = offset + 1 >= budget
            output = SimpleNamespace(
                request_id=request_id,
                token_id=prompt[offset % len(prompt)],
                token_logprobs=-0.25,
                top_token_ids=[3, 4][: sampling.top_logprobs],
                top_logprobs=[-0.25, -0.75][: sampling.top_logprobs],
                finished=finished,
                finish_reason="length" if finished else "",
                prompt_len=len(prompt),
            )
            outputs.append(output)
            if finished:
                self.requests.pop(request_id)
            else:
                self.requests[request_id] = (request, offset + 1)
        return outputs

    def flush_inflight_reqs(self):
        return []

    def get_sum_prompt_len_running(self):
        return len(self.requests), sum(len(r["prompt_token_ids"]) for r, _ in self.requests.values())

    def get_sum_prompt_len_waiting(self):
        return 0, 0

    def get_num_free_gpu_blocks(self):
        return 32 - len(self.requests)

    def close(self):
        self.closed = True


def fake_worker(config, rank, addresses):
    """Use the real worker lifecycle, command loop, and output conversions."""
    adapter._make_native_engine = FakeNativeEngine
    adapter._sampling_params_class = lambda: SamplingParams
    adapter._prompt_array = prompt_array
    adapter.run_engine_worker(config, rank, addresses)


def failing_worker(config, rank, addresses):
    transport = adapter.open_worker(addresses, rank)
    transport.events.send_pyobj(WorkerFailed(rank, "deliberate startup failure"))
    time.sleep(0.1)
    transport.close()


def silent_worker(config, rank, addresses):
    time.sleep(30)
