# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise check of a DSpark post-forward graph replay against its eager region.

On the first ``SUPERINFER_DSPARK_AB_STEPS`` replays of each kind (temperature
variant ``T``, neutral ``N``), the region runs eagerly twice from one snapshot of
every CUDA storage it can write, then the graph replays from the same snapshot.
Storages that differ between the two eager runs are nondeterministic and only
reported; any other difference between eager and replay, or any difference in
the sampled tokens, counts, fails the step.
"""

import os
from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Larger tensors (KV caches, weights) are taken as not written by the region.
MAX_STORAGE_BYTES = 256 << 20


class PostForwardAB:
    @classmethod
    def create(cls, runner: Any) -> "PostForwardAB | None":
        steps = int(os.environ.get("SUPERINFER_DSPARK_AB_STEPS", "0"))
        return cls(runner, steps) if steps > 0 else None

    def __init__(self, runner: Any, steps: int):
        self.runner = runner
        self.left = {True: steps, False: steps}
        self.results: list[bool] = []

    def wants(self, variant: bool) -> bool:
        return self.left[variant] > 0

    def _storages(self) -> dict[str, torch.Tensor]:
        """Byte views of the request, sampler and speculator CUDA storages."""
        runner = self.runner
        spec = runner.speculator
        params = {
            p.untyped_storage().data_ptr()
            for model in (runner.model, spec.model)
            for p in model.parameters()
            if p.is_cuda
        }
        roots = {
            "req_states": runner.req_states,
            "sampler": runner.sampler,
            "sampling_states": runner.sampler.sampling_states,
            "rejection_sampler": runner.rejection_sampler,
            "speculator": spec,
        }
        found: dict[int, tuple[str, torch.Tensor]] = {}

        def add(name: str, value: object, depth: int) -> None:
            if isinstance(value, torch.Tensor):
                if not value.is_cuda:
                    return
                storage = value.untyped_storage()
                ptr = storage.data_ptr()
                if (
                    ptr in params
                    or ptr in found
                    or storage.nbytes() > MAX_STORAGE_BYTES
                ):
                    return
                view = torch.empty(0, dtype=torch.uint8, device=value.device)
                found[ptr] = (name, view.set_(storage))
            elif depth > 0 and isinstance(value, (list, tuple)):
                for i, v in enumerate(value):
                    add(f"{name}[{i}]", v, depth - 1)
            elif depth > 0 and isinstance(value, dict):
                for k, v in value.items():
                    add(f"{name}[{k}]", v, depth - 1)
            elif (
                depth > 0
                and hasattr(value, "__dict__")
                and not isinstance(value, (torch.nn.Module, type))
            ):
                for k, v in vars(value).items():
                    add(f"{name}.{k}", v, depth - 1)

        for name, root in roots.items():
            add(name, root, 3)
        return {name: view for name, view in found.values()}

    def check(
        self,
        fn: Callable[[], Any],
        graph: torch.cuda.CUDAGraph,
        outputs: Any,
        variant: bool,
    ) -> None:
        self.left[variant] -= 1
        state = self._storages()
        before = {n: t.clone() for n, t in state.items()}

        def flat(out: Any) -> list[torch.Tensor]:
            sampler_output, num_sampled, num_rejected = out
            return [sampler_output.sampled_token_ids, num_sampled, num_rejected]

        def restore() -> None:
            for n, t in state.items():
                t.copy_(before[n])

        runs = []
        for _ in range(2):
            out = [t.clone() for t in flat(fn())]
            runs.append((out, {n: t.clone() for n, t in state.items()}))
            restore()
        graph.replay()
        replay = (flat(outputs), state)

        def differ(a, b) -> tuple[bool, list[str]]:
            (ids, num, *rest), sa = a
            (ids2, num2, *rest2), sb = b
            cols = torch.arange(ids.shape[-1], device=ids.device)
            valid = cols < torch.minimum(num, num2).unsqueeze(-1)
            outs = bool(((ids != ids2) & valid).any()) or bool((num != num2).any())
            outs |= any(bool((x != y).any()) for x, y in zip(rest, rest2))
            return outs, sorted(n for n in sa if not torch.equal(sa[n], sb[n]))

        noise_out, noisy = differ(runs[0], runs[1])
        graph_out, graph_diff = differ(runs[0], replay)
        replay_only = [n for n in graph_diff if n not in noisy]
        ok = not graph_out and not noise_out and not replay_only
        self.results.append(ok)
        logger.info(
            "DSpark post-forward A/B %s: variant %s, outputs %s, replay-only "
            "differences %s, eager-vs-eager noisy %s (%d storages)",
            "PASS" if ok else "FAIL",
            "T" if variant else "N",
            "differ" if graph_out or noise_out else "equal",
            replay_only,
            noisy,
            len(state),
        )
        if not any(self.left.values()):
            logger.info(
                "DSpark post-forward A/B done: %d PASS of %d",
                sum(self.results),
                len(self.results),
            )
