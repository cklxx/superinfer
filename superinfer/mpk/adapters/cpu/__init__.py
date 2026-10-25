"""The plan on the CPU with real torch maths: `runtime.CPURuntime`, bound when no CUDA device is present.

`BINDER` has the `port.RuntimeBinder` shape (name, accelerators, priority, runtime_class, unavailable, bind,
family_backend). Importing this package imports no torch; `runtime_class` and `bind` import it.
"""

from __future__ import annotations

from typing import Any


class CPUBinder:
    """The CPU adapter: no accelerator, chosen after every device adapter."""

    name = "cpu"
    accelerators: tuple[str, ...] = ()
    priority = 100

    @property
    def runtime_class(self) -> type:
        from superinfer.mpk.adapters.cpu.runtime import CPURuntime

        return CPURuntime

    def unavailable(self, **_: Any) -> str | None:
        try:
            import torch  # noqa: F401
        except ImportError:
            return "torch is not installed"
        return None

    def bind(self, plan: Any, *, index: int = 0, max_batch_size: int, max_model_len: int, weights: Any = None,
             config: Any = None, rank: int = 0, world_size: int = 1, **_: Any) -> Any:
        return self.runtime_class(plan, config=config, max_batch_size=max_batch_size, max_model_len=max_model_len,
                                  weights=weights, rank=rank, world_size=world_size)

    def family_backend(self, model_family: str) -> type | None:
        return None


BINDER = CPUBinder()
