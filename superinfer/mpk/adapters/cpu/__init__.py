"""The plan on the CPU with real torch maths: `CPURuntime`, the runtime bound when no CUDA device is present."""

from superinfer.mpk.adapters.cpu.runtime import CPURuntime, UnsupportedOpError, unsupported_ops

__all__ = ["CPURuntime", "UnsupportedOpError", "unsupported_ops"]
