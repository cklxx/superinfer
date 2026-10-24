"""Benchmark harnesses: `python -m superinfer.bench serve` (O7 fixed load) and `... kernels` (M1/M2/M3/M7).

Torch-free at import time; the kernel steps import torch and native packages lazily.
"""
