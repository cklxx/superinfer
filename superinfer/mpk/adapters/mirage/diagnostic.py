"""Diagnostic device configurations, to isolate the 4xH200 hang of 2026-10-27 (docs/reports/h200x4-run-2026-10-27.md:
every rank printed [MPK INIT], then request 1 never completed). Each switch makes a run NON-FAITHFUL: its numbers are
not the release's. The bench prints them on a `DIAG` line and in its verdict, and `launch_guard evidence` refuses a
run that has one. They are read from the environment at each call, so the MPI rank processes see what the launcher set.

  W4A8_DIAG_LAYERS=N           plan the first N decoder layers only: the rank loads N/40 of its weights and compiles
                               a shorter kernel (2N + 1 allreduces per token)
  W4A8_DIAG_HC=0               leave the hyper-connection trunk out (build_v41_graph hc=False): one residual stream,
                               no hc task; the hc weights are not loaded
  W4A8_DIAG_LOCAL_ALLREDUCE=1  every allreduce a local copy (TASK_COPY) and each rank's kernel built with world_size 1:
                               NVSHMEM is neither compiled in nor initialised, and no rank waits on another
"""

from __future__ import annotations

import copy
import os
from typing import Any


def layers() -> int | None:
    value = os.environ.get("W4A8_DIAG_LAYERS", "")
    if not value:
        return None
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"W4A8_DIAG_LAYERS={value!r}: a layer count >= 1")
    return int(value)


def hc() -> bool:
    """False when W4A8_DIAG_HC=0 takes the hyper-connection trunk out of the plan."""
    value = os.environ.get("W4A8_DIAG_HC", "")
    if value not in ("", "0", "1"):
        raise ValueError(f"W4A8_DIAG_HC={value!r}: 0 (trunk out) or 1")
    return value != "0"


def local_allreduce() -> bool:
    value = os.environ.get("W4A8_DIAG_LOCAL_ALLREDUCE", "")
    if value not in ("", "0", "1"):
        raise ValueError(f"W4A8_DIAG_LOCAL_ALLREDUCE={value!r}: 1 (local copies, no NVSHMEM) or 0")
    return value == "1"


def describe(cfg: dict[str, Any] | None = None) -> str | None:
    """The switches in force, as one phrase, or None for the faithful configuration."""
    parts = []
    if (n := layers()) is not None:
        total = cfg.get("text_config", cfg)["num_hidden_layers"] if cfg else None
        parts.append(f"layers {n}" + (f" of {total}" if total else ""))
    if not hc():
        parts.append("hc off")
    if local_allreduce():
        parts.append("allreduce local copy (no NVSHMEM)")
    return "non-faithful diagnostic: " + ", ".join(parts) if parts else None


def config(cfg: dict[str, Any]) -> dict[str, Any]:
    """`cfg`, or a copy with num_hidden_layers cut to W4A8_DIAG_LAYERS."""
    n = layers()
    if n is None:
        return cfg
    cut = copy.deepcopy(cfg)
    text = cut.get("text_config", cut)
    if n > text["num_hidden_layers"]:
        raise ValueError(f"W4A8_DIAG_LAYERS={n}: the model has {text['num_hidden_layers']} layers")
    text["num_hidden_layers"] = n
    if "engram_layer_ids" in text:  # an Engram layer past the cut has no layer to run in; its table goes with it
        keep = [i for i, layer in enumerate(text["engram_layer_ids"]) if layer < n]
        text["engram_layer_ids"] = [text["engram_layer_ids"][i] for i in keep]
        if "engram_num_embeddings" in text:
            text["engram_num_embeddings"] = [text["engram_num_embeddings"][i] for i in keep]
    return cut


def plan_options() -> dict[str, Any]:
    """build_v41_graph keywords: hc=False when the trunk is out, else nothing (the default carries it)."""
    return {} if hc() else {"hc": False}
