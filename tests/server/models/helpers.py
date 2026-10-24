from __future__ import annotations

import json
from pathlib import Path


def config_for(family):
    return json.loads((Path(__file__).with_name("fixtures") / family / "config.json").read_text())


class RecordingRuntime:
    """Scalar call tracer, not a model/logits reference or simulated GPU implementation."""

    def __init__(self):
        self.events = []

    def embed(self, metadata):
        self.events.append(("embed", metadata))
        return 1

    def begin_residual(self, hidden, plan):
        self.events.append(("residual", plan.residual.kind))
        return 0

    def prepare(self, hidden, residual, layer, sublayer):
        self.events.append(("prepare", layer.index, sublayer, layer.residual_block))
        return hidden

    def kda(self, hidden, layer, caches, metadata):
        self.events.append(("kda", layer.index, caches, metadata))
        return hidden + 1

    def sparse_mla(self, hidden, layer, caches, metadata):
        self.events.append(("sparse_mla", layer.index, caches, metadata))
        return hidden + 1

    def gated_mla(self, hidden, layer, caches, metadata):
        self.events.append(("gated_mla", layer.index, caches, metadata))
        return hidden + 1

    def dense_mlp(self, hidden, layer, metadata):
        self.events.append(("dense", layer.index))
        return hidden + 1

    def moe(self, hidden, layer, metadata):
        self.events.append(("moe", layer.index))
        return hidden + 1

    def complete(self, output, residual, layer, sublayer):
        self.events.append(("complete", layer.index, sublayer))
        return output, residual + 1

    def head(self, hidden, residual, metadata):
        self.events.append(("head", residual, metadata))
        return hidden

    def allocate_output(self, count):
        return [None] * count

    def sample(self, *args, **kwargs):
        return args, kwargs
