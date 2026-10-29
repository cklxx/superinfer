# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regenerate config.json: reduced DSv4.1 topology from the pinned config."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
config = json.loads(args.source.read_text())
text = config["text_config"]
text.update(
    num_hidden_layers=6,
    compress_ratios=[0, 2, 2, 1, 1, 0, 0, 0, 0],
    kv_source_layer_ids=[1, 3],
    index_source_layer_ids=[1, 3],
    candidate_source_layer_id=3,
    dspark_target_layer_ids=[3, 4, 5],
    engram_layer_ids=[],
    engram_num_embeddings=[],
    num_nextn_predict_layers=3,
)
assert text["hidden_size"] == 5120
assert text["vocab_size"] == 129280
assert text["head_dim"] == 512
assert text["hc_mult"] == 4
assert text["dspark_block_size"] == 5
assert config["quantization_config"]["expert_dtype"] == "fp4"
assert config["quantization_config"]["weight_block_size"] == [32, 32]
assert len(text["compress_ratios"]) == 9
for layer, ratio in enumerate(text["compress_ratios"]):
    if ratio:
        assert max(s for s in text["kv_source_layer_ids"] if s <= layer) < 6
        assert max(s for s in text["index_source_layer_ids"] if s <= layer) < 6
assert all(layer < 6 for layer in text["dspark_target_layer_ids"])
assert text["candidate_source_layer_id"] in text["kv_source_layer_ids"]
assert text["candidate_source_layer_id"] in text["index_source_layer_ids"]
assert text["compress_ratios"][6:] == [0, 0, 0]
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
print(
    "SOURCE-CONFIG PASS: 6 target + 3 draft layers, coherent sparse sources, Engram off"
)
print("NOT VERIFIED: model construction, dummy weight initialization, GPU execution")
