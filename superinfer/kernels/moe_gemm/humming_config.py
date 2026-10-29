# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Print the Humming 0.1.17 tile config vLLM uses for the V4.1 experts.

Builds the W13/W2 LayerConfigs the way vLLM does (bf16 activations, MXFP4
weights, N padded to 256, K to 128, indexed gemm) and asks Humming's own
heuristics for the config at each shape_m. On an H200 it uses the real
device; elsewhere it substitutes an H200 device profile (--fake-h200).

    python humming_config.py --humming-root /path/to/humming-0.1.17/wheel
"""

import argparse
import json
import sys
import types

# H200 SXM as cuDeviceGetAttribute reports it. Only sm_count, sm_version,
# name, smem and registers drive the MoE A16 policy; bandwidth/TOPS only
# feed the compute-bound threshold.
H200 = dict(
    index=0,
    name="NVIDIA H200",
    is_ppu=False,
    sm_count=132,
    max_threads_per_block=1024,
    max_threads_per_sm=2048,
    max_registers_per_sm=65536,
    sm_major=9,
    sm_minor=0,
    sm_version=90,
    l2_cache_size=50 * 1024 * 1024,
    l1_cache_size=256 * 1024,
    default_smem_size=48 * 1024,
    max_smem_size=227 * 1024,
    memory_clock_khz=3_201_000,
    memory_bus_width=6144,
    sm_clock_khz=1_980_000,
)
H200["memory_bandwidth_gbps"] = (
    H200["memory_clock_khz"] * 2 * H200["memory_bus_width"] / 8.0 / 1e6
)
_tops = H200["sm_count"] * 4096 * H200["sm_clock_khz"] / 1e9
H200["tensorcore_tops"] = {
    "float16": _tops,
    "bfloat16": _tops,
    "float8e4m3": 2 * _tops,
    "float8e5m2": 2 * _tops,
    "int8": 2 * _tops,
    "int4": 4 * _tops,
}


def install_fake_h200():
    import humming.utils.device as device_utils

    class _DeviceInfo:
        def __init__(self, index):
            self.__dict__.update(H200)

    fake = types.SimpleNamespace(_DeviceInfo=_DeviceInfo)
    device_utils._get_device_info_extension = lambda: fake
    import humming.device as device

    # humming.device binds the extension getter by name at import.
    device._get_device_info_extension = lambda: fake
    device.get_device_index = lambda device=None: 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--humming-root", required=True)
    parser.add_argument("--fake-h200", action="store_true")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--rows", default="6,12,36,72,216,384")
    args = parser.parse_args()
    sys.path.insert(0, args.humming_root)

    import torch

    if args.fake_h200:
        install_fake_h200()
        torch.cuda.device = lambda index: _NullContext()

    import humming
    import humming.tune as tune
    from humming import dtypes
    from humming.config import GemmType
    from humming.schema import HummingInputSchema, HummingWeightSchema
    from humming.transform import prepare_layer_config

    if args.fake_h200:
        tune.get_device_index = lambda device=None: 0

    hidden, inter, num_experts = 5120, 2304 // args.tp, 384
    weight_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
    )
    layers = {
        "w13": dict(shape_n=2 * inter, shape_k=hidden),
        "w2": dict(shape_n=hidden, shape_k=inter),
    }
    from humming.device import DeviceInfo

    heuristics = tune.get_heuristics_class(0).__name__
    if args.fake_h200 and heuristics != "Sm90Heuristics":
        raise RuntimeError(f"fake H200 not in effect: {heuristics}")
    out = {
        "humming": humming.__version__,
        "device": DeviceInfo(0).name,
        "sm_count": DeviceInfo(0).sm_count,
        "heuristics": heuristics,
    }
    for name, shape in layers.items():
        config = prepare_layer_config(
            **shape,
            weight_schema=weight_schema,
            input_schema=HummingInputSchema(),
            num_experts=num_experts,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            torch_dtype=torch.bfloat16,
            device=0,
        )
        table = tune.get_heuristics_config(config, gemm_type=GemmType.INDEXED, device=0)
        picks = {}
        for rows in map(int, args.rows.split(",")):
            # estimate_local_valid_shape_m == rows when all experts are local.
            for lower, upper, entry in table:
                if lower < rows <= upper:
                    picks[rows] = {"range": [lower, upper], **entry}
                    break
        out[name] = {
            "a_dtype": str(config.a_dtype),
            "b_dtype": str(config.b_dtype),
            "bs_dtype": str(config.bs_dtype),
            "c_dtype": str(config.c_dtype),
            "shape_n": config.shape_n,
            "pad_shape_n": config.pad_shape_n,
            "shape_k": config.shape_k,
            "pad_shape_k": config.pad_shape_k,
            "use_fused_e8m0_scale": config.use_fused_e8m0_scale,
            "use_block_scaled_mma": config.use_block_scaled_mma,
            "use_raw_weight": config.use_raw_weight,
            "should_apply_bs_on_c": config.should_apply_bs_on_c,
            "picks": picks,
        }
    print(json.dumps(out, indent=1, default=str))


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
