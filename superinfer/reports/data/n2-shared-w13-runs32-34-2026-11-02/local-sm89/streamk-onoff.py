"""Numerical ablation only: same N2 tiles, Stream-K on/off, unchanged baseline."""
import json
import os
from pathlib import Path
import sys
sys.path[:0] = ['/data/tmp/img/rootfs/usr/local/lib/python3.12/dist-packages',
                '/data/tmp/wt-si-moe/superinfer/kernels/moe_gemm',
                '/data/tmp/wt-si-moe/superinfer/bench',
                '/data/tmp/si-moe-n2-adapter-dev']
os.environ['HUMMING_CACHE_DIR'] = '/data/tmp/si-moe-n2-local-cache'
os.environ['MAX_JOBS'] = '1'
import torch
from dense_gemm_bench import make_weight, build_humming, dequant_mxfp8
from shared_w13 import build_shared_w13, tuning_configs
from n2_probe import error_metrics
from humming.forward import humming_forward
out = Path('/data/tmp/si-moe-n2-local-dp-v2')
out.mkdir(exist_ok=False)
x = torch.randn(6, 5120, generator=torch.Generator(device='cpu').manual_seed(3101)).bfloat16().cuda()
w, s = make_weight(1152, 5120, 311, 'cuda')
w2, s2 = make_weight(5120, 576, 611, 'cuda')
down = build_humming(w2, s2)
base, _, kernel, layer = build_shared_w13(w, s, config_name='n64k32s2')
act = torch.empty(6, 576, device='cuda', dtype=torch.bfloat16)
def chain(up):
    torch.ops._C.silu_and_mul_with_clamp(act, up, 10., 1., 0.)
    return down(act).clone()
ref_up = base(x).clone()
ref_chain = chain(ref_up)
oracle_up = (x.float() @ dequant_mxfp8(w, s).T).bfloat16()
torch.ops._C.silu_and_mul_with_clamp(act, oracle_up, 10., 1., 0.)
oracle_chain = (act.float() @ dequant_mxfp8(w2, s2).T).bfloat16()
configs = {'baseline': None}
for name, config in tuning_configs().items():
    for stream in (True, False):
        configs[name + ('-streamk' if stream else '-dp')] = dict(config, use_stream_k=stream)
rows = []
for name, config in configs.items():
    def fn(x):
        if config is None:
            return base(x)
        return humming_forward(kernel.layer_config, inputs=x, weight=layer.weight,
                               weight_scale=layer.weight_scale,
                               compute_config=kernel.compute_config,
                               tuning_config=config, locks=kernel.locks)
    fn(x); torch.cuda.synchronize()
    for repeat in range(5):
        up = fn(x).clone()
        result = chain(up)
        torch.cuda.synchronize()
        row = dict(config=name, tuning=config, repeat=repeat,
                   shared_w13=error_metrics(up, ref_up),
                   shared_w13_oracle=error_metrics(up, oracle_up),
                   shared_chain=error_metrics(result, ref_chain),
                   shared_chain_oracle=error_metrics(result, oracle_chain))
        rows.append(row)
        print(json.dumps(row), flush=True)
        (out/'result.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(),
            'scope': 'SM89 shared W13/act/W2 only; no routed/full-layer/H200 admission or timing',
            'input_seed_cpu':3101,'w13_seed_cuda':311,'w2_seed_cuda':611,
            'rows':rows},indent=2))
print('COMPLETE Stream-K on/off numerical diagnosis; no performance claim')
