"""SM89 local shared-chain shortlist under the v2 oracle gate. Not H200 admission."""
import hashlib, json, os, sys
from pathlib import Path
sys.path[:0] = ['/data/tmp/img/rootfs/usr/local/lib/python3.12/dist-packages',
                '/data/tmp/wt-si-moe/superinfer/kernels/moe_gemm',
                '/data/tmp/wt-si-moe/superinfer/bench',
                '/data/tmp/si-moe-n2-adapter-dev']
os.environ['HUMMING_CACHE_DIR'] = '/data/tmp/si-moe-n2-local-cache'
os.environ['MAX_JOBS'] = '1'
import torch
from dense_gemm_bench import make_weight, build_humming
from shared_w13 import build_shared_w13, tuning_configs
from n2_probe import error_metrics
from n2_oracle import shared_chain
from humming.forward import humming_forward
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
out = Path(sys.argv[1]); out.mkdir(exist_ok=False)
configs = tuning_configs()
rows, frozen, summary = [], {}, {}
for layer in range(3):
    x = torch.randn(6, 5120, generator=torch.Generator().manual_seed(3100 + layer)).bfloat16().cuda()
    w, s = make_weight(1152, 5120, 310 + layer, 'cuda')
    w2, s2 = make_weight(5120, 576, 610 + layer, 'cuda')
    down = build_humming(w2, s2)
    base, _, kernel, hl = build_shared_w13(w, s, config_name='n64k32s2')
    oracle = shared_chain(x, w, s, w2, s2)
    act = torch.empty(6, 576, device='cuda', dtype=torch.bfloat16)
    def chain(up):
        torch.ops._C.silu_and_mul_with_clamp(act, up, 10., 1., 0.)
        return down(act).clone()
    for name in ['baseline', *configs]:
        def fn(x):
            if name == 'baseline':
                return base(x)
            return humming_forward(kernel.layer_config, inputs=x, weight=hl.weight,
                                   weight_scale=hl.weight_scale, compute_config=kernel.compute_config,
                                   tuning_config=configs[name], locks=kernel.locks)
        fn(x); torch.cuda.synchronize()
        for repeat in range(5):
            result = chain(fn(x).clone()); torch.cuda.synchronize()
            m = error_metrics(result, oracle)
            if name == 'baseline' and repeat == 0:
                frozen[layer] = m
            rows.append(dict(layer=layer, config=name, repeat=repeat, chain_oracle=m))
            print(json.dumps(rows[-1]), flush=True)
keys = ('rel_l2', 'max_error_over_max_reference')
for name in configs:
    ok, worst = True, {}
    for r in rows:
        if r['config'] != name: continue
        ref, m = frozen[r['layer']], r['chain_oracle']
        for k in keys:
            limit = min(.01, 1.10 * ref[k])
            ratio = m[k] / ref[k]
            worst[k] = max(worst.get(k, 0), ratio)
            ok &= m['finite'] and m[k] <= limit
    summary[name] = dict(pass_=ok, worst_ratio_vs_frozen_baseline=worst)
eligible = [n for n in configs if summary[n]['pass_']]
src = Path(__file__).read_bytes()
(out/'result.json').write_text(json.dumps(dict(
    gpu=torch.cuda.get_device_name(), scope='SM89 local shared chain (W13->clamp SwiGLU->W2) vs full FP32 oracle; '
    'fixture seeds of H200 probe layers 0-2; no routed/full-layer/H200/timing claim',
    gate='each repeat, each layer: metric <= min(.01, 1.10*frozen first baseline repeat)',
    script_sha256=hashlib.sha256(src).hexdigest(),
    frozen_baseline=frozen, summary=summary, eligible=eligible, rows=rows), indent=2))
print('ELIGIBLE', eligible)
