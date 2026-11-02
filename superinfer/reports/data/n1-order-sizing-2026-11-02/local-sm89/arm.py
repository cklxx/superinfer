"""One arm of the N1-A local check (4070): real SharedExperts wrapper from the branch,
stand-in shared MLP / router / ring kernels, CUDA-graph capture + replay.
python arm.py OUTDIR  (flag via SUPERINFER_MOE_RING_AFTER_SHARED_W13 in env)"""
import importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
WT = Path('/data/tmp/wt-si-moe-n1')
def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, WT / rel)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod
load('vllm.superinfer_flags', 'vllm/superinfer_flags.py')
import vllm.model_executor.layers.fused_moe  # noqa: F401  (image package first)
se = load('n1_shared_experts',
          'vllm/model_executor/layers/fused_moe/runner/shared_experts.py')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
torch.manual_seed(0)
dev = 'cuda'
class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Linear(5120, 2 * 4608, bias=False, device=dev, dtype=torch.bfloat16)
        self.down_proj = torch.nn.Linear(4608, 5120, bias=False, device=dev, dtype=torch.bfloat16)
    def forward(self, x):
        g, u = self.gate_up_proj(x).chunk(2, -1)
        return self.down_proj(torch.nn.functional.silu(g) * u)
cfg = SimpleNamespace(moe_parallel_config=SimpleNamespace(enable_eplb=False, all2all_backend='none',
                                                          use_fi_nvl_two_sided_kernels=False))
shared = se.SharedExperts(MLP(), cfg, enable_dbo=False, mk_can_overlap_shared_experts=lambda: False)
import os
if os.environ.get('N1_MUTANT') == '1':
    shared.wait_w13 = lambda: None  # negative control: drop the wait
gate_w = torch.randn(5120, 384, device=dev, dtype=torch.bfloat16)
ring_w = torch.randn(5120, 5120, device=dev, dtype=torch.bfloat16)
x = torch.randn(6, 5120, device=dev, dtype=torch.bfloat16)
calls = {'n': 0}
def layer():
    overlapped = shared.maybe_forward_async(x)          # same order as MoERunner._forward_impl
    logits = x.float() @ gate_w.float()                 # router stand-in
    w, ids = torch.topk(logits, 6, dim=-1)
    if overlapped:                                      # same place as _apply_quant_method
        shared.wait_w13()
    routed = (x * w.sum(-1, keepdim=True).bfloat16()) @ ring_w   # ring stand-in (reads routes)
    if overlapped:
        shared.wait()
    calls['n'] += 1
    return routed + shared.output, overlapped
for _ in range(3):
    y, overlapped = layer()
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g):
    y, overlapped = layer()
import cuda.bindings.runtime as rt, cuda.bindings.driver as drv
graph = rt.cudaGraph_t(init_value=g.raw_cuda_graph())
err, nodes, n = rt.cudaGraphGetNodes(graph, 0); err, nodes, n = rt.cudaGraphGetNodes(graph, n)
desc = {}
for i, nd in enumerate(nodes):
    err, t = rt.cudaGraphNodeGetType(nd)
    name = str(t).split('.')[-1]
    if t == rt.cudaGraphNodeType.cudaGraphNodeTypeKernel:
        err, prm = drv.cuGraphKernelNodeGetParams(drv.CUgraphNode(int(nd)))
        err, fn = drv.cuFuncGetName(prm.func)
        name = fn.decode()[:90]
    desc[int(nd)] = (i, name)
ne = rt.cudaGraphGetEdges(graph, 0)[-1]; er = rt.cudaGraphGetEdges(graph, ne); frm, to = er[1], er[2]
edges = [(desc[int(a)][0], desc[int(b)][0]) for a, b in zip(frm, to)]
json.dump({'nodes': [desc[k] for k in desc], 'edges': edges}, open(out / 'graph.json', 'w'), indent=0)
g.instantiate() if hasattr(g, 'instantiate') else None
g.replay(); torch.cuda.synchronize()
torch.save(y.cpu(), out / 'y.pt')
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
prof.export_chrome_trace(str(out / 'trace.json'))
json.dump({'flag': se._RING_AFTER_SHARED_W13, 'overlapped': overlapped,
           'w13_event': shared._w13_done_event is not None, 'gpu': torch.cuda.get_device_name()},
          open(out / 'meta.json', 'w'))
print('ARM DONE', json.load(open(out / 'meta.json')))
