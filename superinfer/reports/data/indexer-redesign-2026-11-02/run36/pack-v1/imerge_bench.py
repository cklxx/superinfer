"""Indexer TP4 merge micro-benchmark (PR #47 part (a)): pack -> exchange -> stable merge.

python -I -B imerge_bench.py OUT_DIR [--world N] [--iters N]; spawns N ranks (default: all GPUs).
Per rank, one CUDA graph per (case, exchange): pack this rank's local candidates (score, global
id) into the exchange buffer, exchange (NCCL all_gather_into_tensor + transpose, or a
symmetric-memory one_shot_all_reduce over a zero-padded [rows, world, C, 2] buffer, which is an
exact all-gather), then vLLM's StableTopKFromGatheredCandidatesKernel. Cases at 6 rows:
tokens (512 a rank -> top 512) and layer20 (512 tokens + 2048 blocks a rank in one exchange,
two merges). Stages: full, exchange only (pack + exchange), merge only, and an empty one-kernel
graph that calibrates the replay + event floor to subtract. Each replay follows a device barrier (1-element NCCL all-reduce) outside the
timed events; per-sample time is the max over ranks (MEASURED). Correctness: every rank's
output equals the CPU top-k under (score desc, id asc) on the gathered set, on random and
tie-heavy inputs, and all ranks agree.
"""
import argparse, json, os, statistics as st, sys, traceback
from pathlib import Path

import torch
import torch.distributed as dist

ROWS = 6
CASES = {'tokens': [(512, 512)], 'layer20': [(512, 512), (2048, 2048)]}  # (per-rank candidates, k)


def make_inputs(rank, world, parts, ties, gen):
    out = []
    for c, _ in parts:
        s = (torch.randint(0, 5, (ROWS, c), generator=gen).float() if ties
             else torch.randn(ROWS, c, generator=gen))
        ids = torch.stack([torch.randperm(c * 64, generator=gen)[:c] * world + rank for _ in range(ROWS)])
        out.append((s.cuda(), ids.int().cuda()))
    return out


def reference(gathered, k):
    s, i = gathered[..., 0].double(), gathered[..., 1].double()
    key = torch.stack([-s, i], -1)
    res = []
    for r in range(s.shape[0]):
        order = sorted(range(s.shape[1]), key=lambda j: (key[r, j, 0].item(), key[r, j, 1].item()))[:k]
        res.append(sorted(int(i[r, j]) for j in order))
    return res


def run(rank, world, args):
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1'); os.environ.setdefault('MASTER_PORT', '29613')
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=torch.device('cuda', rank))
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        stable_topk_from_gathered_candidates_cutedsl as merge)
    try:
        import torch.distributed._symmetric_memory as symm
    except Exception as e:  # noqa: BLE001
        symm = None; symm_err = repr(e)
    flag = torch.zeros(1, device='cuda')
    report = {'rank': rank, 'world': world, 'gpu': torch.cuda.get_device_name(), 'results': {}}
    for case, parts in CASES.items():
        width = sum(c for c, _ in parts)
        for xname in ('nccl', 'symm_one_shot'):
            name = f'{case}/{xname}'
            try:
                if xname == 'symm_one_shot':
                    if symm is None:
                        raise RuntimeError(f'symmetric memory unavailable: {symm_err}')
                    buf = symm.empty((ROWS, world, width, 2), dtype=torch.float32, device='cuda')
                    symm.rendezvous(buf, dist.group.WORLD.group_name)
                else:
                    send = torch.empty((ROWS, width, 2), dtype=torch.float32, device='cuda')
                    recv = torch.empty((world, ROWS, width, 2), dtype=torch.float32, device='cuda')
                outs = [torch.empty((ROWS, k), dtype=torch.int32, device='cuda') for _, k in parts]
                src = [None]

                def body(stage='full'):
                    if stage == 'empty':
                        flag.add_(0)
                        return None
                    if stage == 'merge':
                        for gpart, (c, k), o in zip(saved, parts, outs):
                            merge(gpart, k, out=o)
                        return saved
                    if xname == 'symm_one_shot':
                        buf.zero_()
                        off = 0
                        for (s, i), (c, _) in zip(src[0], parts):
                            buf[:, rank, off:off + c, 0].copy_(s); buf[:, rank, off:off + c, 1].copy_(i)
                            off += c
                        g = torch.ops.symm_mem.one_shot_all_reduce(buf, 'sum', dist.group.WORLD.group_name)
                    else:
                        off = 0
                        for (s, i), (c, _) in zip(src[0], parts):
                            send[:, off:off + c, 0].copy_(s); send[:, off:off + c, 1].copy_(i)
                            off += c
                        dist.all_gather_into_tensor(recv, send)
                        g = recv.permute(1, 0, 2, 3).contiguous()
                    if stage == 'exchange':
                        return None
                    off = 0
                    gs = []
                    for (c, k), o in zip(parts, outs):
                        part = g[:, :, off:off + c, :].reshape(ROWS, world * c, 2)
                        part = part if part.is_contiguous() else part.contiguous()
                        merge(part, k, out=o); gs.append(part); off += c
                    return gs

                checks = []
                for ties in (False, True):
                    gen = torch.Generator().manual_seed(1000 + 7 * rank + ties)
                    src[0] = make_inputs(rank, world, parts, ties, gen)
                    gs = body(); torch.cuda.synchronize()
                    ok = True
                    for gpart, o, (_, k) in zip(gs, outs, parts):
                        ref = reference(gpart.cpu(), k)
                        ok &= [sorted(r) for r in o.cpu().tolist()] == ref
                        allo = [torch.empty_like(o) for _ in range(world)]
                        dist.all_gather(allo, o)
                        ok &= all(torch.equal(allo[0].sort(-1).values, a.sort(-1).values) for a in allo)
                    checks.append(bool(ok))
                saved = [x.clone() for x in gs]
                res = {'correct_random_ties': checks}
                for stage in ('empty', 'full', 'exchange', 'merge'):
                    for _ in range(3):
                        body(stage)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        body(stage)
                    samples = []
                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for it in range(args.iters + 200):
                        dist.all_reduce(flag)
                        ev0.record(); graph.replay(); ev1.record(); ev1.synchronize()
                        if it >= 200:
                            samples.append(ev0.elapsed_time(ev1) * 1e3)
                    t = torch.tensor(samples, device='cuda')
                    allt = [torch.empty_like(t) for _ in range(world)]
                    dist.all_gather(allt, t)
                    q = sorted(torch.stack(allt).max(0).values.cpu().tolist())
                    res[stage] = {'iters': len(q), 'max_rank_us_p10': q[len(q) // 10],
                                  'max_rank_us_p50': st.median(q), 'max_rank_us_p90': q[9 * len(q) // 10]}
                    del graph
                report['results'][name] = res
            except Exception:  # noqa: BLE001
                report['results'][name] = {'error': traceback.format_exc()[-1500:]}
            dist.barrier()
    if rank == 0:
        Path(args.out, 'imerge.json').write_text(json.dumps(report, indent=1))
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--world', type=int, default=0); ap.add_argument('--iters', type=int, default=2000)
    args = ap.parse_args()
    world = args.world or torch.cuda.device_count()
    torch.multiprocessing.spawn(run, args=(world, args), nprocs=world, join=True)
    rep = json.loads(Path(args.out, 'imerge.json').read_text())
    for name, r in rep['results'].items():
        if 'error' in r:
            print(f"IMERGE {name}: ERROR " + r['error'].strip().splitlines()[-1]); continue
        print(f"IMERGE {name}: correct={r['correct_random_ties']} max-rank p50 (p10-p90) us: " + "; ".join(
            f"{k} {r[k]['max_rank_us_p50']:.2f} ({r[k]['max_rank_us_p10']:.2f}-{r[k]['max_rank_us_p90']:.2f})"
            for k in ('empty', 'full', 'exchange', 'merge')))


if __name__ == '__main__':
    sys.exit(main())
