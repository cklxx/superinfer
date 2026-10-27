"""SPEC-STEP: prepare_next_batch per decode step under MPK_SPEC_DECODE vs without, world 1, this card.

    source /data/tmp/si-rank0/env.sh   # CUDA 12.8, g++-14 for nvcc
    PYTHONPATH=<z3 + graphviz dir>:$PWD ~/sglang-venv/bin/python scripts/spec_step.py --lens 64 1024 --out DIR

A CUDA torch and the native core (scripts/build-mirage-native.sh) are needed; any card the runtime targets (sm_89
included). Prints one `SPEC-STEP:` line. 2026-10-28, 4070 Ti, 64 workers: base 9.45 us/step, spec 9.01 us/step.

One request (prompt 1 token, eos -1: it runs to max_seq_length), a graph of one identity task, max_num_batched_tokens
K + 1. Spec on (Eagle3Config(K)): every decode iteration feeds K + 1 tokens; nothing writes new_token_nums, so step
advances 1 an iteration (its fallback), as without. Per step = (T(L2) - T(L1)) / (L2 - L1): one launch's wall time
over L - 1 decode iterations: prepare_next_batch + the one-task graph's scheduling. spec - base is what the
spec-decode path adds to the runtime per step (the step graph's own tasks, eagle3_commit included, not counted).
"""
import argparse, statistics, time
from pathlib import Path
import torch
from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
from superinfer.mpk.adapters.mirage.runtime.speculative import Eagle3Config
from superinfer.mpk.adapters.mirage.wire import _meta_tensors  # the runtime's meta set, as wire registers


def build(length, k, spec, workers, scheds, out):
    params = pkm.PersistentKernel.get_default_init_parameters()
    pages = -(-length // 64) + 1
    params.update(num_workers=workers, num_local_schedulers=scheds, max_seq_length=length,
                  max_num_batched_tokens=k + 1, max_num_pages=pages, page_size=64, kv_groups=None,
                  spec_decode_config=Eagle3Config(spec_length=k) if spec else None,
                  meta_tensors=_meta_tensors(torch, length, pages, "cuda", rows=k + 1))
    pk = pkm.PersistentKernel(**params)
    x = pk.attach_input(torch.ones(1, 64, dtype=torch.bfloat16, device="cuda"), "x0")
    pk.out = torch.zeros(1, 64, dtype=torch.bfloat16, device="cuda")
    pk.identity_layer(input=x, output=pk.attach_input(pk.out, "out"), grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
    pk.compile(output_dir=str(out))
    return pk


def burn():
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lens", type=int, nargs=2, default=(64, 1024))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--schedulers", type=int, default=4)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    per = {}
    for spec in (False, True):
        t = {}
        for length in a.lens:
            d = a.out / f"{'spec' if spec else 'base'}-L{length}"
            d.mkdir(parents=True, exist_ok=True)
            pk = build(length, a.k, spec, a.workers, a.schedulers, d)
            m = pk.meta_tensors
            ts = []
            for r in range(a.reps + 1):
                m["step"].zero_(); m["num_new_tokens"].fill_(1); m["prompt_lengths"].fill_(1)
                pk.init_request_func()
                burn()
                t0 = time.perf_counter()
                pk(); pk.wait(); torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            t[length] = statistics.median(ts[1:]) * 1e6
            print(f"SPEC-STEP run: {'spec' if spec else 'base'} L {length}: {t[length]:.1f} us a launch "
                  f"(median of {a.reps}; steps after: {m['step'].tolist()[:1]})", flush=True)
        l1, l2 = a.lens
        per[spec] = (t[l2] - t[l1]) / (l2 - l1)
    cc = torch.cuda.get_device_capability()
    print(f"SPEC-STEP: base {per[False]:.2f} us/step, spec {per[True]:.2f} us/step (K={a.k}, {a.k + 1} batched "
          f"tokens), spec adds {per[True] - per[False]:.2f} us/step; {a.workers} workers, {a.schedulers} schedulers, "
          f"sm_{cc[0]}{cc[1]}")


if __name__ == "__main__":
    main()
