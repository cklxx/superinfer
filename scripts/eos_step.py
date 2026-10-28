"""EOS-STEP: a request ends at the first EOS a step commits, wherever it sits in the accepted block, on the device
runtime and in the CPU DSpark reference.

    source /data/tmp/si-rank0/env.sh   # CUDA 12.8, g++-14 for nvcc
    PYTHONPATH=<z3 + graphviz dir>:$PWD ~/sglang-venv/bin/python scripts/eos_step.py --out DIR [--cpu-fixture DIR2]

Device (any card the runtime targets, sm_89 included; a CUDA torch and the native core): prepare_next_batch itself,
as spec_step.py drives it. One request (prompt 1 token) under MPK_SPEC_DECODE (Eagle3Config(K)), a graph of one
identity task; nothing writes the token row or new_token_nums in the graph, so the host sets them as the step
graph's eagle3_commit would: new_token_nums K + 1 (every block fully accepted) and the row seeded with a filler,
EOS at position 2 + p, p = 0..K (row p of the first decode block: the prompt's iteration ends at step 1). The
request must end with step 2 + p, the EOS its last token. Before T5 the finalize read only a block's last token:
every p < K ran to max_seq_length. With no EOS the request must end at step max_seq_length - 1 exactly: before,
the last K + 1 block overshot it (step 67 of a 64-token row). That run's last block starts 3 tokens from the end,
so its input feed must stop at the row's end: the token row is row 0 of a two-row tensor whose row 1 holds a
canary, and no canary may reach input_tokens (before, the feed read K + 1 tokens past the row).

CPU (`--cpu-fixture`, dspark_executor's seeded synthetic checkpoint): the greedy base and the spec_fixed request
with `eos` set to the token at each position of the base: both must end at that token's first occurrence. Prints
which offset in its accepted block each EOS fell: the fixture's drafts (random, so offset 0), then oracle drafts
(the base's own continuation, every draft accepted), so the EOS lands at every offset 0..K.

Prints `EOS-STEP ...` lines and a final `EOS-STEP: PASS` or `EOS-STEP: FAIL`.
"""
import argparse
from pathlib import Path

import torch

EOS, FILL, CANARY = 7, 3, 11  # none is 0: the prompt's iteration writes output_tokens' zeros at position 1


def device(k: int, length: int, workers: int, scheds: int, out: Path) -> list[tuple[str, bool]]:
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
    from superinfer.mpk.adapters.mirage.runtime.speculative import Eagle3Config
    from superinfer.mpk.adapters.mirage.wire import _meta_tensors  # the runtime's meta set, as wire registers

    params = pkm.PersistentKernel.get_default_init_parameters()
    pages = -(-length // 64) + 1
    params.update(num_workers=workers, num_local_schedulers=scheds, max_seq_length=length,
                  max_num_batched_tokens=k + 1, max_num_pages=pages, page_size=64, kv_groups=None,
                  spec_decode_config=Eagle3Config(spec_length=k), eos_token_id=EOS,
                  meta_tensors=_meta_tensors(torch, length, pages, "cuda", rows=k + 1))
    rows = torch.full((2, length), CANARY, dtype=torch.int64, device="cuda")  # row 1: the next request's
    params["meta_tensors"]["tokens"] = rows[:1]
    pk = pkm.PersistentKernel(**params)
    pk.eos_rows = rows  # the generated code holds its pointer
    x = pk.attach_input(torch.ones(1, 64, dtype=torch.bfloat16, device="cuda"), "x0")
    pk.out = torch.zeros(1, 64, dtype=torch.bfloat16, device="cuda")
    pk.identity_layer(input=x, output=pk.attach_input(pk.out, "out"), grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    pk.compile(output_dir=str(out))
    m = pk.meta_tensors
    results = []
    for p in [*range(k + 1), None]:
        m["step"].zero_(); m["num_new_tokens"].fill_(k + 1); m["prompt_lengths"].fill_(1)
        m["tokens"].fill_(FILL)
        if p is not None:
            m["tokens"][0, 2 + p] = EOS
        pk.init_request_func()
        pk(); pk.wait(); torch.cuda.synchronize()
        step = int(m["step"][0])
        row = m["tokens"][0, :step + 1].tolist()
        if p is None:
            fed = m["input_tokens"].flatten().tolist()
            ok = step == length - 1 and EOS not in row and CANARY not in fed
            want = f"{length - 1}, the row's last, no EOS, last feed {fed} without the next row's {CANARY}"
        else:
            ok = step == 2 + p and row[-1] == EOS and EOS not in row[:-1]
            want = f"{2 + p}, ends in EOS"
        print(f"EOS-STEP device K={k} EOS at block row {p}: step {step} (want {want}) {'ok' if ok else 'FAIL'}",
              flush=True)
        results.append((f"device row {p}", ok))
    return results


def cpu(fixture: Path, k: int, out: int, seed: int) -> list[tuple[str, bool]]:
    from superinfer.mpk.adapters.mirage import dspark_executor as dx
    from superinfer.mpk.adapters.mirage import single_card as sc

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not (fixture / "config.json").exists():
        dx.write_fixture(fixture, seed)
    ex = dx.Executor(fixture, 1, 4 + out + 8)
    results = []
    try:
        t = ex.t
        prompt = sc.prompt_ids(t["vocab_size"], 4, seed)
        base = ex.base(prompt, out)
        drafted = ex.propose

        def oracle(golden: int, start: int, cap: int) -> tuple[list[int], list[float]]:
            # the base's own continuation: every draft accepted, so the EOS lands at every block offset
            done = start - len(prompt) + 1
            return base[done:done + cap], [1.0] * len(base[done:done + cap])

        for name, propose in (("drafts", drafted), ("oracle", oracle)):
            ex.propose = propose
            rep, _ = ex.request(prompt, out, "spec_fixed", k, None)
            offset, at = {}, 1  # base position -> its offset in the accepted block that committed it
            for s in rep["steps"]:
                for i in range(s["accepted_tokens"] + 1):
                    offset[at + i] = i
                at += s["accepted_tokens"] + 1
            for pos in sorted({base.index(tok) for tok in base}):
                eos = base[pos]
                want = base[:pos + 1]
                got_base = ex.base(prompt, out, eos=eos)
                got, _ = ex.request(prompt, out, "spec_fixed", k, None, eos=eos)
                ok = got_base == want and got["output_ids"] == want
                print(f"EOS-STEP cpu {name} EOS {eos} first at output {pos} (block offset {offset.get(pos, '-')}): "
                      f"base {len(got_base)} spec {len(got['output_ids'])} ids (want {len(want)}) "
                      f"{'ok' if ok else 'FAIL'}", flush=True)
                results.append((f"cpu {name} output {pos}", ok))
        ex.propose = drafted
    finally:
        ex.close()
    return results


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--schedulers", type=int, default=4)
    p.add_argument("--out", type=Path, help="the device kernel's build directory (no device part without it)")
    p.add_argument("--cpu-fixture", type=Path, help="the CPU part's synthetic checkpoint directory")
    p.add_argument("--cpu-out", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    results = []
    if a.out is not None:
        results += device(a.k, a.length, a.workers, a.schedulers, a.out)
    if a.cpu_fixture is not None:
        results += cpu(a.cpu_fixture, a.k, a.cpu_out, a.seed)
    ok = bool(results) and all(r for _, r in results)
    print(f"EOS-STEP: {'PASS' if ok else 'FAIL'} ({sum(r for _, r in results)} of {len(results)} cases)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
