"""Worker B's independent, stdlib-only DSpark arithmetic; never imports a device runtime.

Run from the repository root, with TMPDIR=/data/tmp. All times are models, not measurements.
The native registration is read with git show at the build script's exact pin, not at clone HEAD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"
RUNTIME = ROOT / "superinfer/mpk/adapters/mirage/runtime"
REPORT = ROOT / "docs/reports/dspark-tiles-worker-b.md"
POSTCOMMIT_REPORT = ROOT / "docs/reports/dspark-tiles-crosscheck-b.md"
WORLD = 8
KMAX = 8
HBM_BYTES_PER_US = 2_700_000
ALPHA_US = 34.68
SAMPLES = 20_000
SEED = 20261026
SHAPES = ((64, 128), (64, 256), (128, 128), (128, 256))


@dataclass(frozen=True)
class Model:
    h: int
    i: int
    experts: int
    topk: int
    shared: int
    layers: int

    @classmethod
    def load(cls) -> Model:
        cfg = json.loads(CONFIG.read_text())
        assert cfg["quantization_config"]["expert_dtype"] == "fp4"
        assert cfg["quantization_config"]["scale_fmt"] == "ue8m0"
        t = cfg["text_config"]
        return cls(*(t[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts",
                                       "num_experts_per_tok", "n_shared_experts", "num_hidden_layers")))

    @property
    def w13(self) -> int:
        return 2 * self.i * (self.h // 2 + self.h // 32)

    @property
    def w2(self) -> int:
        return self.h * (self.i // 2 + self.i // 32)

    @property
    def expert_bytes(self) -> int:
        return self.w13 + self.w2

    @property
    def shared_device(self) -> int:
        # FP8 codes + the copied runtime's row-expanded UE8M0 scale operand.
        return self.shared * 3 * self.h * self.i * 33 // 32

    @property
    def row_bytes(self) -> int:
        # BF16 input, gate/up, post-SwiGLU, W2 output, plus (token, slot, weight).
        return 4 * self.h + 6 * self.i + 12

    @property
    def slab_bytes(self) -> int:
        # Four SoA activation segments are already 128-byte aligned at this H/I.
        return KMAX * (self.row_bytes - 12) + math.ceil(KMAX * 12 / 128) * 128


def unique(m: Model, k: int, *, iid: bool = False) -> float:
    return m.experts * (1 - ((1 - 1 / m.experts) ** (m.topk * k) if iid
                            else (1 - m.topk / m.experts) ** k))


def packed_grid(m: Model, k: int, n: int) -> tuple[int, int, int]:
    # Independently reproduce wire._moe_packed and _packed_rows; tests call the real registrar.
    stride = min(m.experts, k * m.topk)
    budget = max(1, 128 // stride)
    want = max(8, math.ceil(n / budget))
    rows = next(d for d in range(want, n + 1) if n % d == 0)
    return stride, n // rows, rows


def linear_tasks(n: int) -> int:
    """Independent transcription of wire._linear_tasks's aligned-column partition rule."""
    if n / 96 > 400 and n % 256 == 0:
        return n // 256
    for count in (96, 64, *range(63, 0, -1)):
        if n % count == 0 and n / count <= 400 and n // count % 8 == 0:
            return count
    if n % 256 == 0:
        return n // 256
    return next(count for count in range(64, n // 8 + 1)
                if n % count == 0 and n / count <= 400 and n // count % 8 == 0)


def dense_packed_tasks(n: int) -> int:
    want = max(8, math.ceil(n / 128))
    return n // next(d for d in range(want, n + 1) if n % d == 0)


def moe_tasks(m: Model, k: int) -> int:
    routed = sum(x * y for x, y, _ in (packed_grid(m, k, 2 * m.i), packed_grid(m, k, m.h)))
    return (routed + k + linear_tasks(m.experts) + 1 + dense_packed_tasks(2 * m.i * m.shared)
            + linear_tasks(2 * m.i * m.shared) // 2 + dense_packed_tasks(m.h) + m.topk * k
            + k * linear_tasks(m.h))


def route_plan(m: Model, routes: list[list[int]], cols: int = 128) -> dict:
    """Proposed compact expert-major plan, for actual route IDs rather than their expectation."""
    if not 1 <= len(routes) <= KMAX:
        raise ValueError("draft length exceeds reserved capacity")
    by_expert: dict[int, list[tuple[int, int]]] = {}
    for token, experts in enumerate(routes):
        if len(experts) != m.topk or len(set(experts)) != m.topk:
            raise ValueError("each token must have distinct top-k experts")
        for slot, expert in enumerate(experts):
            if not 0 <= expert < m.experts:
                raise ValueError("expert outside config")
            by_expert.setdefault(expert, []).append((token, slot))
    local_pairs = [0] * WORLD
    local_unique = [0] * WORLD
    for expert, rows in by_expert.items():
        owner = expert // (m.experts // WORLD)
        local_pairs[owner] += len(rows)
        local_unique[owner] += 1
    return dict(rows=by_expert, pairs=sum(map(len, routes)), unique=len(by_expert),
                weight_bytes=len(by_expert) * m.expert_bytes,
                tasks=len(by_expert) * (math.ceil(2 * m.i / cols) + math.ceil(m.h / cols)),
                local_pairs=local_pairs, local_unique=local_unique,
                slack_bytes=len(by_expert) * m.slab_bytes - sum(map(len, routes)) * m.row_bytes)


def payload_bytes(m: Model, k: int) -> int:
    """One-pass logical activation payload of all MoE stages, including norm/router/shared/combine.

    Routing map/mask traffic, instruction fetch, spills, repeated cache misses and hyperconnection ops
    are outside this lower-bound model. Weight reads are added separately by moe_bytes().
    """
    expert_stages = (m.topk + m.shared) * k * (4 * m.h + 12 * m.i)
    shared_residual = 2 * m.h * k
    combine = 2 * m.h * (m.topk + 2) * k + 4 * m.topk * k
    router = (2 * m.h + 4 * m.experts + 4 * m.topk) * k
    norm = 4 * m.h * k
    return expert_stages + shared_residual + combine + router + norm


def moe_bytes(m: Model, k: int, *, pair_weight_requests: bool = False) -> float:
    u = m.topk * k if pair_weight_requests else unique(m, k)
    fixed = m.shared_device + 2 * m.experts * m.h + 4 * m.experts + 2 * m.h
    return u * m.expert_bytes + fixed + payload_bytes(m, k)


def communication(m: Model, k: int) -> dict:
    c = 2 * m.h * k
    # Ring reference SEND bytes; the existing NVLS path's physical bytes are not known.
    ring_per_rank = 2 * (WORLD - 1) / WORLD * c
    a2a_global = 2 * m.topk * (WORLD - 1) / WORLD * c
    absent = math.comb(m.experts - m.experts // WORLD, m.topk) / math.comb(m.experts, m.topk)
    coalesced_global = 2 * (WORLD - 1) * (1 - absent) * c
    return dict(buffer=c, ring_rank=ring_per_rank, ring_global=ring_per_rank * WORLD,
                a2a_global=a2a_global, a2a_rank=a2a_global / WORLD,
                coalesced_global=coalesced_global,
                replicated_us=ALPHA_US, a2a_us=2 * ALPHA_US,
                replicated_stack_us=m.layers * ALPHA_US, a2a_stack_us=2 * m.layers * ALPHA_US)


def native_facts() -> dict:
    pin = re.search(r"^MIRAGE_COMMIT=(\w+)", (ROOT / "scripts/build-mirage-native.sh").read_text(), re.M)[1]
    clone = Path(os.environ.get("MIRAGE_SRC", Path.home() / "projects/mirage-mpk"))
    # Prefix even this subprocess's shell command as required by this task.
    src = subprocess.run(["bash", "-c", 'export TMPDIR=/data/tmp; exec git -C "$1" show "$2:src/kernel/task_register.cc"',
                          "worker-b", str(clone), pin], check=True, capture_output=True, text=True).stdout
    body = src[src.index("TaskRegister::register_moe_linear_sm90_task("):]
    const = lambda name: int(re.search(rf"constexpr int {name} = (\d+);", body)[1])
    strides = tuple(map(int, re.search(r"expert_stride = w13_linear \? (\d+) : (\d+);", body).groups()))
    header = (RUNTIME / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    reserved = int(re.search(r"#else\s+constexpr int WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE = (\d+) \* 1024;", header)[1])
    budgets = [int(n) * 1024 - reserved * 1024 for n in re.findall(
        r"MAX_DYNAMIC_SHARED_MEMORY_SIZE =\s*(\d+) \* 1024 - WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE;", header)]
    return dict(pin=pin, output_mma=const("MMA_M"), token_mma=const("MMA_N"), stages=const("num_ab_stages"),
                strides=strides, default_budget=budgets[4], online_budget=budgets[0])


def sample(m: Model) -> list[tuple]:
    rng = random.Random(SEED)
    totals = [[0.0] * 5 for _ in range(KMAX)]
    for _ in range(SAMPLES):
        ids: set[int] = set()
        local_pairs = 0
        for k in range(1, KMAX + 1):
            row = rng.sample(range(m.experts), m.topk)
            ids.update(row)
            local_pairs += sum(e < m.experts // WORLD for e in row)
            local_u = sum(e < m.experts // WORLD for e in ids)
            owners = Counter(e // (m.experts // WORLD) for e in ids)
            for j, value in enumerate((len(ids), local_u, local_pairs, max(owners.values()), len(ids) ** 2)):
                totals[k - 1][j] += value
    return [tuple(x / SAMPLES for x in row) for row in totals]


def table(headers: tuple, rows: list) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def tables(m: Model, facts: dict, sampled: list[tuple]) -> dict[str, str]:
    cfg = json.loads(CONFIG.read_text())["text_config"]
    out = {}
    out["constants"] = table(("quantity", "value"), [
        ("config SHA256", hashlib.sha256(CONFIG.read_bytes()).hexdigest()),
        ("Mirage pin", facts["pin"]), ("H / I / E / top-k / shared / layers", f"{m.h} / {m.i} / {m.experts} / {m.topk} / {m.shared} / {m.layers}"),
        ("window / index top-k / released DSpark block", f"{cfg['sliding_window']} / {cfg['index_topk']} / {cfg['dspark_block_size']}"),
        ("DSpark proposer experts / top-k", f"{cfg['dspark_n_routed_experts']} / {cfg['dspark_num_experts_per_tok']}"),
        ("EP ranks / owned experts / maximum k", f"{WORLD} / {m.experts // WORLD} / {KMAX}"),
        ("HBM B/us / alpha us", f"{HBM_BYTES_PER_US} / {ALPHA_US}"),
        ("synthetic trials / seed", f"{SAMPLES} / {SEED}"),
        ("W13 codes / scales / total B", f"{m.i * m.h:,} / {2 * m.i * m.h // 32:,} / {m.w13:,}"),
        ("W2 codes / scales / total B", f"{m.h * m.i // 2:,} / {m.h * m.i // 32:,} / {m.w2:,}"),
        ("complete routed expert B", f"{m.expert_bytes:,}"),
        ("all target routed weights B", f"{m.layers * m.experts * m.expert_bytes:,}"),
        ("shared FP8 checkpoint / device B", f"{3 * m.h * m.i * m.shared * 1025 // 1024:,} / {m.shared_device:,}"),
        ("BF16 gate / norm / FP32 bias B", f"{2 * m.experts * m.h:,} / {2 * m.h:,} / {4 * m.experts:,}"),
        ("activation payload B per k", f"{payload_bytes(m, 1):,}"),
        ("fixed MoE weights B per layer", f"{moe_bytes(m, 1) - unique(m, 1) * m.expert_bytes - payload_bytes(m, 1):,.0f}"),
        ("native token x output tile / K / stages", f"{facts['token_mma']} x {facts['output_mma']} / 64 / {facts['stages']}"),
        ("default / online dynamic SMEM B", f"{facts['default_budget']:,} / {facts['online_budget']:,}"),
    ])
    out["occupancy"] = table(("k", "pairs", "E[U] iid slots", "E[U] distinct top-k", "E[local pairs]", "E[local U]", "P(no local pair)"), [
        (k, m.topk * k, f"{unique(m, k, iid=True):.6f}", f"{unique(m, k):.6f}", f"{m.topk * k / WORLD:.2f}",
         f"{unique(m, k) / WORLD:.6f}", f"{(math.comb(m.experts - m.experts // WORLD, m.topk) / math.comb(m.experts, m.topk)) ** k:.6f}")
        for k in range(1, KMAX + 1)])
    out["sampling"] = table(("k", "sample mean U", "mean local U", "mean local pairs", "mean max U across ranks", "SE(mean U)"), [
        (k, *(f"{v:.6f}" for v in sampled[k - 1][:4]),
         f"{math.sqrt(max(0, sampled[k - 1][4] - sampled[k - 1][0] ** 2) / SAMPLES):.6f}") for k in range(1, KMAX + 1)])
    out["prefetch"] = table(("k", "W13 union B/rank", "W13+W2 union B/rank", "all-rank full union B", "per-rank full B / HBM us"), [
        (k, f"{unique(m, k) * m.w13 / WORLD:,.2f}", f"{unique(m, k) * m.expert_bytes / WORLD:,.2f}",
         f"{unique(m, k) * m.expert_bytes:,.2f}", f"{unique(m, k) * m.expert_bytes / WORLD / HBM_BYTES_PER_US:.3f}") for k in range(1, KMAX + 1)])
    out["shapes"] = table(("token x output", "W13 tiles/touched expert (each k)", "M=1 waste", "M=8 waste", "BF16 staged SMEM B", "budget fits", "selectable now"), [
        (f"{tm} x {tn}", math.ceil(2 * m.i / tn), f"{100 * (1 - 1 / tm):.4f}%", f"{100 * (1 - KMAX / tm):.4f}%",
         f"{facts['stages'] * 64 * 2 * (tm + tn) + 3 * facts['stages'] * 8:,}",
         "yes" if facts['stages'] * 64 * 2 * (tm + tn) + 3 * facts['stages'] * 8 <= facts['default_budget'] else "no", "no")
        for tm, tn in SHAPES])
    out["tile_work"] = table(("k", "N128 W13 E[tile work]", "N256 W13 E[tile work]", "registered W13 N128 / N256", "N128 W13+W2 E[active work]", "mean padding waste M64 / M128"), [
        (k, f"{unique(m, k) * math.ceil(2 * m.i / 128):.3f}", f"{unique(m, k) * math.ceil(2 * m.i / 256):.3f}",
         f"{m.topk*k*math.ceil(2*m.i/128)} / {m.topk*k*math.ceil(2*m.i/256)}",
         f"{unique(m, k) * (math.ceil(2 * m.i / 128) + math.ceil(m.h / 128)):.3f}",
         f"{100*(1-m.topk*k/(64*unique(m,k))):.4f}% / {100*(1-m.topk*k/(128*unique(m,k))):.4f}%")
        for k in range(1, KMAX + 1)])
    out["tasks"] = table(("k", "packed W13 grid; rows/task", "packed W2 grid; rows/task", "packed W13+W2 tasks", "all MoE tasks/layer", "all MoE tasks/stack"), [
        (k, f"{packed_grid(m, k, 2*m.i)[:2]}; {packed_grid(m, k, 2*m.i)[2]}",
         f"{packed_grid(m, k, m.h)[:2]}; {packed_grid(m, k, m.h)[2]}",
         packed_grid(m, k, 2*m.i)[0] * packed_grid(m, k, 2*m.i)[1] + packed_grid(m, k, m.h)[0] * packed_grid(m, k, m.h)[1],
         moe_tasks(m, k), m.layers * moe_tasks(m, k))
        for k in range(1, KMAX + 1)])
    out["single_card"] = table(("k", "union+shared+router+norm+payload B/layer", "HBM us/layer", "MoE stack B", "MoE stack us", "pair weight requests + rest B/layer"), [
        (k, f"{moe_bytes(m, k):,.2f}", f"{moe_bytes(m, k) / HBM_BYTES_PER_US:.3f}", f"{m.layers * moe_bytes(m, k):,.2f}",
         f"{m.layers * moe_bytes(m, k) / HBM_BYTES_PER_US:.3f}", f"{moe_bytes(m, k, pair_weight_requests=True):,.2f}") for k in range(1, KMAX + 1)])
    out["communication"] = table(("k", "allreduce buffer B/rank", "ring send B/rank [global]", "A2A remote send B/rank [global]", "A2A local-inclusive B/global", "collectives A/B", "alpha us A/B"), [
        (k, f"{(c := communication(m, k))['buffer']:,}", f"{c['ring_rank']:,.0f} [{c['ring_global']:,.0f}]",
         f"{c['a2a_rank']:,.0f} [{c['a2a_global']:,.0f}]", f"{2 * m.topk * c['buffer']:,}", "1 / 2", f"{c['replicated_us']:.2f} / {c['a2a_us']:.2f}") for k in (1, 2, 4, 8)])
    out["coalesced"] = table(("k", "owner-coalesced A2A remote payload B/global", "calls", "alpha us"), [
        (k, f"{communication(m, k)['coalesced_global']:,.2f}", 2, f"{2*ALPHA_US:.2f}") for k in (1, 2, 4, 8)])
    out["home_rank"] = table(("k", "pairwise home sends dispatch B", "home receives return B", "coalesced home sends B (= return B)"), [
        (k, f"{communication(m, k)['a2a_global']/2:,.0f}", f"{communication(m, k)['a2a_global']/2:,.0f}",
         f"{communication(m, k)['coalesced_global']/2:,.2f}") for k in (1, 2, 4, 8)])
    out["blocks"] = table(("k", "expected active-slab slack B/global", "expected active-slab slack B/EP rank", "reserved-pool slack B/global"), [
        (k, f"{unique(m, k) * m.slab_bytes - m.topk * k * m.row_bytes:,.2f}",
         f"{(unique(m, k) * m.slab_bytes - m.topk * k * m.row_bytes) / WORLD:,.2f}",
         f"{m.topk * KMAX * m.slab_bytes - m.topk * k * m.row_bytes:,}") for k in range(1, KMAX + 1)])
    out["policy_constants"] = table(("quantity", "value"), [
        ("BF16 W13 / W2 fixed-stride grid tasks", f"{facts['strides'][0] * 2 * m.i // facts['output_mma']} / {facts['strides'][1] * m.h // facts['output_mma']}"),
        ("proposed 128-column tiles, W13 / W2 / sum", f"{2*m.i//128} / {m.h//128} / {(2*m.i+m.h)//128}"),
        ("max-k static proposed W13 / W2 / sum task slots", f"{m.topk*KMAX*2*m.i//128} / {m.topk*KMAX*m.h//128} / {m.topk*KMAX*(2*m.i+m.h)//128}"),
        ("tasks: norm / gate / top-k / shared W13 / shared act / shared W2 / combine",
         f"k / {linear_tasks(m.experts)} / 1 / {dense_packed_tasks(2*m.i*m.shared)} / {linear_tasks(2*m.i*m.shared)//2} / {dense_packed_tasks(m.h)} / {linear_tasks(m.h)}k"),
        ("row B / expert slab B / per-slab padding B", f"{m.row_bytes:,} / {m.slab_bytes:,} / {m.slab_bytes - KMAX * m.row_bytes}"),
        ("slabs in fixed pool / pool B", f"{m.topk * KMAX} / {m.topk * KMAX * m.slab_bytes:,}"),
        ("six identical experts: k=1 / k=8 active-slab slack B", f"{m.topk * m.slab_bytes - m.topk * m.row_bytes:,} / {m.topk * m.slab_bytes - m.topk * KMAX * m.row_bytes:,}"),
        ("A / B MoE-stack collective floor us", f"{m.layers * ALPHA_US:.2f} / {2*m.layers * ALPHA_US:.2f}"),
        ("target graph A / B collective calls; alpha us", f"{2*m.layers+1} / {3*m.layers+1}; {(2*m.layers+1)*ALPHA_US:.2f} / {(3*m.layers+1)*ALPHA_US:.2f}"),
        ("A2A + restoring replication, calls / us per layer", f"3 / {3*ALPHA_US:.2f}"),
        ("balanced-home ring-versus-A2A saving B/rank per k", f"{communication(m, 1)['ring_rank'] - communication(m, 1)['a2a_rank']:,.0f}"),
        ("balanced-home bandwidth permitting crossover by kmax, B/us", f"{(communication(m, KMAX)['ring_rank'] - communication(m, KMAX)['a2a_rank']) / ALPHA_US:.3f}"),
    ])
    return out


def shared_communication(m: Model, k: int) -> dict:
    """Post-commit correction: return every TP-shared partial, even from ranks with no routed pair."""
    c = communication(m, k)
    dispatch = c["a2a_global"] / 2
    owner_dispatch = c["coalesced_global"] / 2
    shared_return = (WORLD - 1) * c["buffer"]
    return dict(dispatch=dispatch, shared_return=shared_return, fused=dispatch+shared_return,
                coalesced=owner_dispatch+shared_return, restored=dispatch+2*shared_return,
                coalesced_restored=owner_dispatch+2*shared_return)


def non_moe_inventory(m: Model) -> int:
    """One-pass immutable target-weight inventory; omit the MoE norm already charged in moe_bytes()."""
    sizes = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
    records = {}
    for line in (CONFIG.parent / "tensors.tsv").read_text().splitlines():
        name, dtype, shape, *count = line.split("\t")
        records[name] = (dtype, tuple(map(int, shape.split(","))), int(count[0]) if count else 1)
    total = 0
    for name, (dtype, shape, count) in records.items():
        if name.startswith("layers."):
            if int(name.split(".")[1]) >= m.layers:
                continue
            if any(part in name for part in (".ffn.", ".ffn_norm.", ".engram.embed.")):
                continue
        elif name not in ("head.weight", "norm.weight"):
            continue
        if dtype == "F8_E8M0":
            code_dtype, code_shape, _ = records[name.removesuffix(".scale") + ".weight"]
            assert code_dtype == "F8_E4M3" and len(code_shape) == 2
            assert shape == (math.ceil(code_shape[0]/32), math.ceil(code_shape[1]/32))
            total += code_shape[0] * math.ceil(code_shape[1]/32) * count
        else:
            total += math.prod(shape) * sizes[dtype] * count
    return total


def postcommit_tables(m: Model) -> dict[str, str]:
    cfg = json.loads(CONFIG.read_text())["text_config"]
    capacity = m.topk * KMAX
    csr = capacity * (m.row_bytes-12) + math.ceil(capacity*12/128)*128
    fixed = non_moe_inventory(m)
    embedding = 2*m.h
    engram = (len(cfg["engram_layer_ids"]) * (cfg["engram_max_ngram_size"]-1) * cfg["engram_n_heads"]
              * (cfg["engram_head_dim"] + cfg["engram_head_dim"]//32))
    kv = m.layers * (cfg["sliding_window"]+cfg["index_topk"]) * (cfg["head_dim"]+cfg["head_dim"]//32)
    return {
        "shared_return": table(("k", "dispatch B", "shared+routed owner return B", "fused total B", "coalesced total B", "fused + restore B", "coalesced + restore B"), [
            (k, *(f"{shared_communication(m,k)[key]:,.2f}" for key in
                  ("dispatch", "shared_return", "fused", "coalesced", "restored", "coalesced_restored"))) for k in (1,2,4,8)]),
        "alignment": table(("tile", "B data+barrier lower bound B", "aligned storage + headroom B"), [
            (f"{tm}x{tn}", (raw := 8*64*2*(tm+tn)+3*8*8), math.ceil(raw/128)*128+127) for tm,tn in SHAPES]),
        "reconciliation": table(("quantity", "value"), [
            ("B independent commit / A compared commit", "c5134d9 / 9c10abb"),
            ("B row B: activations / descriptors+weight", f"{m.row_bytes-12:,} / 12"),
            ("CSR row capacity / bytes / fixed-slab pool bytes", f"{capacity} / {csr:,} / {capacity*m.slab_bytes:,}"),
            ("CSR saves B over B's fixed-slab pool", f"{capacity*m.slab_bytes-csr:,}"),
            ("non-MoE fixed weight B, after excluding already-counted MoE norms", f"{fixed:,}"),
            ("MoE norm inventory B already counted in original report", f"{m.layers*2*m.h:,}"),
            ("token embedding B / Engram gathered B per target token", f"{embedding:,} / {engram:,}"),
            ("optional all-layer full-window+top-k KV B per target token", f"{kv:,}"),
            ("CSR unused B at kmax: single card / EP rank mean", f"{csr-capacity*m.row_bytes:,} / {csr-capacity*m.row_bytes/WORLD:,}"),
            ("two-phase / replication-restored alpha us", f"{2*ALPHA_US:.2f} / {3*ALPHA_US:.2f}"),
        ]),
        "task_scope": table(("k", "A MoE tasks (normalization excluded)", "B MoE tasks (normalization included)"), [
            (k, moe_tasks(m,k)-k, moe_tasks(m,k)) for k in (1,2,4,8)]),
        "target_inventory": table(("k", "MoEs+other weights+lookups B", "HBM us", "optional KV B", "including optional KV, HBM us"), [
            (k, f"{(total := m.layers*moe_bytes(m,k)+fixed+k*(embedding+engram)):,.2f}",
             f"{total/HBM_BYTES_PER_US:.3f}", f"{k*kv:,}", f"{(total+k*kv)/HBM_BYTES_PER_US:.3f}") for k in (1,2,4,8)])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-report", action="store_true")
    parser.add_argument("--postcommit", action="store_true", help="tables added after the independent commit and worker-A comparison")
    args = parser.parse_args()
    m = Model.load()
    generated = postcommit_tables(m) if args.postcommit else tables(m, native_facts(), sample(m))
    report_path = POSTCOMMIT_REPORT if args.postcommit else REPORT
    if args.check_report:
        report = report_path.read_text()
        for name, value in generated.items():
            assert f"<!-- generated:{name} -->\n{value}\n<!-- end:{name} -->" in report, name
        print(f"PASS: {len(generated)} independently reproduced tables match {report_path.relative_to(ROOT)}")
    else:
        for name, value in generated.items():
            print(f"<!-- generated:{name} -->\n{value}\n<!-- end:{name} -->\n")


if __name__ == "__main__":
    main()
