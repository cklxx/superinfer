"""Every environment switch the core reads (docs/core-standards.md C2): MPK_* anywhere under superinfer/mpk/, and
W4A8_* read there. One entry each: its default, its owner, what it changes and its off-identity, either
`bit-identical: <the check that proves it>` or `changes output: <why>`. A new switch defaults to off unless its PR
proves it bit-identical on the gate's plans.

    python -m superinfer.mpk.flags        # the gate's `flags` check: FLAGS-CHECK: PASS|FAIL

The check reads the core's sources, not the registry's word, as git tracks them (never the linked runtime/deps
checkouts): every whole string literal `MPK_X` / `W4A8_X` in a .py file under superinfer/mpk/ (an env read names its
switch as a literal, os.environ.get("MPK_X") or a table of them, compile_paths.ENV) and every getenv("MPK_X") in the
device sources needs an entry; an entry nothing reads fails too, and so does a switch name built at run time
(f"MPK_{x}"), which no registry can list.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

NAME = re.compile(r"(?:MPK|W4A8)_[A-Z0-9_]+")
OFF = re.compile(r"(bit-identical|changes output): \S")
DEVICE_SOURCES = ("*.cuh", "*.cu", "*.h", "*.cc")


@dataclass(frozen=True)
class Flag:
    name: str
    default: str  # as the reader sees it unset ("unset" when it reads no default)
    owner: str  # the worker who answers for it
    changes: str  # what it changes when set
    off_identity: str  # "bit-identical: <check>" or "changes output: <why>", at the default


def unproven(sha: str) -> str:
    """The off-identity of a switch whose introducing commit states no check: a to-do for its owner."""
    return f"changes output: unproven (no off-identity check in {sha})"


REGISTRY: tuple[Flag, ...] = (
    # si-engram
    Flag(
        name="MPK_PREFILL_SKIP",
        default="0",
        owner="si-engram",
        changes="1: a DSpark prefill pass before the prompt's last skips the draft and back parts (wire.prefill_skip, -DMPK_PREFILL_SKIP)",
        off_identity="bit-identical: unset appends no skip table and no -DMPK_PREFILL_SKIP; the k=5 world-4 rank-0 step graph's test_rank0.cu and task_graph_rank0.json are byte-identical to main 172e8021's",
    ),
    Flag(
        name="MPK_PREFILL_ROWS",
        default="unset",
        owner="si-engram",
        changes="8: the DSpark step graph's target and front at 8 rows, 8 prompt tokens a prefill pass, a verify pass k + 1 (-DMPK_SPEC_DECODE_ROWS)",
        off_identity="bit-identical: unset plans k + 1 rows and passes no -DMPK_SPEC_DECODE_ROWS; the step graph's test_rank0.cu and task_graph_rank0.json are byte-identical to main 172e8021's, and the accept and commit clamps equal the old ones at rows <= k + 1",
    ),
    Flag(
        name="MPK_NVSHMEM_INC",
        default="unset",
        owner="si-engram",
        changes="the NVSHMEM header directory of a world > 1 build (compile_paths)",
        off_identity="bit-identical: by construction, where nvcc finds nvshmem.h, not the kernel's source or flags (3bb82cef: 63af900's defaults unchanged)",
    ),
    Flag(
        name="MPK_NVSHMEM_LIB",
        default="unset",
        owner="si-engram",
        changes="the NVSHMEM library directory of a world > 1 build",
        off_identity="bit-identical: by construction, where the build finds libnvshmem (3bb82cef: 63af900's defaults unchanged)",
    ),
    Flag(
        name="MPK_MPI_INC",
        default="unset",
        owner="si-engram",
        changes="the MPI header directory of a world > 1 build",
        off_identity="bit-identical: by construction, where nvcc finds mpi.h (3bb82cef: 63af900's defaults unchanged)",
    ),
    Flag(
        name="MPK_MPI_LIB",
        default="unset",
        owner="si-engram",
        changes="the MPI library directory of a world > 1 build",
        off_identity="bit-identical: by construction, where the build finds libmpi (3bb82cef: 63af900's defaults unchanged)",
    ),
    Flag(
        name="W4A8_DIAG_LAYERS",
        default="unset",
        owner="si-engram",
        changes="N: plan the first N decoder layers only, a non-faithful diagnostic (diagnostic.config)",
        off_identity="bit-identical: unset returns the config itself, the full plan; a DIAG run is never evidence (launch_guard evidence refuses it)",
    ),
    Flag(
        name="W4A8_DIAG_HC",
        default="unset",
        owner="si-engram",
        changes="0: the plan without the hyper-connection trunk (hc=False), diagnostic",
        off_identity="bit-identical: unset keeps the trunk, plan_options() is empty (eb697a85)",
    ),
    Flag(
        name="W4A8_DIAG_LOCAL_ALLREDUCE",
        default="unset",
        owner="si-engram",
        changes="1: every allreduce a local copy, each rank's kernel built at world size 1, diagnostic",
        off_identity="bit-identical: unset keeps the collectives (eb697a85)",
    ),
    Flag(
        name="W4A8_DROP_ENGRAM",
        default="unset",
        owner="si-engram",
        changes="1: the plan without the Engram layers' module (the Engram-free subset every device run so far used)",
        off_identity="bit-identical: unset passes drop_engram_layers=False, the plan before the switch (gate engram-decoder: layers [1, 14] carry Engram)",
    ),
    Flag(
        name="W4A8_ENGRAM_HOST",
        default="unset",
        owner="si-engram",
        changes="1: world 4 maps the release's Engram tables in host memory and wires them into each rank (single_card)",
        off_identity="bit-identical: unset maps no table and gives bind_runtime no host_tables or engram_token_table",
    ),
    Flag(
        name="W4A8_LOCAL_DIR",
        default="unset",
        owner="si-engram",
        changes="the release snapshot on the node: bytes read from it, not downloaded; the Engram host tables' source",
        off_identity="bit-identical: by construction, where the release files are read from, not which",
    ),
    Flag(
        name="W4A8_PREFILL_ROWS",
        default="unset",
        owner="si-engram",
        changes="R (1..8): the device plan at R rows, a prompt R tokens a pass (chunked prefill), decode one token a pass",
        off_identity="bit-identical: unset is the one-row plan, unchanged (6f355688; gate eight-dry-run plans it)",
    ),
    Flag(
        name="W4A8_PROMPT_IDS",
        default="unset",
        owner="si-engram",
        changes="a JSON file of prompt ids replacing the seeded prompt (single_card.prompt_ids, dspark_launch)",
        off_identity="bit-identical: unset is the seeded prompt as before (tests/mpk/test_think_prompts.py pins it)",
    ),
    Flag(
        name="W4A8_EIGHT_LOGS",
        default="unset",
        owner="si-engram",
        changes="the directory the bench's ranks write their logs and reports to",
        off_identity="bit-identical: by construction, a log directory",
    ),
    Flag(
        name="W4A8_EIGHT_MODEL_ROOT",
        default="unset",
        owner="si-engram",
        changes="the root under which each MPI rank loads its rank-<r> shard",
        off_identity="bit-identical: by construction, where a rank finds its own shard",
    ),
    # si-green
    Flag(
        name="MPK_AR_LL",
        default="0",
        owner="si-green",
        changes="1 (with MPK_ALLREDUCE=oneshot): every oneshot exchange as the LL protocol, one 64-bit {value, epoch} store per value and peer, no fence, signal or reset (wire.ar_ll, -DMPK_AR_LL, patch 0056)",
        off_identity="bit-identical: unset adds no -DMPK_AR_LL, and the sm_90a SASS of nvshmem-alpha.cu and of a TU with both oneshot tasks (CAP, BATCH 6, MPK_MAX_NUM_BATCHED_TOKENS 6 and 8) is identical to its base's (0056); on is bit-identical by construction (same slots, rank-order sum; AR-DEVICE-CHECK)",
    ),
    Flag(
        name="MPK_TARGET_ARGMAX_FUSED",
        default="0",
        owner="si-green",
        changes="1 (with MPK_ALLREDUCE=oneshot): the target lm_head's swapAB tasks find their own argmax and one oneshot step replaces argmax_partial, pack, allreduce, unpack and reduce, 4 tasks and 4 hops fewer a step (wire.target_argmax_fusions, patch 0054)",
        off_identity="bit-identical: target_argmax_fusions returns {} before touching the plan, and the native side only adds a defaulted template parameter (Argmax = false) and new functions (0054); on is designed bit-identical (the first maximum over the vocab), node token identity still owed",
    ),
    Flag(
        name="MPK_ATTN_KV_TILE",
        default="64",
        owner="si-green",
        changes="32: attend_split's KV tile halves, 2x the splits a layer (the plan, the DSpark draft's block splits and the CPU runtime read it)",
        off_identity="bit-identical: unset or 64, the R1 and R6 task_graph_rank0.json byte for byte T9 (a)'s (6384098e); 32 reassociates the merge's fp32 sums",
    ),
    Flag(
        name="MPK_HC_DEFER",
        default="0",
        owner="si-green",
        changes="1: each attention site's hc_split registers after its q_a_kv, so q_a_kv's tasks stop queueing behind it on their workers (wire.hc_defer; ordering only)",
        off_identity="bit-identical: hc_defer returns the steps unchanged, so registration, the task graph and the generated code are main's; on is bit-identical by construction (the same tasks and dataflow, the task graphs compared in its commit)",
    ),
    Flag(
        name="MPK_MARKOV_FUSED",
        default="0",
        owner="si-green",
        changes="1 (with MPK_ALLREDUCE=oneshot): a DSpark Markov step's argmax exchange tail runs argmax_unpack, argmax_reduce and the next row's markov embed, 3 of the step's 7 tasks and hops fewer (0048 B)",
        off_identity="bit-identical: off, wire.markov_fusions returns {} before touching the plan, the wiring before the switch; on is designed bit-identical, node token identity still owed",
    ),
    Flag(
        name="MPK_MARKOV_HEAD",
        default="1",
        owner="si-green",
        changes="with MPK_MARKOV_FUSED=1: the Markov head runs argmax and pack in its own epilogue (v41_linear_bf16 format 3), 2 links a step (0050)",
        off_identity="bit-identical: no effect at MPK_MARKOV_FUSED=0; with it, =1 reassociates the head's sums, so a near-tie draft can flip by one bf16 ulp (tau only, target tokens unaffected), =0 is 0048 alone",
    ),
    # si-manifest
    Flag(
        name="MPK_CONF_CAP",
        default="0",
        owner="si-manifest",
        changes="1: a cap task after the DSpark draft pass keeps the longest prefix of drafts scoring >= sigmoid(MPK_CONF_CAP_THR); the next verify routes, allreduces and stores only that many rows (0051)",
        off_identity="changes output: with the cap off the router's row count is qo_indptr's, so the narrow draft part routes 6 rows into its 5-row [experts, rows] map (#356); si-manifest-capfix restores the static rows",
    ),
    Flag(
        name="MPK_CONF_CAP_THR",
        default="-0.75",
        owner="si-manifest",
        changes="the cap's threshold, a logit (cut at sigmoid ~ 0.3208), read only with MPK_CONF_CAP=1",
        off_identity="bit-identical: not read with the cap off (CONF-CAP-CHECK: PASS pins the rule, the default and the bad-value error)",
    ),
    Flag(
        name="MPK_ALLREDUCE",
        default="nvls",
        owner="si-manifest",
        changes="the TP collective: nvls (multicast tiles), allgather (NVSHMEM puts + local reduction, UNTESTED on SM90), oneshot (patch 0030, si-world4's line: each tile put to every peer, summed locally)",
        off_identity="bit-identical: by construction, nvls is the registration before the switch; allgather and oneshot reorder the bf16 sums",
    ),
    Flag(
        name="MPK_PRENORM",
        default="1",
        owner="si-manifest",
        changes="1: q_b_proj runs q_a_norm as its prologue (v41_linear_packed_norm, patch 0025), one task and hop fewer a layer; 0 keeps the norm task",
        off_identity="bit-identical: PRENORM-DEVICE-CHECK: PASS 5 cases at R 1, 4, 8 (sm_89): v41_linear_packed_norm bit-identical to rmsnorm + v41_linear_packed",
    ),
    Flag(
        name="MPK_PRENORM_INDEX_Q",
        default="1",
        owner="si-manifest",
        changes="1: index_q_proj takes q_a_norm as its prologue too, no q_a_norm task on an index layer",
        off_identity=unproven("0571471f"),
    ),
    Flag(
        name="MPK_ATTN_ROPE_FUSION",
        default="1",
        owner="si-manifest",
        changes="1: inverse_rope runs as the attention merge's epilogue (patch 0036), one task and hop fewer a block",
        off_identity="bit-identical: ATTN-DEVICE-CHECK: PASS sm_89, 16 cases (34ebb295): the fused merge equals merge + v41_inverse_rope bit for bit",
    ),
    Flag(
        name="MPK_KV_STORE_FUSION",
        default="1",
        owner="si-manifest",
        changes="1: swa_kv_store runs in the kv_gather's tasks (patch 0039), one task and hop fewer a block",
        off_identity="bit-identical: ATTN-DEVICE-CHECK (c5150699): every byte of rows, valid, the ring and the block buffer equals v41_swa_kv_store then v41_kv_gather",
    ),
    Flag(
        name="MPK_HC_NORM_EPILOGUE",
        default="1",
        owner="si-manifest",
        changes="1: attn_norm / ffn_norm run as hc_pre_apply's epilogue",
        off_identity=unproven("888e28a6"),
    ),
    Flag(
        name="MPK_HC_POST_FUSION",
        default="1",
        owner="si-manifest",
        changes="1: hc_post runs the next site's hc_pre_apply (and its norm)",
        off_identity="bit-identical: hc_device_check (7d168f83): hc_post then hc_pre_apply bitwise equal to the fused task",
    ),
    Flag(
        name="MPK_HC_PRENORM_SPLIT",
        default="64",
        owner="si-manifest",
        changes="G: hc_prenorm over G tasks, each a K slice, reduced in the split (patch 0023); 1 is one task",
        off_identity=unproven("46138fce"),
    ),
    Flag(
        name="MPK_HC_ROW_TASKS",
        default="1",
        owner="si-manifest",
        changes="1: pre_apply, the split and post run one task a row in an R-row plan (patch 0035); 0 one task over the rows",
        off_identity="bit-identical: hc_device_check vs --row-tasks (296d3f7b): every tensor equal to the single task's",
    ),
    Flag(
        name="MPK_HC_SINKHORN_FUSION",
        default="1",
        owner="si-manifest",
        changes="1: hc_split_mixes runs the site's Sinkhorn in its tail (patch 0034)",
        off_identity=unproven("25f57aaa"),
    ),
    Flag(
        name="MPK_HC_AR_POST",
        default="1",
        owner="si-manifest",
        changes="1 (with MPK_ALLREDUCE=oneshot): the oneshot allreduce's tiles run the hc_post and the next site's pre_apply on their columns (patch 0044)",
        off_identity="changes output: unproven under MPK_ALLREDUCE=oneshot (no off-identity check in 476a5be4); no effect at the default nvls",
    ),
    Flag(
        name="MPK_QB_SPLIT",
        default="1",
        owner="si-manifest",
        changes="1: q_b_proj as two uniform ops (64- and 80-row tasks) when its launch event would pass the 128 workers",
        off_identity=unproven("61720944"),
    ),
    Flag(
        name="MPK_PROFILE",
        default="unset",
        owner="si-manifest",
        changes="1: a profiling build (-DMPK_ENABLE_PROFILING) with a device profile buffer; launches alternate recording",
        off_identity="bit-identical: by construction, unset adds no -DMPK_ENABLE_PROFILING and no buffer (c76e70af: defaults unchanged)",
    ),
    Flag(
        name="MPK_PROFILE_MB",
        default="2048",
        owner="si-manifest",
        changes="the profile buffer's size, read only with MPK_PROFILE=1",
        off_identity="bit-identical: not read with MPK_PROFILE unset",
    ),
    Flag(
        name="MPK_TRAP_PRINTF",
        default="unset",
        owner="si-manifest",
        changes="1: the allreduce trap's printf line is compiled in (debug build)",
        off_identity="bit-identical: unset compiles the trap without its printf, which only runs on a trap (e8acbbb1: worker_kernel vprintf calls 2 -> 0; gate compile-sm90: 0 CALLs)",
    ),
    Flag(
        name="MPK_WATCHDOG_S",
        default="120",
        owner="si-manifest",
        changes="seconds before the host watchdog reads a running launch's event counters (0 off)",
        off_identity="bit-identical: by construction, a host thread copying the counters on a side stream, the kernel unchanged (bb84cd9e; device UNTESTED)",
    ),
    # si-world4
    Flag(
        name="MPK_MOE_LAYOUT",
        default="tp",
        owner="si-world4",
        changes="the routed experts' cut: tp (the default since T1) every rank a column slice of every expert, ep whole experts per rank (tp_shard.moe_layout)",
        off_identity="changes output: the default tp splits each expert's w2 sum over the ranks, so the device sums its bf16 partials in another order than ep did before T1; the CPU world-1 and world-8 runs agree bit for bit with float64 partials (9223b1fb), the device is unproven",
    ),
    Flag(
        name="MPK_ACT_QUANT",
        default="0",
        owner="si-world4",
        changes="1: the routed W13 and the W2+combine quantize each 32-value activation group to E4M3 with a UE8M0 scale, as the release's linear() does; the shared expert and the dense linears stay bf16 (patch 0045)",
        off_identity="changes output: on is the release's quantization, the CPU runtime's _act_quant at SI_CPU_ACT_QUANT=1 within one BF16 ulp (moe_device_check --act-quant); off until the quantized set is checked against model.py (e63c02e0)",
    ),
    Flag(
        name="MPK_ALLREDUCE_TILE_COLS",
        default="128",
        owner="si-world4",
        changes="columns per allreduce tile task (a positive multiple of 8): 512 makes the 5120-wide stream 10 tile tasks, not 40",
        off_identity="bit-identical: the NVLS tile sum and the oneshot sum add the world partials per element in rank order (allreduce.cuh, nvshmem_oneshot_allreduce), so the tile width never enters the sum",
    ),
    Flag(
        name="MPK_MOE_SPLIT",
        default="held",
        owner="si-world4",
        changes="held: the packed MoE's columns cut as patch 0033 does; all: every slot counted, the cut before 0033, an A/B",
        off_identity=unproven("b2557cfa"),
    ),
    Flag(
        name="MPK_MOE_SPLIT_ACTIVE",
        default="1",
        owner="si-world4",
        changes="1 (above stride 6): the W13+SwiGLU tasks sized to the step's useful experts (v41_moe_split_chunk); 0 the 6-param static task",
        off_identity="bit-identical: the split is exact, moe_device_check compares it against the static split (d052e44c)",
    ),
    Flag(
        name="MPK_MOE_SPLIT_WIDTH",
        default="grid for active R6/C576/stride36 with C192 grid tiles; whole otherwise",
        owner="si-world4",
        changes="grid: emit one grid.y tile's ROWS (0058), now the default only for the run6 R6 shape; whole: explicit opt-out preserving the whole-output ROWS; same launch grid",
        off_identity="changes output: emitted R6 C576 becomes C192 by default; run6 matched H200 whole/grid decoded ids and histograms identical (1837 ids), not a claim of identical intermediate tensors; R1/R5 unchanged, whole restores prior emission",
    ),
    Flag(
        name="MPK_NEXT_PREFETCH",
        default="0",
        owner="si-world4",
        changes="1: 16 v41_prefetch tasks a layer pull the next layer's q_a_kv, q_b, wv, o_proj and router-gate weights into L2 after its MoE allreduce (patch 0046)",
        off_identity="bit-identical: the tasks read a dependency token and write a dummy nobody reads; without them every other task's producers are unchanged at R1, R6 and R8 (9cacab76: 0 of 50007/51532/51662 tasks differ)",
    ),
    Flag(
        name="MPK_ROUTER_GATE",
        default="bf16x8",
        owner="si-world4",
        changes="weight rows per v41_linear_bf16 task for the router gate: bf16x8 (48 tasks), bf16 (4 rows, 96 tasks) or swapab (linear_swapAB, the path before the switch)",
        off_identity="changes output: the fp32 sums run in another order than swapab's, so a logit can differ in its last bits and a near tie route the other expert; gate_device_check is within one BF16 ulp, ref-l2 not run (8d04874e)",
    ),
)


def tracked(root: Path, *patterns: str) -> list[Path]:
    """The files git tracks under root/superinfer/mpk matching `patterns`, sorted: never an untracked or linked tree
    (runtime/deps holds third-party checkouts, Python 2 among them, that the core does not read)."""
    specs = [f"superinfer/mpk/{p}" for p in patterns]
    out = subprocess.run(["git", "ls-files", "-z", "--", *specs], cwd=root, check=True, capture_output=True, text=True)
    return sorted(root / name for name in out.stdout.split("\0") if name)


def readers(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Switch name -> where the core names it (path:line), and the switch names built at run time, in the files git
    tracks."""
    found: dict[str, list[str]] = {}
    built = []
    package = root / "superinfer" / "mpk"
    for path in tracked(root, "*.py"):
        if path == package / "flags.py":
            continue
        where = path.relative_to(root)
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and NAME.fullmatch(node.value):
                found.setdefault(node.value, []).append(f"{where}:{node.lineno}")
            elif isinstance(node, ast.JoinedStr) and len(node.values) > 1:
                head, after = node.values[0], node.values[1]
                if (
                    isinstance(head, ast.Constant)
                    and isinstance(after, ast.FormattedValue)
                    and re.fullmatch(r"(?:MPK|W4A8)_[A-Z0-9_]*", str(head.value))
                ):
                    built.append(f"{where}:{node.lineno}")
    for path in tracked(root, *DEVICE_SOURCES):
        for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            for name in re.findall(r"getenv\(\s*\"((?:MPK|W4A8)_[A-Z0-9_]+)\"", line):
                found.setdefault(name, []).append(f"{path.relative_to(root)}:{i}")
    return found, built


def check(root: Path, registry: tuple[Flag, ...] = REGISTRY) -> list[str]:
    """The C2 violations under `root`, each one line; none when every switch read is registered and proven."""
    found, built = readers(root)
    names = [f.name for f in registry]
    bad = [f"{n} registered {names.count(n)} times" for n in sorted(set(names)) if names.count(n) > 1]
    bad += [
        f"{name} read at {', '.join(where[:3])} has no entry in superinfer/mpk/flags.py"
        for name, where in sorted(found.items())
        if name not in names
    ]
    bad += [f"{f.name} is registered but nothing under superinfer/mpk/ reads it" for f in registry if f.name not in found]
    bad += [f"a switch name built at run time at {where}: name it as a literal so it can be registered" for where in built]
    for f in registry:
        if not NAME.fullmatch(f.name):
            bad.append(f"{f.name!r} is not an MPK_* or W4A8_* name")
        if not (f.default and f.owner and f.changes):
            bad.append(f"{f.name}: default, owner and what it changes must all be given")
        if not OFF.match(f.off_identity):
            bad.append(f"{f.name}: off-identity {f.off_identity!r} is neither 'bit-identical: <check>' nor 'changes output: <why>'")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C2: every MPK_*/W4A8_* switch the core reads is registered and proven")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="the repository to read")
    a = ap.parse_args(argv)
    bad = check(a.root)
    for line in bad:
        print(f"FLAGS-CHECK: {line}")
    if bad:
        print(f"FLAGS-CHECK: FAIL {len(bad)} problem(s) under {a.root / 'superinfer/mpk'}")
        return 1
    proven = sum(f.off_identity.startswith("bit-identical") for f in REGISTRY)
    print(
        f"FLAGS-CHECK: PASS {len(REGISTRY)} switches read and registered, {proven} bit-identical at their default, "
        f"{len(REGISTRY) - proven} changing output (owners: {', '.join(sorted({f.owner for f in REGISTRY}))})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
