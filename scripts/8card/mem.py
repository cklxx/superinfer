"""Per-group bytes of the V4.1 release, stored and BF16-widened, and per card under attn TP8 + MoE EP8
(docs/reports/8card-design.md section 0 and the first table). Reads the tensor table and the config:

    python3 scripts/8card/mem.py tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv \
        tests/server/models/checkpoints/deepseek_v4_1/config.json
"""
import csv, json, re, sys, math
W = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I8": 1, "F8_E8M0": 1}
rows = []
for name, dt, shape, *rest in csv.reader(open(sys.argv[1]), delimiter="\t"):
    dims = [int(x) for x in shape.split(",")]
    count = int(rest[0]) if rest else 1
    n = math.prod(dims)
    stored = n * W[dt] * count
    if dt == "F8_E8M0": wide = 0                       # scales vanish when widened
    elif dt == "I8": wide = n * 2 * 2 * count           # two E2M1 per byte -> bf16
    elif dt == "F8_E4M3": wide = n * 2 * count
    else: wide = stored
    rows.append((name, dt, dims, count, stored, wide))
cfg = json.load(open(sys.argv[2]))["text_config"]
TP = EP = 8
def group(name):
    if name.startswith("mtp."): return "mtp (3 layers, speculative)"
    if name in ("embed.weight",): return "embedding"
    if name in ("head.weight",): return "lm head"
    if name == "norm.weight": return "final norm"
    if ".engram.embed." in name: return "engram tables"
    if ".engram." in name: return "engram projections"
    if ".ffn.experts." in name: return "routed experts"
    if ".ffn.shared_experts." in name: return "shared expert"
    if ".ffn.gate." in name: return "router"
    if ".hc_" in name: return "hyper-connections"
    if re.search(r"\.attn\.(wq_b|wo_a|wo_b|attn_sink)", name): return "attention, per-head (TP-sharded)"
    if ".attn." in name or name.endswith("_norm.weight"): return "attention, shared KV path + norms (replicated)"
    return "other"
# divisor per group under attn TP8 + MoE EP8 (+ shared expert TP8, head vocab-parallel, engram row-sharded)
DIV = {"attention, per-head (TP-sharded)": TP, "routed experts": EP, "shared expert": TP,
       "engram tables": 8, "mtp (3 layers, speculative)": 8}
tot = {}
for name, dt, dims, count, stored, wide in rows:
    g = group(name); s, w = tot.get(g, (0, 0)); tot[g] = (s + stored, w + wide)
order = ["embedding", "lm head", "attention, per-head (TP-sharded)", "attention, shared KV path + norms (replicated)",
         "hyper-connections", "router", "shared expert", "routed experts", "engram tables", "engram projections",
         "final norm", "mtp (3 layers, speculative)"]
assert set(order) >= set(tot), set(tot) - set(order)
G = 1e9
S = Wd = Sc = Wc = 0
print("| group | stored (release) GB | BF16-widened GB | per card: rule | per card stored GB | per card BF16 GB |")
print("|---|---:|---:|---|---:|---:|")
for g in order:
    s, w = tot[g]; d = DIV.get(g, 1)
    rule = f"/ {d}" if d > 1 else "replicated"
    print(f"| {g} | {s/G:.2f} | {w/G:.2f} | {rule} | {s/d/G:.2f} | {w/d/G:.2f} |")
    S += s; Wd += w; Sc += s/d; Wc += w/d
print(f"| **total** | **{S/G:.2f}** | **{Wd/G:.2f}** | | **{Sc/G:.2f}** | **{Wc/G:.2f}** |")
# no-mtp totals
s, w = tot["mtp (3 layers, speculative)"]
print(f"\nwithout mtp: stored {(S-s)/G:.2f} GB, bf16 {(Wd-w)/G:.2f} GB; per card stored {(Sc-s/8)/G:.2f}, bf16 {(Wc-w/8)/G:.2f}")
# per-expert bytes
e = [r for r in rows if r[0].startswith("layers.2.ffn.experts.")]
per_expert = sum(r[4] for r in e) / 384
print("per routed expert per layer stored bytes", per_expert, "bf16", sum(r[5] for r in e)/384)
print("rows", len(rows), "experts rows", sum(1 for r in rows if '.experts.' in r[0]))
