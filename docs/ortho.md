# Orthogonality: three axes, one kernel table

Owner question: 「每一个抽象层次都能对齐独立正交吗」. Before this round the answer was no
(`docs/brief-ortho.md`). This file is the frozen design. Signatures in §4 are frozen for
ORT-A/B/C; a change needs a line in `docs/CHANGE-REQUESTS.md` and the lead's sign-off.

## 1. Coordinates and axes

A deployment is a point in **platform × family × checkpoint** (inputs). One pure function
turns it into three **axis values** (outputs):

| Axis | Value object | Decides | Inputs it may read | Consumers |
|---|---|---|---|---|
| Precision | `Precision` | runtime expert dtype, FP8 scale block, packed-vs-FP32 GEMM scales, dequant-on-load, indexer Q/K dtype, the checkpoint's source format | platform capabilities, checkpoint `quantization_config` + `text_config` layout, the expert-dtype flag | `linear.py`, `mlp.py`, `attn.py`, `weights.py`, `loading.py`, `config.py`, `index_attn.py` |
| Kernels | `KernelSet` | the kernel name per role (attention, moe, gate, mhc, index, candidate_index, decode_index, absorb_einsum; port roles for GLM/Kimi) | platform name, family, `Precision` fields named in the table's `when` keys, call facts | `attention_backend.py`, `attn.py`, `mlp.py`, `hc.py`, `index_attn.py`, `superinfer/models/ports/h200.py` |
| Cache | `CacheFormat` | main sparse-KV dtype, index-cache dtype, index-cache bytes per token | platform capabilities, checkpoint `text_config.use_fp4_sparse_kv`, `Precision.index_dtype` (declared crossing §2) | `config.py`, `cache_engine.py`, `model_metadata_utils.py`, `index_attn.py` |

`Profile = (platform, family, precision, kernels, cache)`. The platform is carried along as the
input coordinate (`PlatformFacts`), not as an axis. Code that needs a runtime-API fact asks
for a named capability, `profile.platform.has("cuda_runtime")`. It never asks which platform it is on.

Platforms, by capability (closed vocabulary, `deepinfer/kernels.toml [capabilities]`):

| Platform | `cuda_runtime` | `fp4_mma` | `packed_ue8m0_scales` | `fp8_block32` |
|---|---|---|---|---|
| `sm100` | yes | yes | yes | yes |
| `sm90` | yes | — | — | — |
| `ascend` | — | yes | yes | yes |

Precision derivation (DeepSeek-V4.1; equals the SM90-round `PrecisionProfile` on every input):

| Field | Rule |
|---|---|
| `dequant_on_load` | `not has("fp4_mma")` (checkpoint experts are FP4) |
| `expert_dtype` | flag, else `"fp4"` if `fp4_mma` else `"fp8"`; allowed `("fp4",)` with `fp4_mma`, else `("fp8","bf16")` |
| `granularity` | `32` if `fp8_block32` else `128` |
| `weight_block` | `(1, 32)` if `fp8_block32` else `(128, 128)` (the GEMM `recipe` row/col for weight scales) |
| `packed_scales` | `has("packed_ue8m0_scales")` |
| `index_dtype` | `"fp4"` if `fp4_mma` else `"fp8"` |
| `source_*` | from `quantization_config`; defaults `("fp4", (32, 32), "ue8m0")` without a checkpoint |

Cache derivation: `main_kv = "fp4"` iff `has("fp4_mma")` and `text_config.get("use_fp4_sparse_kv", True)`,
else `"fp8"`; `index_kv = precision.index_dtype`; `index_cache_bytes(d) = d//2 + d//32` for FP4,
`d + 4` for FP8.

## 2. The crossing table (who may depend on whom)

| Output ↓ / input → | platform caps | platform name | family | checkpoint | Precision | call facts |
|---|---|---|---|---|---|---|
| `Precision` | yes | message text only | selects the validator | yes | — | — |
| `KernelSet` | — | yes (`platforms` of an option) | selects the role table | — | only fields named in `when` | declared per role |
| `CacheFormat` | yes | — | selects the rule | `use_fp4_sparse_kv` | `index_dtype` only | — |

Declared crossings. Each is a real data dependency, written down instead of hidden:

1. `CacheFormat.index_kv ← Precision.index_dtype`. The indexer computes Q·K in the dtype the index
   cache stores, so they cannot vary independently.
2. `KernelSet ← Precision.index_dtype, granularity` through `when` keys (`index`, `candidate_index`,
   `decode_index`, `absorb_einsum`). Expert dtype does **not** enter the KernelSet value. `moe` takes
   `mma` as a call fact, because `mlp.py` derives it from the loaded weight dtype.
3. Call facts: `moe(mma, within_nvl)`, `decode_index(page_size, candidates)`, GLM
   `expert_parallel`. Page size is engine cache config, not a profile output. The non-MX paged
   indexer accepts only page 64, so `decode_index` names `page_size` as a fact.

Everything not in this table is independent. §6 lists the tests that prove it.

## 3. The one kernel table: `deepinfer/kernels.toml`

Lives in the engine package. The serving layer reads the file by path and never imports deepinfer outside
the adapter and the ports (`tests/server/test_engine_seam.py`). The engine never reads a serving-layer file.
Parsed with stdlib `tomllib`, so it adds no dependency.

```toml
schema = 1
[capabilities]                      # name = description; closed vocabulary
[platforms.<name>]                  # capabilities = [...]
[families.<family>]                 # utilities = [...]   deep_gemm helpers, not matrix kernels
[families.<family>.roles.<role>]    # facts = [...]       call facts this role needs
[[families.<family>.roles.<role>.options]]   # ordered; first match wins
kernel = "<implementation name used by code>"
probe = "<[[probe]].key of the same family>"   # optional; absent = in-tree reference
platforms = ["sm90", ...]                       # required
when = { <Precision field or role fact> = [allowed values] }   # optional
[docs.<family>]                     # renderer: heading/column titles for that family's table
[[probe]]                           # one per docs/kernels.md row, in document order
family = "deepseek_v4_1"; key = "deep_gemm.mega_mhc"; module = "deep_gemm"; symbol = "mega_mhc"
architectures = [100]               # conservative SM90-probe allowlist (unchanged semantics)
source = "..."; computes = "..."; status = "..."; fallback = "..."   # the four docs cells, verbatim
```

Readers: `deepinfer.platform.load_kernel_table` (platforms, roles, utilities; ignores `probe`/`docs`;
rejects unknown keys inside roles/options); `superinfer.kernels.table` (probe rows + docs), used by
`superinfer.kernels.probe` and `superinfer.kernels.render`; `superinfer/models/ports/h200.py` through
`deepinfer.platform.resolve_kernels` (function-level import; ports may import deepinfer).

Resolution: keep options whose `platforms` contain the platform and whose precision `when` keys
match; strip those keys. A role with no option left raises `MissingCapability` naming the
platform, family and role. `select(role, **facts)` then takes the first option whose remaining `when`
keys all match. Passing a fact the role does not declare, or omitting one it does, is a `TypeError`.

GLM-5.3 and Kimi-K3 roles are named by their probe key, as `KernelChoice.probe_key` is today. Their
options are `[implementation, fallback]`, all `platforms = ["sm90"]`. GLM's two MoE roles carry
`when = { expert_parallel = [...] }`.

## 4. Frozen signatures (`deepinfer/platform.py`, stdlib only at module level)

```python
NATIVE_FAMILY = "deepseek_v4_1"

class MissingCapability(ValueError): ...   # message starts "<platform> lacks capability '<cap>'" or names the role

@dataclass(frozen=True, slots=True)
class PlatformFacts:
    name: str
    capabilities: frozenset[str]
    def has(self, capability: str) -> bool  # KeyError-like ValueError for a name outside [capabilities]

@dataclass(frozen=True, slots=True)
class Precision:
    expert_dtype: str            # "fp4" | "fp8" | "bf16"
    granularity: int             # 32 | 128
    weight_block: tuple[int, int]
    packed_scales: bool
    dequant_on_load: bool
    index_dtype: str             # "fp4" | "fp8"
    source_expert_dtype: str = "fp4"
    source_block: tuple[int, int] = (32, 32)
    source_scale: str = "ue8m0"
    @property
    def mma(self) -> str         # "bf16xbf16" | "fp8x" + expert_dtype

@dataclass(frozen=True, slots=True)
class KernelOption:
    kernel: str
    probe: str | None
    when: tuple[tuple[str, tuple[object, ...]], ...]   # call facts only, after resolution

@dataclass(frozen=True, slots=True)
class KernelSet:
    platform: str
    family: str
    roles: tuple[tuple[str, tuple[str, ...], tuple[KernelOption, ...]], ...]   # (role, facts, options)
    def options(self, role: str, **facts: object) -> tuple[KernelOption, ...]   # matching, in order
    def select(self, role: str, available: Collection[str] | None = None, **facts: object) -> str
    def __getitem__(self, role: str) -> str          # select(role) for a role without facts
    def names(self) -> dict[str, str]                # every fact-free role -> selected name

@dataclass(frozen=True, slots=True)
class CacheFormat:
    main_kv: str                 # "fp4" | "fp8"
    index_kv: str                # "fp4" | "fp8"
    def index_cache_bytes(self, head_dim: int) -> int

@dataclass(frozen=True, slots=True)
class Profile:
    platform: PlatformFacts
    family: str
    precision: Precision
    kernels: KernelSet
    cache: CacheFormat

def load_kernel_table(path: str | os.PathLike[str] | None = None) -> KernelTable   # None = kernels.toml beside this file, cached
def platform_facts(name: str, table: KernelTable | None = None) -> PlatformFacts   # unknown name: ValueError "Unsupported platform ..."
def resolve_precision(platform: PlatformFacts, family: str, checkpoint: Mapping[str, Any] | None = None,
                      *, expert_dtype: str | None = None) -> Precision
def resolve_kernels(platform: PlatformFacts, family: str, precision: Precision | None,
                    table: KernelTable | None = None) -> KernelSet   # precision=None only if no option names a Precision key
def resolve_cache(platform: PlatformFacts, family: str, checkpoint: Mapping[str, Any] | None,
                  precision: Precision) -> CacheFormat
def build_profile(platform: str, family: str = NATIVE_FAMILY, checkpoint: Mapping[str, Any] | None = None,
                  *, expert_dtype: str | None = None, table: KernelTable | None = None) -> Profile

class Platform:
    profile: Profile                                  # replaces precision_profile
    def resolve_checkpoint(self, checkpoint: dict[str, Any]) -> Profile
    gemm_sf_type                                      # fp8_sf_type if profile.precision.packed_scales else torch.float32
```

`KernelTable` is an internal frozen dataclass: `capabilities`, `platforms` (name → `PlatformFacts`), and `families`
(each family has `utilities` and `roles`; each role has `facts` and `options`). Readers outside
platform.py use only the functions above. `resolve_precision` and `resolve_cache` accept only
`NATIVE_FAMILY`. Port families get a `ValueError` saying their precision is owned by their port
(`docs/reports/ortho.md` §impossible). Checkpoint refusals keep the SM90-round message text. When the
cause is a missing capability they raise `MissingCapability` and prefix the text with
`"<platform> lacks capability '<cap>': "`.

Serving side (`superinfer/kernels/`, no deepinfer import):

```python
# superinfer/kernels/table.py
TABLE_PATH: Path          # importlib.util.find_spec("deepinfer") location / "kernels.toml"; never imports deepinfer
@dataclass(frozen=True, slots=True)
class ProbeRow: family: str; key: str; module: str; symbol: str; architectures: tuple[int, ...]
                source: str; computes: str; status: str; fallback: str
def probe_rows(path: Path = TABLE_PATH) -> tuple[ProbeRow, ...]
def docs_sections(path: Path = TABLE_PATH) -> dict[str, dict[str, str]]
# superinfer/kernels/probe.py   — _KERNELS deleted; probe() iterates probe_rows(); KernelProbe/ProbeStatus unchanged
# superinfer/kernels/render.py  — render(markdown: str) -> str; `python -m superinfer.kernels.render [--check]`
```

`docs/kernels.md` keeps its prose. Each family table, header included, sits between
`<!-- kernels:<family> -->` and `<!-- /kernels:<family> -->` and is produced by the renderer.

## 5. Migration order

| Step | Group | Lands | Main stays green because |
|---|---|---|---|
| 0 | lead | this file, `deepinfer/kernels.toml` (roles), briefs | data + docs only |
| 1 | ORT-A | §4 types and functions, `Platform.profile` **beside** the old `PrecisionProfile`; parity test old == new on every input; axis tests | nothing reads the new API yet |
| 1 | ORT-B | `[[probe]]` + `[docs.*]` + GLM/Kimi roles in the table; probe and renderer read it; 3 drift tests; row 57 | probe output unchanged except the one added row |
| 2 | ORT-C | 13 consumers + `h200.py` on `profile.*`; delete `PrecisionProfile`, `resolve_precision_profile`, `precision_profile`, the parity test; rewrite `tests/server/sm90` injection with unchanged expected values | the parity test from step 1 is green on the commit before the deletion |

Done (merges of `ort-a`, `ort-b`, `ort-c`). `PrecisionProfile` coexisted with the new types only between step 1 and
step 2. The old names no longer exist: `grep -rn "precision_profile\|PrecisionProfile" deepinfer superinfer tests` is empty.

## 6. Proof obligations

- Axis tests (`tests/server/ortho/test_axes.py`), each changes one input and asserts the other two outputs are equal:
  precision — expert flag fp8→bf16 and checkpoint scales ue8m0/32→fp32/128 on sm90 (KernelSet ==, CacheFormat ==);
  kernels — the table with `sm100` removed from `fused_norm_rope_attn_rope_cast` (Precision ==, CacheFormat ==);
  cache — `use_fp4_sparse_kv` True→False on sm100 (Precision ==, KernelSet ==).
- Construction failure: a table without any sm90 `attention` option raises `MissingCapability`
  naming `attention`; sm90 + Engram/FP4-expert flag names `fp4_mma`.
- Drift (`tests/server/kernels/test_table.py`): (1) every `deep_gemm.<x>` / `from deep_gemm|flash_mla import <x>`
  in `deepinfer/`, plus every role and kernel literal that code compares against a `KernelSet`, is in the
  table; (2) `probe()` rows == `[[probe]]` rows == `docs/kernels.md` rows, in order; (3) `render(docs) == docs`.
- Pins: `tests/server/sm90` expected values unchanged (94 with CPU torch, 28 without); probe rows 57
  (56 + `deep_gemm.tf32_hc_prenorm_gemm`, found by drift test 1).
