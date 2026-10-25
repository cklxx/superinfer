# V4.1 MoE plan acceptance

`third_party/mirage_mpk/builders/v41_moe.py` provides `build_moe_block`,
`MoEPlan`, the builder-facing `register_moe_plan` adapter, and independent
NumPy routing/combine functions. It does not import the model builder or CUDA.

The graph includes router projection, scoring, top-k selection, expert routing
metadata, grouped gate/up projection, SwiGLU, grouped down projection,
unpermute, shared experts, and weighted combine. The vendored grouped kernel
fuses gather/scatter; unpermute is a view of its output. Each layer uses separate
input/output buffers for the consuming model builder to connect.

The checkpoint selects `sqrtsoftplus` and `noaux_tc`, including correction bias,
normalization and routed scaling. Sigmoid and softmax are also supported.
Missing `n_dense_layers` defaults to zero, matching the native V4.1 builder;
an explicit dense prefix is excluded. All dimensions and routing choices come
from configuration. Inputs are chunked into at most 16 tokens for the vendored
swapAB kernel, covering token counts 1, 8, 32 and 128.
Router outputs use aligned power-of-two partitions of at most 64 columns,
avoiding reuse of the kernel's shared output ring before its final TMA-store
wait. The checkpoint's 384 experts therefore use six column partitions.

Rows-per-expert counts depend on runtime routing. The plan exposes the histogram
buffers and capacities; `route_tokens` computes actual counts. Weight bytes
count resident, unquantized BF16 tensors and FP32 correction biases. Activation
bytes count all named non-view buffers without reuse.

## CPU acceptance

All three commands from the brief passed again on 2026-10-25 against branch
`v41-moe` at `96b2872358334de33ea37d966b028c13c4f52600`. The implementation
and tests were already present at that revision; this completion review made
no source changes. Independent reviews of the kernel bindings and CPU numerics
found no additional defects within the brief's CPU acceptance scope. The review
checked native task operand partitions, the grouped kernel's routing metadata,
16-token chunk limits, correction-bias selection and shared-output combination.
All four required token counts were also rebuilt from the current checkpoint. The
numerical suite also executes the vendored weighted-combine source on the host:

```sh
.venv/bin/python -m third_party.mirage_mpk.builders.v41_moe \
  --config tests/server/models/checkpoints/deepseek_v4_1/config.json --tokens 1 --print-plan
.venv/bin/python -m pytest -q tests/mpk/test_v41_moe.py
.venv/bin/python -m pytest -q tests/mpk/test_v41_moe_numerics.py
```

- CLI: exit 0; 40 MoE layers, 480 operations (440 tasks and 40 views),
  1,090,152,099,840 weight bytes and 7,835,680 activation bytes.
- Plan suite: 133 passed; covers configuration changes, dense/shared variants,
  DAG dependencies, byte accounting, vendored registration bindings and CLI
  configuration errors. Invalid top-level or text configurations are rejected
  before dtype inference, with an argparse error instead of an AttributeError.
- Numerical suite: 145 passed; independent random-weight routing/top-k and
  combine references, with combine absolute tolerance `1e-6`. Host-compiled
  helper checks cover scoring, top-k, permutation and clamped SwiGLU. Six
  additional cases execute the unchanged vendored weighted-combine template
  with float inputs against the independent scalar oracle at absolute tolerance
  `1e-6`. They cover shared/null shared output, multiple tokens and top-k counts,
  zero weights, offset/strided column partitions, input immutability and output
  guards. A temporary header shim removes CUDA-only includes for this host
  check; it does not validate BF16 arithmetic or device compilation.
- Registration and accumulator suites: 7 passed. Registration checks operand
  identity, views and validation before graph mutation. The accumulator test
  protects the swapAB fix for clearing eight floats into a four-float fragment
  when the batch has at most eight rows.
- Ruff lint and formatting checks pass for the builder and all four test files.

Building the checked-in configuration at each required token count also gave
the following results. Every plan contains 40 MoE layers and
1,090,152,099,840 resident weight bytes; chunking shares the layer weights.

| Tokens | Device tasks described | Zero-copy views | Activation bytes |
| --- | ---: | ---: | ---: |
| 1 | 440 | 40 | 7,835,680 |
| 8 | 440 | 40 | 61,824,160 |
| 32 | 880 | 80 | 247,050,560 |
| 128 | 3,520 | 320 | 988,202,240 |

The checkpoint configuration SHA-256 for this acceptance run is
`8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`.
Across the four test files, all 285 tests passed with no skips.
The fresh acceptance run reported 133 plan tests in 0.49s, 145 numerical tests
in 1.11s, and seven registration/accumulator tests in 0.13s. Lint and formatting
also passed. The protected `deepinfer/`, `superinfer/`, `tests/server/` and
`lab/` paths were not changed; no push or merge was performed.

Additional checks (all CPU):

```sh
.venv/bin/python -m pytest -q tests/mpk/test_v41_moe.py tests/mpk/test_v41_moe_numerics.py tests/mpk/test_v41_moe_registration.py tests/mpk/test_v41_moe_swapab.py
.venv/bin/ruff check third_party/mirage_mpk/builders/v41_moe.py tests/mpk
.venv/bin/ruff format --check third_party/mirage_mpk/builders/v41_moe.py tests/mpk
```

## Integration boundary

The adapter takes builder-owned Mirage tensors, a threadblock-graph factory,
and a custom-helper registration callback. The vendor snapshot lacks Mirage's
native extension/code generator; that callback, TMA storage and device execution
remain the consuming builder's responsibility. No CUDA compilation, GPU
execution, timing or device numerical equivalence was validated here.

The kernels support BF16 resident weights, not direct checkpoint FP4/FP8
execution. The swapAB router returns BF16 rather than native V4.1's FP32 output.
The brief's final weighted combine applies routing weights after W2, whereas
native V4.1 applies them before the activation cast and W2. Thus the float64 CPU
reference and host helper tests do not establish native finite-precision parity.
