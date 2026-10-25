# KG-SEL: K5 selection and fact-producer drift

Implemented in `tests/server/kernels/test_selection.py`; no production files or
public interfaces changed. All four test function names are unique across `tests/`.

## Coverage

- TOML-generated cases cover all 22 conditional option rows across every family:
  17 DeepSeek-V4.1 rows and five GLM-5.3 rows. Kimi-K3 currently has no `when` rows.
  Every listed platform and every Cartesian combination of accepted values runs:
  36 matching cases and 52 cases that flip one condition at a time.
- Both static `Precision` conditions and dynamic call facts go through the real
  `resolve_kernels` / `KernelSet.options` / `KernelSet.select` implementations.
  Each negative first establishes the matching case. Resolution is scoped to the
  target role, so failure of an unrelated role cannot satisfy a negative test.
- Availability excludes preceding alternatives when necessary to reach a fallback;
  the identical availability set is used after flipping a condition. Required build
  capabilities are supplied explicitly. Option identity is checked in addition to
  the kernel name, including the duplicate Ascend paged-index kernel names.
  Boolean negatives flip the accepted value; other negatives use a value outside
  the role's condition lists. Synthetic precision exercises equality filtering,
  not checkpoint/deployment validity.
- The native drift test parses all Python sources under `deepinfer/` and
  `superinfer/`, collecting literal `.select("role", fact=...)` producers. Every
  declared native fact needs a producer, and every producer keyword must be
  declared. The `available` API argument is excluded; unresolved `**kwargs` at a
  literal role call fail the audit rather than count as evidence.
- Both port families run their real `profile_for` path with EP disabled and enabled.
  A recorder delegates valid calls to the real `KernelSet.options`, checks passed
  keywords, and reports missing producers by family, role, and fact. These four
  port cases plus the native drift case bring the total to 93.

## Validation

Commands ran from the worktree root. Both environments passed without skips in the
new file. The warning is the existing Starlette/AnyIO deprecation.

```text
.venv/bin/python -m pytest -q -p no:cacheprovider tests/server/kernels/test_selection.py
93 passed, 1 warning in 0.69s

PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -p no:cacheprovider tests/server/kernels/test_selection.py
93 passed, 1 warning in 0.72s

.venv/bin/python scripts/check_test_uniqueness.py --worker KG-SEL -v
kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 28 numerics test functions; 0 errors

scripts/gate.sh > /tmp/kg-sel-gate.log 2>&1
1254 passed, 224 skipped, 1 warning in 42.25s

git diff --check
(no output; exit 0)
```

An additional AST scan of every Python file under `tests/` checked the four new
function names: `4 KG-SEL test names unique across tests/`.

The final CUDA-environment run also verified that the entire test process imported
zero torch modules:

```bash
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
import sys
import pytest
result = pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/server/kernels/test_selection.py'])
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
print('torch modules imported: 0')
raise SystemExit(result)
PY
```

Last lines: `93 passed, 1 warning in 0.68s` and `torch modules imported: 0`.

## Mutation evidence

Three separate subprocesses invoked the committed test functions against temporary
TOML copies loaded with `load_kernel_table(path)`. The expected cases still came
from the unchanged repository table. Every mutation loaded successfully and then
failed an assertion, so these are test failures rather than TOML/schema errors.
The temporary directories were removed even on failure; no mutation touched the
repository table or is included in the commit.

Executed command:

```bash
.venv/bin/python - <<'PY'
import runpy
import subprocess
import sys

program = r'''
import runpy
import tempfile
from pathlib import Path
import pytest
from deepinfer.platform import load_kernel_table
suite = runpy.run_path('tests/server/kernels/test_selection.py')
source = Path('deepinfer/kernels.toml').read_text()
mode = MODE
if mode == 'selection':
    before = 'when = { index_dtype = ["fp4"], candidates = [true] }'
    after = 'when = { index_dtype = ["fp4"], page_size = [true] }'
elif mode == 'native-drift':
    before, after = 'within_nvl', 'within_nvl_typo'
else:
    before, after = 'expert_parallel', 'expert_parallel_typo'
assert before in source
with tempfile.TemporaryDirectory(prefix='kg-sel-mutation-') as directory:
    path = Path(directory) / 'kernels.toml'
    path.write_text(source.replace(before, after))
    table = load_kernel_table(path)
    print(f'{mode}: loaded renamed fact from temporary table', flush=True)
    if mode == 'selection':
        case = next(case for case in suite['_CASES']
                    if case.family == 'deepseek_v4_1' and case.role == 'decode_index'
                    and case.index == 0 and case.platform == 'sm100')
        suite['test_k5_when_satisfied_selects_each_option'](table, case)
    elif mode == 'native-drift':
        suite['test_k5_native_fact_declarations_match_producers'](table)
    else:
        with pytest.MonkeyPatch.context() as patch:
            suite['test_k5_port_fact_declarations_match_producers'](table, 'glm_5_3', False, patch)
'''
for mode in ('selection', 'native-drift', 'port-drift'):
    result = subprocess.run([sys.executable, '-c', program.replace('MODE', repr(mode))], text=True, capture_output=True)
    print(result.stdout, end='')
    print(result.stderr, end='')
    print(f'{mode}: exit {result.returncode} (expected 1)')
    assert result.returncode == 1 and 'AssertionError:' in result.stderr
PY
```

Failure excerpts (each subprocess exited 1; the checking driver exited 0):

```text
selection: loaded renamed fact from temporary table
AssertionError: deepseek_v4_1/decode_index/0:fp8_fp4_paged_sparse_mqa_logits/sm100/index_dtype='fp4',candidates=True: expected KernelOption(kernel='fp8_fp4_paged_sparse_mqa_logits', probe='deep_gemm.fp8_fp4_paged_sparse_mqa_logits', when=(('candidates', (True,)),)); got (KernelOption(kernel='torch_candidate_mqa_logits', probe=None, when=()),)
selection: exit 1 (expected 1)

native-drift: loaded renamed fact from temporary table
AssertionError: deepinfer/model_executor/models/v4_modules/mlp.py:188: deepseek_v4_1/moe: undeclared producer fact 'within_nvl'
deepseek_v4_1/moe: fact 'within_nvl_typo' has no .select producer
native-drift: exit 1 (expected 1)

port-drift: loaded renamed fact from temporary table
AssertionError: glm_5_3/moe.triton_cutlass_fp8: fact 'expert_parallel_typo' has no profile_for producer
glm_5_3/moe.flashinfer_cutlass_fp8: fact 'expert_parallel_typo' has no profile_for producer
glm_5_3/moe.ep_dispatch: fact 'expert_parallel_typo' has no profile_for producer
port-drift: exit 1 (expected 1)
```

The native mutation demonstrates both drift directions at once: an undeclared
keyword still supplied by code, and a declared fact with no producer.

## Limits and integration

No outside-path defects or merge-time interface/map declarations are required.
These are CPU-only selection and producer-contract checks, including when run in
the CUDA venv. They do not execute kernels or verify device numerics, performance,
package availability, or actual SM90/SM100/Ascend execution. Native AST evidence
checks literal role calls and keyword names, not whether the computed values are
semantically correct or whether a call is reached at runtime.
