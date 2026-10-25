"""The four symbols the `triton_indexer` and `triton_fused_small` build capabilities look for.

Without Triton both packages import and define none of them; with Triton (here a stub injected into
`sys.modules`) all four are defined. Each case runs in a fresh interpreter so the stub never leaks.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SYMBOLS = {
    "superinfer.kernels.indexer": ("triton_candidate_mqa_logits", "triton_paged_mqa_logits"),
    "superinfer.kernels.fused": ("norm_rope_cast", "topk_remap"),
}

STUB = '''
import importlib.abc, importlib.machinery, sys, types

class Any:
    def __init__(self, *args, **kwargs): pass
    def __call__(self, *args, **kwargs):
        return args[0] if len(args) == 1 and callable(args[0]) and not kwargs else Any()
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return Any()
    def __getitem__(self, key): return Any()
    def __mro_entries__(self, bases): return (object,)

class Module(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return Any()

class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name == "triton" or name.startswith("triton."):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec): return Module(spec.name)
    def exec_module(self, module): module.__path__ = []

sys.meta_path.insert(0, Finder())
'''

PROBE = '''
import importlib, json
print(json.dumps({name: [s for s in symbols if hasattr(importlib.import_module(name), s)]
                  for name, symbols in %r.items()}))
'''


BLOCK = '''
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name == "triton" or name.startswith("triton."):
            raise ImportError("triton blocked for this case")
        return None
sys.meta_path.insert(0, Block())
'''


def exported(stub: bool) -> dict:
    # neither case depends on what the venv happens to contain
    code = (BLOCK if not stub else STUB)
    code += "import importlib.util\n"
    result = subprocess.run([sys.executable, "-c", code + PROBE % (SYMBOLS,)], cwd=ROOT, text=True,
                            capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


CAPS = """
import dataclasses, json
from deepinfer import platform as P
facts = P.PlatformFacts(name="sm90", capabilities=frozenset({"cuda_runtime", "sm90"}), vocabulary=None)
caps = P.detect_capabilities(facts)
print(json.dumps(sorted(c for c in caps if c in {"triton_indexer", "triton_fused_small"})))
"""


def capabilities_under(stub: bool) -> list[str]:
    code = (BLOCK if not stub else STUB) + CAPS
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_the_device_capabilities_need_triton_and_the_pure_topk_does_not():
    # measured, not assumed: without triton only the pure-python top-k exists, so the capability gate stays shut
    without = exported(stub=False)
    assert without["superinfer.kernels.indexer"] == []
    assert without["superinfer.kernels.fused"] == ["topk_remap"]
    assert capabilities_under(stub=False) == []


def test_with_triton_packages_export_all_four_kernel_symbols():
    assert exported(stub=True) == {name: list(symbols) for name, symbols in SYMBOLS.items()}
    assert capabilities_under(stub=True) == ["triton_fused_small", "triton_indexer"]
