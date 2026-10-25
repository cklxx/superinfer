"""The Mirage adapter (CR-MPKRT-2): the copied mirage-project/mirage runtime behind `superinfer.mpk.port`.

Everything Mirage-specific lives in this package: the copied runtime (`runtime/`, see NOTICE), the plan wiring
(`wire.py`), the bound runtime (`bind.py`) and the qwen3 engine backend (`qwen3.py`). It exports only `BINDER`.
Deleting this directory leaves superinfer importable and the portable tests green.
Importing this package imports neither torch nor the copied runtime.
"""

from superinfer.mpk.adapters.mirage.bind import MirageBinder

BINDER = MirageBinder()
