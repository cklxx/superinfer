from dataclasses import asdict
import tomllib

import pytest

from superinfer.kernels.table import ProbeRow, probe_rows


def test_kernel_table_returns_rows_from_the_selected_inventory(tmp_path):
    rows = probe_rows()
    assert rows
    assert all(isinstance(row, ProbeRow) for row in rows)
    assert all(row.family and row.key and row.module for row in rows)
    assert all(isinstance(row.architectures, tuple) for row in rows)

    path = tmp_path / "kernels.toml"
    path.write_text('''
[[probe]]
family = "example"
key = "example.decode"
module = "example_kernel"
symbol = "decode"
architectures = [90, 100]
source = "example_kernel.py:1"
computes = "decode attention"
status = "native"
fallback = "none"
''')
    row, = probe_rows(path)
    assert asdict(row) == {
        "family": "example", "key": "example.decode", "module": "example_kernel",
        "symbol": "decode", "architectures": (90, 100), "source": "example_kernel.py:1",
        "computes": "decode attention", "status": "native", "fallback": "none",
    }


def test_kernel_table_rejects_missing_or_malformed_inventory(tmp_path):
    path = tmp_path / "kernels.toml"
    with pytest.raises(FileNotFoundError):
        probe_rows(path)
    path.write_text("[[probe]\n")
    with pytest.raises(tomllib.TOMLDecodeError):
        probe_rows(path)
