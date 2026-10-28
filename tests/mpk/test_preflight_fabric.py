"""preflight-node.sh's fabric row on a host whose cards are NVLinked in pairs (run 5's Czechia node): the FAIL row
carries the GPU-to-GPU topo matrix, so setup.log shows the host's fabric; the verdict line stays `PREFLIGHT-NODE four:
FAIL`, which node-run.sh's setup verdict extends with the failing rows' names (fabric among them)."""

from __future__ import annotations

from tests.mpk.test_launch import _stubs, node


def test_a_pairs_only_fabric_fails_with_its_matrix_in_the_verdict(tmp_path):
    env = _stubs(tmp_path, gpus=4)
    pairs = [["X", "NV18", "SYS", "SYS"], ["NV18", "X", "SYS", "SYS"], ["SYS", "SYS", "X", "NV18"],
             ["SYS", "SYS", "NV18", "X"]]
    topo = "\n".join(f"GPU{i}\t" + "\t".join(row) + "\t0-95\t0" for i, row in enumerate(pairs))
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.write_text(f'#!/bin/bash\n[ "$1" = topo ] && {{ printf "%s\\n" "{topo}"; exit 0; }}\n'
                   'for i in $(seq 4); do echo "9.0, 143771"; done\n')
    done = node("four", env)
    matrix = ("GPU0 X NV18 SYS SYS | GPU1 NV18 X SYS SYS | GPU2 SYS SYS X NV18 | GPU3 SYS SYS NV18 X")
    assert f"FAIL fabric: 4 GPU rows, 8 peer links not NVLink: {matrix} — wrong instance, destroy it" in done.stdout
    assert done.stdout.splitlines()[-1] == "PREFLIGHT-NODE four: FAIL"
