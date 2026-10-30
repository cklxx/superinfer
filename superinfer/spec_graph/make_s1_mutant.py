# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install one next-step-preparation mutant into an installed post_forward.py.

positions: the preparation skips prepare_pos_seq_lens (stale positions).
blocks: prepared_step ignores the scheduler's block changes (new blocks,
blocks to zero, copy-on-write); V4.1 sends new blocks with zeroing.
Both must fail the in-process A/B. Usage: make_s1_mutant.py POST_FORWARD KIND
"""

import sys

import regex as re


def main() -> None:
    path, kind = sys.argv[1], sys.argv[2]
    with open(path) as f:
        src = f.read()
    if kind == "positions":
        new, n = re.subn(
            r"\n        prepare_pos_seq_lens\(\n(?:            .*\n)+        \)\n",
            "\n",
            src,
        )
    elif kind == "blocks":
        new, n = re.subn(
            r'"blocks",\n\s+any\(ids is not None.*\n.*new_block_ids_to_zero\n'
            r".*kv_cache_block_copies,",
            '"blocks",\n                False,',
            src,
        )
    else:
        raise SystemExit(f"unknown mutant {kind}")
    if n != 1:
        raise SystemExit(f"mutant {kind}: {n} sites")
    with open(path, "w") as f:
        f.write(new)
    print(f"MUTANT INSTALLED: {kind}")


if __name__ == "__main__":
    main()
