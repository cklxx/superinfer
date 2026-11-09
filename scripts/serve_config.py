# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Render tools/sweep/plan.json's serving config for the launcher's own server.

The sweep builds its server from the same plan (`resolve_serving` in
tools/sweep/run_plan.py: the `serve` dict, the `serving.env` map, and a
superinfer-only PYTHONPATH symlink dir). The launcher must serve the same
configuration, or the sweep, the replay and the suite measure something other
than the session's declared recipe.

This script writes two files and creates the shim:

- ``serve.argv``: one argument per line, ready for ``vllm serve``.
- ``serve.env``: ``export KEY=value`` lines derived from ``serving.env``.
- ``<shim_dir>/superinfer``: a symlink to ``<repo>/superinfer``. Without it the
  ``needs_superinfer`` flags silently resolve off.

Only ``serving.env`` entries that name a source in ``serving._source`` are
exported; the rest are defaults the plan records but does not set. Ambient
``VLLM_*``/``SUPERINFER_*`` variables are not read, matching the sweep.

Usage:
    serve_config.py PLAN SHIM_DIR PORT REPO OUT_DIR
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path


def model_revision(repo: str) -> str | None:
    """Read model.revision from superinfer/pins.yaml, as run_plan does."""
    pins = Path(repo) / "superinfer/pins.yaml"
    if not pins.is_file():
        return None
    in_model = False
    for line in pins.read_text().splitlines():
        if line and not line[0].isspace():
            in_model = line.startswith("model:")
        elif in_model:
            stripped = line.strip()
            if stripped.startswith("revision:"):
                return stripped.split(":", 1)[1].split("#", 1)[0].strip()
    return None


def serve_argv(plan: dict, port: str, revision: str | None) -> list[str]:
    """Render the plan's serve dict to vllm serve CLI arguments."""
    serve = dict(plan.get("serve") or {})
    model = serve.pop("model", "")
    served = serve.pop("served_model_name", None)
    args = [str(model)] if model else []
    if served:
        args += ["--served-model-name", str(served)]
    revision = serve.pop("revision", None) or revision
    if revision:
        args += ["--revision", str(revision)]
    for key in sorted(serve):
        if key.startswith("_") or key == "port":
            continue
        value = serve[key]
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif isinstance(value, (dict, list)):
            args += [flag, json.dumps(value, separators=(",", ":"))]
        elif value is not None:
            args += [flag, str(value)]
    return args + ["--port", str(port)]


def serve_env(plan: dict, shim_dir: str) -> tuple[dict[str, str], list[str]]:
    """The env map the sweep would build: sourced entries plus its own defaults."""
    serving = plan.get("serving") or {}
    declared = serving.get("env") or {}
    sources = serving.get("_source") or {}
    env: dict[str, str] = {}
    defaults: list[str] = []
    for key in sorted(declared):
        if str(sources.get(key) or "").strip():
            env[key] = str(declared[key])
        else:
            defaults.append(key)
    env["PYTHONUNBUFFERED"] = "1"
    if serving.get("mode", "overlay") == "overlay":
        env["PYTHONPATH"] = shim_dir
    return env, defaults


def make_shim(shim_dir: str, repo: str) -> None:
    """Create the superinfer-only import dir run_plan also uses."""
    os.makedirs(shim_dir, exist_ok=True)
    link = os.path.join(shim_dir, "superinfer")
    target = os.path.join(repo, "superinfer")
    if os.path.islink(link) or os.path.exists(link):
        os.unlink(link)
    os.symlink(target, link)


def main() -> int:
    plan_path, shim_dir, port, repo, out_dir = sys.argv[1:6]
    with open(plan_path) as handle:
        plan = json.load(handle)
    args = serve_argv(plan, port, model_revision(repo))
    env, defaults = serve_env(plan, shim_dir)
    with open(os.path.join(out_dir, "serve.argv"), "w") as handle:
        handle.write("\n".join(args) + "\n")
    with open(os.path.join(out_dir, "serve.env"), "w") as handle:
        for key in sorted(env):
            handle.write(f"export {key}={shlex.quote(env[key])}\n")
    make_shim(shim_dir, repo)
    speculative = str((plan.get("serve") or {}).get("speculative_config", ""))
    print(
        f"SERVE-CONFIG: args={len(args)} env={len(env)} "
        f"defaults={len(defaults)} pythonpath={shim_dir} "
        f"standard_rejection={'standard' in speculative} "
        f"mode={(plan.get('serving') or {}).get('mode', 'overlay')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
