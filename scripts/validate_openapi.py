#!/usr/bin/env python3
"""Structural check of docs/openapi.yaml with the repo's existing deps (PyYAML, jsonschema).

Checks: `openapi` is 3.x; every `$ref` resolves; every schema (components and inline) passes
Draft 2020-12 `check_schema` after its refs are inlined; every operation has `responses`; every
requestBody and response content entry has a schema. Prints `openapi: OK (<n> paths, <m> schemas)`
or one line per failure; exits 0 only on OK.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

SPEC_PATH = Path(__file__).resolve().parents[1] / "docs" / "openapi.yaml"
METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}


def resolve(spec: dict, ref: str):
    if not ref.startswith("#/"):
        raise KeyError(f"non-local $ref {ref!r}")
    node = spec
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"unresolved $ref {ref!r}")
        node = node[part]
    return node


def refs(node, where: str):
    if isinstance(node, dict):
        if isinstance(node.get("$ref"), str):
            yield where, node["$ref"]
        for key, value in node.items():
            yield from refs(value, f"{where}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from refs(value, f"{where}/{i}")


def inline(spec: dict, node, seen: tuple = ()):
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"]
            if ref in seen:
                raise ValueError(f"recursive $ref {ref!r}")
            target = inline(spec, resolve(spec, ref), seen + (ref,))
            rest = {k: inline(spec, v, seen) for k, v in node.items() if k != "$ref"}
            return {**target, **rest} if rest else target
        return {k: inline(spec, v, seen) for k, v in node.items()}
    if isinstance(node, list):
        return [inline(spec, v, seen) for v in node]
    return node


def deref(spec: dict, node):
    while isinstance(node, dict) and "$ref" in node:
        node = resolve(spec, node["$ref"])
    return node


def schemas(spec: dict):
    """(location, schema) for every component schema and every inline schema of the paths."""
    for name, schema in spec.get("components", {}).get("schemas", {}).items():
        yield f"#/components/schemas/{name}", schema
    for kind in ("parameters", "headers"):
        for name, item in spec.get("components", {}).get(kind, {}).items():
            if "schema" in item:
                yield f"#/components/{kind}/{name}/schema", item["schema"]
    for path, ops in spec.get("paths", {}).items():
        for method, op in ops.items():
            if method not in METHODS:
                continue
            for i, param in enumerate(op.get("parameters", [])):
                param = deref(spec, param)
                if "schema" in param:
                    yield f"{method.upper()} {path} parameters[{i}]", param["schema"]


def check(spec: dict) -> list[str]:
    failures = []
    version = str(spec.get("openapi", ""))
    if not version.startswith("3."):
        failures.append(f"openapi version {version!r} is not 3.x")
    for where, ref in refs(spec, "#"):
        try:
            resolve(spec, ref)
        except KeyError as exc:
            failures.append(f"{where}: {exc.args[0]}")
    for where, schema in schemas(spec):
        try:
            Draft202012Validator.check_schema(inline(spec, schema))
        except (KeyError, ValueError) as exc:
            failures.append(f"{where}: {exc}")
        except SchemaError as exc:
            failures.append(f"{where}: invalid schema: {exc.message}")
    for path, ops in spec.get("paths", {}).items():
        for method, op in ops.items():
            if method not in METHODS:
                continue
            name = f"{method.upper()} {path}"
            if not op.get("responses"):
                failures.append(f"{name}: no responses")
            bodies = [("requestBody", op["requestBody"])] if "requestBody" in op else []
            bodies += [(f"responses/{status}", r) for status, r in op.get("responses", {}).items()]
            for label, body in bodies:
                try:
                    body = deref(spec, body)
                except KeyError:
                    continue  # already reported as an unresolved $ref
                for media, entry in (body.get("content") or {}).items():
                    if not isinstance(entry, dict) or not entry.get("schema"):
                        failures.append(f"{name} {label} {media}: no schema")
                if label == "requestBody" and not body.get("content"):
                    failures.append(f"{name} requestBody: no content")
    return failures


def main() -> int:
    spec = yaml.safe_load(SPEC_PATH.read_text())
    failures = check(spec)
    for failure in failures:
        print(f"FAIL {failure}")
    if failures:
        print(f"openapi: {len(failures)} failures")
        return 1
    print(f"openapi: OK ({len(spec['paths'])} paths, {len(spec['components']['schemas'])} schemas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
