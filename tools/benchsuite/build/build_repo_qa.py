# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build long-context repo-qa tasks from this repository at a pinned commit.

Each task is a haystack of real Apache-2.0 source files with one needle
definition and one similar-looking distractor definition. The answer is
extracted by AST from the needle, so scoring is exact and needs no judge.
Source files containing a DeepSeek special token (``<｜...｜>``) are never used as
filler, because hosted tokenizers encode them as control tokens or reject them.

    .venv/bin/python tools/benchsuite/build/build_repo_qa.py

Requires `tokenizers` and the DeepSeek-V4.1-Flash tokenizer JSON (override the
path with BENCHSUITE_TOKENIZER or --tokenizer).
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import regex as re
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "tools/benchsuite/data"
MANIFEST = "repo-qa.manifest.json"
CLOSED_FILE = "repo-qa-closed.jsonl.gz"

PINNED_REVISION = "bfcdbe3a76bcff129acc1a9d96f329278b5a59de"
SOURCE_REPO = "cklxx/superinfer"
DEFAULT_TOKENIZER = (
    Path.home() / "superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json"
)
BUCKETS = (("1k", 1000), ("10k", 10000), ("100k", 100000))
BUCKET_FILES = {bucket: f"repo-qa-{bucket}.jsonl.gz" for bucket, _ in BUCKETS}
DEPTHS = ("start", "middle", "end")
TASKS_PER_BUCKET = 30
KINDS = ("base", "constant", "default", "param_count")
SPECIAL_TOKEN_RE = re.compile(r"<｜[^｜>]{1,40}｜>")

INTRO = (
    "You are given a codebase excerpt. Each file is preceded by a line "
    '"### FILE: <path>".\n\n'
)


# ---------------------------------------------------------------- repository
@dataclass
class FileInfo:
    path: str
    content: str
    tokens: int
    tree: ast.Module
    function_names: set[str] = field(default_factory=set)
    class_names: set[str] = field(default_factory=set)
    constant_names: set[str] = field(default_factory=set)


@dataclass(eq=False)
class Function:
    file: FileInfo
    node: ast.FunctionDef | ast.AsyncFunctionDef
    name: str
    count: int
    params: set[str]
    default_nodes: dict[str, ast.AST]


@dataclass(eq=False)
class Class:
    file: FileInfo
    node: ast.ClassDef
    name: str
    bases: list[str]


@dataclass(eq=False)
class Constant:
    file: FileInfo
    node: ast.Assign
    name: str
    value: object


@dataclass
class Catalog:
    files: list[FileInfo]
    functions: list[Function]
    classes: list[Class]
    constants: list[Constant]
    function_defs: dict[str, list[Function]]
    class_defs: dict[str, list[Class]]
    constant_defs: dict[str, list[Constant]]
    defaults_by_param: dict[str, list[tuple[Function, object]]]


@dataclass
class Fact:
    kind: str
    entity: str
    param: str | None
    question: str
    needle: FileInfo
    answer: object
    distractor_file: FileInfo
    distractor_node: ast.AST
    distractor_value: object
    key: str


def _git(*args: str, stdin: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, input=stdin, capture_output=True, check=False
    )
    if proc.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.decode()[:400]}")
    return proc.stdout


def _constant_value(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(
        node.value, (str, int, float, bool, type(None))
    ):
        return node.value
    return None


def _base_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts = []
        current: ast.AST = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            return ".".join(reversed(parts))
    return None


def _positional_count(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    params = [arg.arg for arg in node.args.posonlyargs + node.args.args]
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    return len(params)


def read_repository(revision: str, tokenizer: Tokenizer) -> dict[str, str]:
    listing = _git("ls-tree", "-r", "-l", revision, "--", "vllm/").decode()
    blobs = []
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        _mode, kind, sha, _size = meta.split()
        if kind != "blob" or not path.endswith(".py") or "/third_party/" in path:
            continue
        blobs.append((path, sha))
    blobs.sort()

    request = "".join(f"{sha}\n" for _, sha in blobs).encode()
    payload = _git("cat-file", "--batch", stdin=request)
    contents: dict[str, str] = {}
    offset = 0
    for path, _sha in blobs:
        newline = payload.index(b"\n", offset)
        header = payload[offset:newline].decode().split()
        offset = newline + 1
        if len(header) != 3 or header[1] != "blob":
            raise RuntimeError(f"unexpected cat-file header for {path}: {header}")
        size = int(header[2])
        contents[path] = payload[offset : offset + size].decode(
            "utf-8", errors="ignore"
        )
        offset += size + 1
    return {
        path: text
        for path, text in contents.items()
        if "SPDX-License-Identifier: Apache-2.0" in text[:400]
    }


def build_catalog(revision: str, tokenizer: Tokenizer) -> Catalog:
    contents = read_repository(revision, tokenizer)
    files: list[FileInfo] = []
    functions: list[Function] = []
    classes: list[Class] = []
    constants: list[Constant] = []
    for path, content in sorted(contents.items()):
        try:
            tree = ast.parse(content)
        except SyntaxError:
            continue
        info = FileInfo(path, content, len(tokenizer.encode(content).ids), tree)
        files.append(info)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                targets = node.targets
                if (
                    len(targets) == 1
                    and isinstance(targets[0], ast.Name)
                    and not targets[0].id.startswith("__")
                ):
                    value = _constant_value(node.value)
                    if value is not None:
                        constant = Constant(info, node, targets[0].id, value)
                        constants.append(constant)
                        info.constant_names.add(constant.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults = [None] * (len(node.args.args) - len(node.args.defaults))
                defaults += list(node.args.defaults)
                default_nodes = {
                    arg.arg: default
                    for arg, default in zip(node.args.args, defaults)
                    if default is not None and _constant_value(default) is not None
                }
                function = Function(
                    info,
                    node,
                    node.name,
                    _positional_count(node),
                    {arg.arg for arg in node.args.posonlyargs + node.args.args},
                    default_nodes,
                )
                functions.append(function)
                info.function_names.add(function.name)
            elif isinstance(node, ast.ClassDef):
                bases = [name for base in node.bases if (name := _base_name(base))]
                if bases:
                    cls = Class(info, node, node.name, bases)
                    classes.append(cls)
                    info.class_names.add(cls.name)

    function_defs: dict[str, list[Function]] = defaultdict(list)
    class_defs: dict[str, list[Class]] = defaultdict(list)
    constant_defs: dict[str, list[Constant]] = defaultdict(list)
    defaults_by_param: dict[str, list[tuple[Function, object]]] = defaultdict(list)
    function_by_node = {id(function.node): function for function in functions}
    class_by_node = {id(cls.node): cls for cls in classes}
    for info in files:
        for node in ast.walk(info.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = function_by_node.get(id(node))
                if function is not None:
                    function_defs[node.name].append(function)
            elif isinstance(node, ast.ClassDef):
                cls = class_by_node.get(id(node))
                if cls is not None:
                    class_defs[node.name].append(cls)
    for constant in constants:
        constant_defs[constant.name].append(constant)
    for function in functions:
        for param, default in function.default_nodes.items():
            defaults_by_param[param].append((function, _constant_value(default)))
    return Catalog(
        files,
        functions,
        classes,
        constants,
        function_defs,
        class_defs,
        constant_defs,
        defaults_by_param,
    )


# ---------------------------------------------------------------- answers
def value_variants(value, kind: str) -> list[str]:
    """Accepted strings for exact-match; quoting and numeric forms only."""
    if value is None:
        raw = ["None", "null"]
    elif isinstance(value, bool):
        raw = ["True" if value else "False"]
    elif isinstance(value, float):
        raw = [repr(value)]
        if value.is_integer():
            raw.append(str(int(value)))
    elif isinstance(value, str):
        raw = [value, repr(value), f'"{value}"', f"'{value}'"]
        if kind == "base" and "." in value:
            raw.append(value.rsplit(".", 1)[-1])
    else:
        raw = [str(value)]

    variants: list[str] = []
    seen: set[str] = set()
    for item in raw:
        folded = item.strip().lower()
        if folded not in seen:
            seen.add(folded)
            variants.append(item)
    return variants


def _variants_overlap(left, right) -> bool:
    return bool(
        {item.strip().lower() for item in left}
        & {item.strip().lower() for item in right}
    )


def question_for(kind: str, entity: str, param: str | None) -> str:
    if kind == "default":
        return (
            f"What is the default value of the parameter `{param}` "
            f"in the function `{entity}`?"
        )
    if kind == "param_count":
        return (
            f"How many positional parameters does the function `{entity}` "
            "take, excluding `self` and `cls`?"
        )
    if kind == "base":
        return f"What is the name of the base class of the class `{entity}`?"
    if kind == "constant":
        return f"What is the value of the module-level constant `{entity}`?"
    raise ValueError(kind)


# ---------------------------------------------------------------- facts
def _fact_key(kind: str, entity: str, param: str | None, needle: FileInfo) -> str:
    return f"{kind}:{entity}:{param or ''}:{needle.path}"


def _pick_distractor(candidates: list, value):
    for candidate, candidate_value in candidates:
        if candidate_value != value:
            return candidate, candidate_value
    return None


def extract_facts(catalog: Catalog) -> list[Fact]:
    facts: list[Fact] = []
    seen_entities: set[tuple[str, str]] = set()

    functions_by_param: dict[str, list[Function]] = defaultdict(list)
    for function in catalog.functions:
        for param in function.params:
            functions_by_param[param].append(function)
    classes_by_prefix4: dict[str, list[Class]] = defaultdict(list)
    classes_by_suffix4: dict[str, list[Class]] = defaultdict(list)
    for cls in catalog.classes:
        if len(cls.name) >= 4:
            classes_by_prefix4[cls.name[:4]].append(cls)
            classes_by_suffix4[cls.name[-4:]].append(cls)
    constants_by_suffix4: dict[str, list[Constant]] = defaultdict(list)
    for constant in catalog.constants:
        if len(constant.name) >= 4:
            constants_by_suffix4[constant.name[-4:]].append(constant)

    for function in catalog.functions:
        if len(catalog.function_defs[function.name]) != 1:
            continue
        entity_key = ("default", function.name)
        if function.default_nodes and entity_key not in seen_entities:
            for param in sorted(function.default_nodes):
                value = _constant_value(function.default_nodes[param])
                others = [
                    (other, other_value)
                    for other, other_value in catalog.defaults_by_param[param]
                    if other is not function
                    and other.file.path != function.file.path
                    and other_value != value
                ]
                chosen = _pick_distractor(others, value)
                if chosen is None:
                    continue
                other, other_value = chosen
                fact = Fact(
                    "default",
                    function.name,
                    param,
                    question_for("default", function.name, param),
                    function.file,
                    value,
                    other.file,
                    other.node,
                    other_value,
                    _fact_key("default", function.name, param, function.file),
                )
                facts.append(fact)
                seen_entities.add(entity_key)
                break

        entity_key = ("param_count", function.name)
        if entity_key in seen_entities:
            continue
        candidates = set()
        for param in function.params:
            candidates.update(functions_by_param[param])
        others = []
        for other in sorted(candidates, key=lambda item: (item.file.path, item.name)):
            if other is function or other.name == function.name:
                continue
            if other.file.path == function.file.path:
                continue
            if function.params & other.params and other.count != function.count:
                others.append((other, other.count))
        chosen = _pick_distractor(others, function.count)
        if chosen is None:
            continue
        other, other_value = chosen
        facts.append(
            Fact(
                "param_count",
                function.name,
                None,
                question_for("param_count", function.name, None),
                function.file,
                function.count,
                other.file,
                other.node,
                other_value,
                _fact_key("param_count", function.name, None, function.file),
            )
        )
        seen_entities.add(entity_key)

    for cls in catalog.classes:
        if len(catalog.class_defs[cls.name]) != 1 or len(cls.bases) != 1:
            continue
        entity_key = ("base", cls.name)
        if entity_key in seen_entities:
            continue
        candidates = set(classes_by_prefix4[cls.name[:4]])
        candidates.update(classes_by_suffix4[cls.name[-4:]])
        others = []
        for other in sorted(candidates, key=lambda item: (item.file.path, item.name)):
            if other.name == cls.name or len(other.bases) != 1:
                continue
            if other.file.path == cls.file.path:
                continue
            if _similar_names(cls.name, other.name) and other.bases[0] != cls.bases[0]:
                others.append((other, other.bases[0]))
        chosen = _pick_distractor(others, cls.bases[0])
        if chosen is None:
            continue
        other, other_value = chosen
        facts.append(
            Fact(
                "base",
                cls.name,
                None,
                question_for("base", cls.name, None),
                cls.file,
                cls.bases[0],
                other.file,
                other.node,
                other_value,
                _fact_key("base", cls.name, None, cls.file),
            )
        )
        seen_entities.add(entity_key)

    for constant in catalog.constants:
        if len(catalog.constant_defs[constant.name]) != 1:
            continue
        entity_key = ("constant", constant.name)
        if entity_key in seen_entities or len(constant.name) < 4:
            continue
        suffix = constant.name[-4:]
        others = [
            (other, other.value)
            for other in sorted(
                constants_by_suffix4[suffix],
                key=lambda item: (item.file.path, item.name),
            )
            if other.name != constant.name
            and other.file.path != constant.file.path
            and other.value != constant.value
        ]
        chosen = _pick_distractor(others, constant.value)
        if chosen is None:
            continue
        other, other_value = chosen
        facts.append(
            Fact(
                "constant",
                constant.name,
                None,
                question_for("constant", constant.name, None),
                constant.file,
                constant.value,
                other.file,
                other.node,
                other_value,
                _fact_key("constant", constant.name, None, constant.file),
            )
        )
        seen_entities.add(entity_key)

    scored = []
    for fact in facts:
        references = value_variants(fact.answer, fact.kind)
        wrong = value_variants(fact.distractor_value, fact.kind)
        if _variants_overlap(references, wrong):
            continue
        scored.append(fact)
    return sorted(scored, key=lambda fact: _hash(fact.key))


def _similar_names(left: str, right: str) -> bool:
    for length in range(min(len(left), len(right)), 3, -1):
        if left[:length] == right[:length] or left[-length:] == right[-length:]:
            return True
    return False


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- contexts
def _header(path: str, excerpt: bool = False) -> str:
    suffix = " (excerpt)" if excerpt else ""
    return f"### FILE: {path}{suffix}\n"


def _question_block(question: str) -> str:
    return (
        f"\nQuestion: {question}\n"
        "Reply with exactly one line in this form:\n"
        "ANSWER: <value>\n"
        "Do not include any other text.\n"
    )


def _excerpt(file: FileInfo, node: ast.AST) -> str:
    source = ast.get_source_segment(file.content, node)
    if source is None:
        raise RuntimeError(f"no source segment for {file.path}")
    return source


def _defines(file: FileInfo, kind: str, entity: str) -> bool:
    if kind == "base":
        return entity in file.class_names
    if kind == "constant":
        return entity in file.constant_names
    return entity in file.function_names


def select_fillers(
    catalog: Catalog,
    seed: str,
    excluded: set[str],
    kind: str,
    entity: str,
    budget: int,
) -> list[FileInfo]:
    ranked = sorted(catalog.files, key=lambda file: _hash(seed + "\x1f" + file.path))
    chosen = []
    total = 0
    for file in ranked:
        if (
            file.path in excluded
            or _defines(file, kind, entity)
            or SPECIAL_TOKEN_RE.search(file.content)
        ):
            continue
        chosen.append(file)
        total += file.tokens
        if total >= budget:
            return chosen
    raise RuntimeError("not enough filler files in the repository")


@dataclass
class BuiltTask:
    row: dict
    sections: list[tuple[str, str]]


def build_task(
    fact: Fact,
    bucket: str,
    target: int,
    depth: str,
    catalog: Catalog,
    tokenizer: Tokenizer,
) -> BuiltTask | None:
    question = _question_block(fact.question)
    overhead = len(tokenizer.encode(INTRO + question).ids)

    needle_text = _header(fact.needle.path) + fact.needle.content
    if not needle_text.endswith("\n"):
        needle_text += "\n"
    needle_tokens = len(tokenizer.encode(needle_text).ids)

    whole_distractor = _header(fact.distractor_file.path) + fact.distractor_file.content
    whole_distractor_tokens = len(tokenizer.encode(whole_distractor).ids)
    excerpt_distractor = (
        _header(fact.distractor_file.path, excerpt=True)
        + _excerpt(fact.distractor_file, fact.distractor_node)
        + "\n"
    )
    excerpt_tokens = len(tokenizer.encode(excerpt_distractor).ids)
    distractor_text = excerpt_distractor
    distractor_excerpt = True
    distractor_tokens = excerpt_tokens
    if whole_distractor_tokens <= max(200, target // 8) and (
        target - overhead - needle_tokens - whole_distractor_tokens >= 100
    ):
        distractor_text = whole_distractor
        distractor_excerpt = False
        distractor_tokens = whole_distractor_tokens

    filler_target = target - overhead - needle_tokens - distractor_tokens
    if filler_target < 100:
        return None

    fillers = select_fillers(
        catalog,
        fact.key,
        {fact.needle.path, fact.distractor_file.path},
        fact.kind,
        fact.entity,
        filler_target,
    )
    filler_text = "".join(_header(file.path) + file.content for file in fillers)
    filler_ids = tokenizer.encode(filler_text).ids[:filler_target]
    if len(filler_ids) < filler_target:
        return None
    split = {"start": 0, "middle": len(filler_ids) // 2, "end": len(filler_ids)}[depth]
    left = tokenizer.decode(filler_ids[:split])
    right = tokenizer.decode(filler_ids[split:])
    separator = "" if not left or left.endswith("\n") else "\n"
    if depth == "end":
        chunk = separator + distractor_text + "\n" + needle_text
    else:
        chunk = separator + needle_text + "\n" + distractor_text
    context = left + chunk
    if right and not context.endswith("\n"):
        context += "\n"
    context += right

    prompt = INTRO + context + question
    tokens = len(tokenizer.encode(prompt).ids)

    references = value_variants(fact.answer, fact.kind)
    wrong = value_variants(fact.distractor_value, fact.kind)
    if _variants_overlap(references, wrong):
        return None

    row = {
        "id": "",
        "category": "repo-qa",
        "source": SOURCE_REPO,
        "license": "Apache-2.0",
        "source_revision": PINNED_REVISION,
        "prompt": prompt,
        "reference": references,
        "check": "any-of",
        "bucket": bucket,
        "depth": depth,
        "tokens": tokens,
        "kind": fact.kind,
        "question": fact.question,
        "entity": fact.entity,
        "param": fact.param or "",
        "needle_file": fact.needle.path,
        "distractor_file": fact.distractor_file.path,
        "distractor_excerpt": distractor_excerpt,
        "wrong_answer": fact.distractor_value,
    }
    needle_section = needle_text[:-1] if needle_text.endswith("\n") else needle_text
    distractor_section = (
        distractor_text[:-1] if distractor_text.endswith("\n") else distractor_text
    )
    sections = [
        (fact.needle.path, needle_section),
        (fact.distractor_file.path, distractor_section),
    ]
    return BuiltTask(row, sections)


# ---------------------------------------------------------------- validation
def parse_sections(prompt: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_path: str | None = None
    body: list[str] = []
    for line in prompt.splitlines():
        if line.startswith("### FILE: "):
            if current_path is not None:
                sections.append((current_path, "\n".join(body).rstrip("\n")))
            header = line[len("### FILE: ") :]
            current_path = (
                header[: -len(" (excerpt)")]
                if header.endswith(" (excerpt)")
                else header
            )
            body = []
        elif line.startswith("Question: "):
            break
        elif current_path is not None:
            body.append(line)
    if current_path is not None:
        sections.append((current_path, "\n".join(body).rstrip("\n")))
    return sections


_MISSING = object()


def extract_answer(kind: str, entity: str, param: str, source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _MISSING
    if kind in ("default", "param_count"):
        matches = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == entity
        ]
        if len(matches) != 1:
            return _MISSING
        node = matches[0]
        if kind == "param_count":
            return _positional_count(node)
        defaults = [None] * (len(node.args.args) - len(node.args.defaults))
        defaults += list(node.args.defaults)
        for arg, default in zip(node.args.args, defaults):
            if arg.arg == param and default is not None:
                return _constant_value(default)
        return _MISSING
    if kind == "base":
        matches = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == entity
        ]
        if len(matches) != 1:
            return _MISSING
        bases = [name for base in matches[0].bases if (name := _base_name(base))]
        return bases[0] if len(bases) == 1 else _MISSING
    if kind == "constant":
        matches = []
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == entity
            ):
                matches.append(node)
        if len(matches) != 1:
            return _MISSING
        return _constant_value(matches[0].value)
    raise ValueError(kind)


def _definition_count(kind: str, entity: str, source: str) -> int:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    if kind in ("default", "param_count"):
        return sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == entity
        )
    if kind == "base":
        return sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == entity
        )
    if kind == "constant":
        return sum(
            1
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == entity
        )
    raise ValueError(kind)


def validate_row(row: dict, tokenizer: Tokenizer | None = None) -> list[str]:
    errors: list[str] = []
    label = row.get("id") or "row"
    required = (
        "id",
        "category",
        "source",
        "license",
        "source_revision",
        "prompt",
        "reference",
        "check",
        "bucket",
        "depth",
        "tokens",
        "kind",
        "question",
        "entity",
        "needle_file",
        "distractor_file",
        "wrong_answer",
    )
    for field_name in required:
        if field_name not in row:
            errors.append(f"{label}: missing {field_name}")
    if errors:
        return errors
    if row["category"] != "repo-qa":
        errors.append(f"{label}: category is {row['category']!r}")
    if row["check"] != "any-of":
        errors.append(f"{label}: check is {row['check']!r}")
    if not row["reference"]:
        errors.append(f"{label}: empty reference")
    special = SPECIAL_TOKEN_RE.search(row["prompt"])
    if special is not None:
        errors.append(f"{label}: special token {special.group(0)}")
    if _variants_overlap(
        row["reference"], value_variants(row["wrong_answer"], row["kind"])
    ):
        errors.append(f"{label}: wrong entity answer is accepted")

    sections = parse_sections(row["prompt"])
    paths = [path for path, _ in sections]
    if row["needle_file"] not in paths:
        errors.append(f"{label}: needle section missing")
        return errors
    needle_source = next(body for path, body in sections if path == row["needle_file"])
    extracted = extract_answer(row["kind"], row["entity"], row["param"], needle_source)
    if extracted is _MISSING:
        errors.append(f"{label}: AST extraction failed")
    elif not _variants_overlap(
        value_variants(extracted, row["kind"]), row["reference"]
    ) or not set(
        variant.strip().lower() for variant in value_variants(extracted, row["kind"])
    ) <= set(variant.strip().lower() for variant in row["reference"]):
        errors.append(f"{label}: extracted answer does not match the reference")

    distractor_source = next(
        (body for path, body in sections if path == row["distractor_file"]), ""
    )
    if _definition_count(row["kind"], row["entity"], distractor_source):
        errors.append(f"{label}: distractor contains the asked entity")

    definitions = sum(
        _definition_count(row["kind"], row["entity"], body) for _, body in sections
    )
    if definitions != 1:
        errors.append(f"{label}: entity is defined {definitions} times in the context")

    position = paths.index(row["needle_file"])
    if row["depth"] == "start" and position != 0:
        errors.append(f"{label}: start needle is at section {position}")
    if row["depth"] == "end" and position != len(paths) - 1:
        errors.append(f"{label}: end needle is at section {position}")
    if row["depth"] == "middle" and position in (0, len(paths) - 1):
        errors.append(f"{label}: middle needle is at section {position}")

    target = dict(BUCKETS).get(row["bucket"])
    if target is None:
        errors.append(f"{label}: unknown bucket {row['bucket']!r}")
    elif not 0.85 * target <= row["tokens"] <= 1.15 * target:
        errors.append(f"{label}: {row['tokens']} tokens outside bucket {row['bucket']}")

    if tokenizer is not None:
        actual = len(tokenizer.encode(row["prompt"]).ids)
        if actual != row["tokens"]:
            errors.append(f"{label}: recorded {row['tokens']} tokens, actual {actual}")
    return errors


# ---------------------------------------------------------------- assembly
_FACT_METRICS: dict[str, tuple[int, int]] = {}


def _fact_metrics(fact: Fact, tokenizer: Tokenizer) -> tuple[int, int]:
    metrics = _FACT_METRICS.get(fact.key)
    if metrics is None:
        overhead = len(tokenizer.encode(INTRO + _question_block(fact.question)).ids)
        excerpt = (
            _header(fact.distractor_file.path, excerpt=True)
            + _excerpt(fact.distractor_file, fact.distractor_node)
            + "\n"
        )
        metrics = (overhead, len(tokenizer.encode(excerpt).ids))
        _FACT_METRICS[fact.key] = metrics
    return metrics


def select_bucket_facts(
    facts_by_kind: dict[str, list[Fact]],
    tokenizer: Tokenizer,
    bucket: str,
    target: int,
    count: int,
    used: set[str],
) -> list[Fact]:
    fitting: dict[str, list[Fact]] = {}
    for kind in KINDS:
        fitting[kind] = []
        for fact in facts_by_kind.get(kind, []):
            if fact.key in used:
                continue
            overhead, excerpt_tokens = _fact_metrics(fact, tokenizer)
            needle_tokens = fact.needle.tokens + 24
            if target - overhead - needle_tokens - excerpt_tokens >= 100:
                fitting[kind].append(fact)

    selected: list[Fact] = []
    cursor = {kind: 0 for kind in KINDS}
    while len(selected) < count:
        progressed = False
        for kind in KINDS:
            if len(selected) >= count:
                break
            if cursor[kind] >= len(fitting[kind]):
                continue
            selected.append(fitting[kind][cursor[kind]])
            cursor[kind] += 1
            progressed = True
        if not progressed:
            break
    return selected


def stats(values: list[int]) -> dict:
    return {
        "min": min(values),
        "median": round(statistics.median(values), 1),
        "max": max(values),
    }


def gzip_bytes(payload: bytes) -> bytes:
    """Deterministic gzip: mtime=0, no filename, fixed compression level."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, compresslevel=9) as handle:
        handle.write(payload)
    return buffer.getvalue()


def rows_payload(rows: list[dict]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode()


def write_gzip(path: Path, payload: bytes) -> bytes:
    compressed = gzip_bytes(payload)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(compressed)
    partial.replace(path)
    return compressed


def output_record(
    name: str, rows: list[dict], payload: bytes, compressed: bytes
) -> dict:
    return {
        "path": name,
        "tasks": len(rows),
        "uncompressed_sha256": hashlib.sha256(payload).hexdigest(),
        "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
        "uncompressed_bytes": len(payload),
        "compressed_bytes": len(compressed),
    }


def closed_prompt(question: str) -> str:
    return (
        "Answer from your knowledge of the vLLM codebase. Do not use any "
        "context.\n\n"
        f"Question: {question}\n"
        "Reply with exactly one line in this form:\n"
        "ANSWER: <value>\n"
        "Do not include any other text.\n"
    )


def make_closed_row(row: dict, tokenizer: Tokenizer) -> dict:
    closed = dict(row)
    closed["id"] = row["id"].replace("repo-qa-", "repo-qa-closed-")
    closed["prompt"] = closed_prompt(row["question"])
    closed["tokens"] = len(tokenizer.encode(closed["prompt"]).ids)
    return closed


def validate_closed_row(row: dict, tokenizer: Tokenizer | None = None) -> list[str]:
    errors: list[str] = []
    label = row.get("id") or "row"
    required = (
        "id",
        "category",
        "source",
        "license",
        "source_revision",
        "prompt",
        "reference",
        "check",
        "bucket",
        "depth",
        "tokens",
        "kind",
        "question",
        "entity",
        "needle_file",
        "distractor_file",
        "wrong_answer",
    )
    for field_name in required:
        if field_name not in row:
            errors.append(f"{label}: missing {field_name}")
    if errors:
        return errors
    if row["category"] != "repo-qa":
        errors.append(f"{label}: category is {row['category']!r}")
    if row["check"] != "any-of":
        errors.append(f"{label}: check is {row['check']!r}")
    if not row["reference"]:
        errors.append(f"{label}: empty reference")
    if _variants_overlap(
        row["reference"], value_variants(row["wrong_answer"], row["kind"])
    ):
        errors.append(f"{label}: wrong entity answer is accepted")
    if "### FILE:" in row["prompt"]:
        errors.append(f"{label}: closed-book prompt contains context")
    if "knowledge of the vLLM codebase" not in row["prompt"]:
        errors.append(f"{label}: closed-book prompt lacks the knowledge framing")
    if row["question"] not in row["prompt"]:
        errors.append(f"{label}: question missing from closed-book prompt")
    if row["bucket"] not in dict(BUCKETS):
        errors.append(f"{label}: unknown bucket {row['bucket']!r}")
    if row["depth"] not in DEPTHS:
        errors.append(f"{label}: unknown depth {row['depth']!r}")
    if tokenizer is not None:
        actual = len(tokenizer.encode(row["prompt"]).ids)
        if actual != row["tokens"]:
            errors.append(f"{label}: recorded {row['tokens']} tokens, actual {actual}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(os.environ.get("BENCHSUITE_TOKENIZER", DEFAULT_TOKENIZER)),
    )
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--tasks-per-bucket", type=int, default=TASKS_PER_BUCKET)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    tokenizer = None
    if not args.check_only:
        if not args.tokenizer.exists():
            print(f"BENCHSUITE: tokenizer not found at {args.tokenizer}")
            return 1
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    elif args.tokenizer.exists():
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.check_only:
        return check_shipped(args.out_dir, tokenizer)

    catalog = build_catalog(args.revision, tokenizer)
    facts = extract_facts(catalog)
    facts_by_kind: dict[str, list[Fact]] = defaultdict(list)
    for fact in facts:
        facts_by_kind[fact.kind].append(fact)

    rows: list[dict] = []
    used: set[str] = set()
    for bucket, target in BUCKETS:
        selected = select_bucket_facts(
            facts_by_kind,
            tokenizer,
            bucket,
            target,
            args.tasks_per_bucket,
            used,
        )
        if len(selected) != args.tasks_per_bucket:
            raise RuntimeError(
                f"only {len(selected)} facts fit bucket {bucket}; "
                f"need {args.tasks_per_bucket}"
            )
        for index, fact in enumerate(selected):
            depth = DEPTHS[index % len(DEPTHS)]
            built = build_task(fact, bucket, target, depth, catalog, tokenizer)
            if built is None:
                raise RuntimeError(f"could not build {fact.key} for {bucket}")
            built.row["id"] = f"repo-qa-{bucket}-{index:02d}"
            errors = validate_row(built.row, tokenizer)
            if errors:
                raise RuntimeError("\n".join(errors[:20]))
            rows.append(built.row)
            used.add(fact.key)
        print(f"BENCHSUITE: built {len(selected)} tasks for bucket {bucket}")

    per_bucket = {
        bucket: [row for row in rows if row["bucket"] == bucket]
        for bucket, _ in BUCKETS
    }
    closed_rows = [make_closed_row(row, tokenizer) for row in rows]
    for row in closed_rows:
        errors = validate_closed_row(row, tokenizer)
        if errors:
            raise RuntimeError("\n".join(errors[:20]))

    outputs: dict[str, dict] = {}
    for bucket, _ in BUCKETS:
        name = BUCKET_FILES[bucket]
        payload = rows_payload(per_bucket[bucket])
        compressed = write_gzip(args.out_dir / name, payload)
        outputs[name] = output_record(name, per_bucket[bucket], payload, compressed)
    closed_payload = rows_payload(closed_rows)
    closed_compressed = write_gzip(args.out_dir / CLOSED_FILE, closed_payload)
    outputs[CLOSED_FILE] = output_record(
        CLOSED_FILE, closed_rows, closed_payload, closed_compressed
    )

    manifest = {
        "schema_version": 1,
        "generator": "tools/benchsuite/build/build_repo_qa.py",
        "source": SOURCE_REPO,
        "source_revision": args.revision,
        "license": "Apache-2.0",
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "buckets": {
            bucket: {
                "target_tokens": target,
                "tasks": len(per_bucket[bucket]),
                "depths": dict(Counter(row["depth"] for row in per_bucket[bucket])),
                "kinds": dict(Counter(row["kind"] for row in per_bucket[bucket])),
                "tokens": stats([row["tokens"] for row in per_bucket[bucket]]),
            }
            for bucket, target in BUCKETS
        },
        "closed_book": {
            "tasks": len(closed_rows),
            "tokens": stats([row["tokens"] for row in closed_rows]),
            "output": CLOSED_FILE,
        },
        "outputs": outputs,
    }
    manifest_path = args.out_dir / MANIFEST
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"BENCHSUITE: repo-qa={len(rows)} closed={len(closed_rows)}")
    for name, record in sorted(outputs.items()):
        print(
            f"BENCHSUITE: {name} tasks={record['tasks']} "
            f"bytes={record['compressed_bytes']} "
            f"sha256={record['compressed_sha256'][:16]}"
        )
    return 0


def check_shipped(out_dir: Path, tokenizer: Tokenizer | None) -> int:
    manifest_path = out_dir / MANIFEST
    if not manifest_path.exists():
        print(f"BENCHSUITE: missing {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text())
    failures: list[str] = []
    total = 0
    for name, record in sorted(manifest.get("outputs", {}).items()):
        path = out_dir / name
        if not path.exists():
            failures.append(f"{name}: missing")
            continue
        compressed = path.read_bytes()
        if hashlib.sha256(compressed).hexdigest() != record["compressed_sha256"]:
            failures.append(f"{name}: compressed sha256 mismatch")
        payload = gzip.decompress(compressed)
        if hashlib.sha256(payload).hexdigest() != record["uncompressed_sha256"]:
            failures.append(f"{name}: uncompressed sha256 mismatch")
        rows = [
            json.loads(line) for line in payload.decode().splitlines() if line.strip()
        ]
        total += len(rows)
        if len(rows) != record["tasks"]:
            failures.append(f"{name}: {len(rows)} rows != manifest {record['tasks']}")
        if name == CLOSED_FILE:
            for row in rows:
                failures.extend(validate_closed_row(row, tokenizer))
                if "### FILE:" in row["prompt"]:
                    failures.append(f"{row['id']}: closed-book prompt has context")
        else:
            bucket = name[len("repo-qa-") : -len(".jsonl.gz")]
            for row in rows:
                if row["bucket"] != bucket:
                    failures.append(f"{row['id']}: bucket {row['bucket']!r} in {name}")
                failures.extend(validate_row(row, tokenizer))
    if failures:
        print("BENCHSUITE: FAILED")
        for failure in failures[:50]:
            print(f"  {failure}")
        return 1
    print(f"BENCHSUITE: OK repo-qa ({total} tasks, {len(manifest['outputs'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
