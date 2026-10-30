# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501  (prompt text: long string literals are content)
"""The coding-agent prompt set (from branch `old` scripts/agent_prompts.py): agent turns as served traffic carries them,
a system prompt with tool schemas, multi-turn tool calls and their results (file contents, test logs, diffs,
grep hits), from a short edit request (~1.5k ids, most of it the system prompt and tool schemas) to a long
session (~15k ids).

Content is synthetic or open-licensed: the files the agent reads are CPython's Lib/ modules (PSF License), read from
the running interpreter's stdlib, so ids depend on its version; `conversations` returns each source's sha256 to
record beside the ids. Bugs, test logs, diffs and the dialogue are made up here.

    conversations() -> [(name, messages, tools, sources)]: messages and tools as the OpenAI chat API takes them
"""

import difflib
import hashlib
import json
import sysconfig
from pathlib import Path

STDLIB = Path(sysconfig.get_paths()["stdlib"])

SYSTEM = (
    "You are an autonomous coding agent working in a checkout of the CPython repository at /work/cpython. You "
    "fix bugs and make the changes the user asks for by reading code, running commands and editing files with the "
    "tools provided.\n\n"
    "Guidelines:\n"
    "- Read the relevant code before changing it. Prefer small, focused edits that match the surrounding style.\n"
    "- Reproduce a reported bug with a failing test or command first, then fix it, then run the tests again.\n"
    "- Do not modify tests to make them pass unless the user asks you to.\n"
    "- Paths are relative to the repository root. read_file returns lines prefixed with their line numbers; never "
    "include the prefixes in edit_file arguments.\n"
    "- When you are done, summarize what you changed and why in a few sentences."
)


def _tool(
    name: str, description: str, required: dict, optional: dict | None = None
) -> dict:
    props = {**required, **(optional or {})}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": list(required),
            },
        },
    }


_STR = lambda d: {"type": "string", "description": d}
_INT = lambda d: {"type": "integer", "description": d}
TOOLS = [
    _tool(
        "read_file",
        "Read a text file. Returns the requested lines, each prefixed with its 1-based line number.",
        {"path": _STR("Path relative to the repository root.")},
        {
            "start_line": _INT("First line to return (default 1)."),
            "end_line": _INT("Last line to return, inclusive (default: end of file)."),
        },
    ),
    _tool(
        "list_dir",
        "List the entries of a directory; directories end in '/'.",
        {"path": _STR("Directory relative to the repository root.")},
    ),
    _tool(
        "grep",
        "Search files for a regular expression. Returns matching lines as path:line:text.",
        {"pattern": _STR("Python regular expression.")},
        {
            "path": _STR("File or directory to search (default: the repository root)."),
            "include": _STR("Glob the file names must match, e.g. '*.py'."),
        },
    ),
    _tool(
        "edit_file",
        "Replace one exact occurrence of old_string in a file with new_string. Fails if old_string is "
        "missing or occurs more than once.",
        {
            "path": _STR("Path relative to the repository root."),
            "old_string": _STR("Exact text to replace."),
            "new_string": _STR("Replacement text."),
        },
    ),
    _tool(
        "write_file",
        "Create or overwrite a file with the given content.",
        {
            "path": _STR("Path relative to the repository root."),
            "content": _STR("The whole file content."),
        },
    ),
    _tool(
        "run_command",
        "Run a shell command in the repository root and return its exit code, stdout and stderr.",
        {"command": _STR("The command line, run with /bin/sh -c.")},
        {"timeout": _INT("Seconds before the command is killed (default 120).")},
    ),
]


class _Session:
    """One conversation: the messages, the stdlib sources it read (name -> sha256), and call ids."""

    def __init__(self, user: str) -> None:
        self.messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]
        self.sources: dict[str, str] = {}
        self.calls = 0

    def source(self, rel: str, bug: tuple[str, str] | None = None) -> str:
        """Lib/<rel> as the checkout has it: the stdlib file, with `bug` (old, new) applied once."""
        text = (STDLIB / rel).read_text()
        self.sources[rel] = hashlib.sha256(text.encode()).hexdigest()
        if bug:
            if text.count(bug[0]) != 1:
                raise SystemExit(
                    f"agent prompts: Lib/{rel} of this Python has {text.count(bug[0])} copies of "
                    f"{bug[0]!r}, not one"
                )
            text = text.replace(bug[0], bug[1])
        return text

    def turn(self, reasoning: str, content: str, *calls: tuple[str, dict, str]) -> None:
        """An assistant turn making `calls` (name, arguments, result), then each call's tool result."""
        ids = []
        for _ in calls:
            self.calls += 1
            ids.append(f"call_{self.calls:02d}")
        self.messages.append(
            {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": content,
                "tool_calls": [
                    {
                        "id": i,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                    for i, (name, args, _) in zip(ids, calls, strict=True)
                ],
            }
        )
        self.messages += [
            {"role": "tool", "tool_call_id": i, "content": result}
            for i, (_, _, result) in zip(ids, calls, strict=True)
        ]

    def answer(self, reasoning: str, content: str) -> None:
        self.messages.append(
            {"role": "assistant", "reasoning_content": reasoning, "content": content}
        )

    def user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})


def numbered(text: str, start: int = 1, end: int | None = None) -> str:
    """read_file's output: lines start..end of text, cat -n style."""
    lines = text.splitlines()
    end = min(end or len(lines), len(lines))
    return "\n".join(f"{n:6d}\t{lines[n - 1]}" for n in range(start, end + 1))


def line_of(text: str, needle: str) -> int:
    return next(n for n, line in enumerate(text.splitlines(), 1) if needle in line)


def grep(rel: str, text: str, needle: str) -> list[str]:
    return [
        f"Lib/{rel}:{n}:{line}"
        for n, line in enumerate(text.splitlines(), 1)
        if needle in line
    ]


def diff(rel: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(True),
            after.splitlines(True),
            f"a/Lib/{rel}",
            f"b/Lib/{rel}",
            n=3,
        )
    )


def run(command: str, code: int, out: str) -> str:
    return f"$ {command}\nexit code: {code}\n{out}"


def pytest_log(
    path: str, passed: int, failures: list[tuple[str, str]], seconds: float
) -> str:
    """A pytest run's output: `failures` are (test name, its failure section)."""
    lines = [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.12.13, pytest-8.3.4, pluggy-1.5.0",
        "rootdir: /work/cpython",
        f"collected {passed + len(failures)} items",
        "",
        f"{path} " + "." * passed + "F" * len(failures) + "    [100%]",
        "",
    ]
    if failures:
        lines += [
            "=================================== FAILURES ===================================",
            "",
        ]
        for name, body in failures:
            lines += [f"____________________ {name} ____________________", "", body, ""]
        lines.append(
            "=========================== short test summary info ============================"
        )
        lines += [f"FAILED {path}::{name}" for name, _ in failures]
        lines.append(
            f"========================= {len(failures)} failed, {passed} passed in {seconds:.2f}s "
            "========================="
        )
    else:
        lines.append(
            f"============================== {passed} passed in {seconds:.2f}s "
            "==============================="
        )
    return "\n".join(lines)


def edit_bisect() -> _Session:
    """~1.7k ids: a short edit request with the code pasted in, no tool calls yet."""
    s = _Session("")
    text = s.source("bisect.py")
    lo, hi = line_of(text, "def insort_right"), line_of(text, "def bisect_left") - 1
    s.messages[1]["content"] = (
        "Add type hints to these two functions from Lib/bisect.py. `a` is any mutable sequence, `key` is an "
        "optional callable. Keep the docstrings and the behaviour exactly as they are, and don't touch the C "
        "accelerator import at the bottom of the file.\n\n```python\n"
        + "\n".join(text.splitlines()[lo - 1 : hi]).rstrip()
        + "\n```"
    )
    return s


def edit_rename() -> _Session:
    """~1.5k ids: a rename request; the agent has grepped for the name and read the definition."""
    s = _Session(
        "Rename the helper `_compile_pattern` in Lib/fnmatch.py to `_compile_cached` everywhere it is used "
        "in Lib/. It's private, so no deprecation alias is needed."
    )
    text = s.source("fnmatch.py")
    s.turn(
        "The user wants a private helper renamed across Lib/. First find every use so the edit covers all of "
        "them.",
        "",
        (
            "grep",
            {"pattern": r"_compile_pattern", "path": "Lib", "include": "*.py"},
            "\n".join(grep("fnmatch.py", text, "_compile_pattern")),
        ),
    )
    lo = line_of(text, "@functools.lru_cache")
    s.turn(
        "Only fnmatch.py uses it. Look at the definition and the call sites before editing.",
        "",
        (
            "read_file",
            {"path": "Lib/fnmatch.py", "start_line": lo, "end_line": lo + 14},
            numbered(text, lo, lo + 14),
        ),
    )
    return s


def fnmatch_bug() -> _Session:
    """~2.5k ids: a bug report, a failing run, the module read."""
    bug = (
        "    return match(name) is not None",
        "    return match(name.lower()) is not None",
    )
    s = _Session(
        "fnmatchcase() has started folding case on Linux: `fnmatch.fnmatchcase('README.TXT', '*.txt')` "
        "returns True after the last merge, but the whole point of fnmatchcase is that it never "
        "normalizes case. Can you find and fix it?"
    )
    text = s.source("fnmatch.py", bug)
    fail = (
        '    def test_fnmatchcase(self):\n        check = self.check_match\n>       check("README.TXT", '
        '"*.txt", False, fnmatchcase)\n\nLib/test/test_fnmatch.py:71:\n_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _\n'
        "\nself = <test.test_fnmatch.FnmatchTestCase testMethod=test_fnmatchcase>\nfilename = 'README.TXT', "
        "pattern = '*.txt', should_match = False\nfn = <function fnmatchcase at 0x7f3a5c2e1d00>\n\n    def "
        "check_match(self, filename, pattern, should_match=True, fn=fnmatch):\n        if should_match:\n"
        '            self.assertTrue(fn(filename, pattern),\n                         "expected %r to match '
        'pattern %r"\n                         % (filename, pattern))\n        else:\n>           '
        'self.assertFalse(fn(filename, pattern),\n                             "expected %r not to match '
        'pattern %r"\n                             % (filename, pattern))\nE           AssertionError: True is '
        "not false : expected 'README.TXT' not to match pattern '*.txt'\n\nLib/test/test_fnmatch.py:24: "
        "AssertionError"
    )
    s.turn(
        "Reproduce it with the module's tests first.",
        "",
        (
            "run_command",
            {"command": "./python -m pytest Lib/test/test_fnmatch.py -q"},
            run(
                "./python -m pytest Lib/test/test_fnmatch.py -q",
                1,
                pytest_log(
                    "Lib/test/test_fnmatch.py",
                    24,
                    [("FnmatchTestCase.test_fnmatchcase", fail)],
                    0.21,
                ),
            ),
        ),
    )
    end = line_of(text, "def translate") - 1
    s.turn(
        "test_fnmatchcase fails as reported. The case folding must be in fnmatchcase itself or in the compiled "
        "matcher; read the module up to translate.",
        "",
        (
            "read_file",
            {"path": "Lib/fnmatch.py", "end_line": end},
            numbered(text, 1, end),
        ),
    )
    return s


def shlex_bug() -> _Session:
    """~3.5k ids: a posix-mode escape bug in shlex, found by grep, read, and a failing test."""
    bug = (
        "nextchar in self.quotes:\n                    self.state = nextchar\n                elif self.posix and "
        "nextchar in self.escape:\n",
        "nextchar in self.quotes:\n                    self.state = nextchar\n                elif self.posix and "
        "nextchar in self.escape and self.state != 'a':\n",
    )
    s = _Session(
        "shlex.split(r'foo\\ bar\\ baz') should give ['foo bar baz'] in POSIX mode, but on main I get "
        "['foo\\\\', 'bar\\\\', 'baz'] once the word has started. Escapes at the very start of a word "
        "still work. Please fix it and add nothing to the public API."
    )
    text = s.source("shlex.py", bug)
    s.turn(
        "An escape inside a word stops working, at the start it works: the state machine's branch for state 'a' "
        "(inside a word) is the place to look. Find where escapes are handled.",
        "",
        (
            "grep",
            {"pattern": "self.escape", "path": "Lib/shlex.py"},
            "\n".join(grep("shlex.py", text, "self.escape")),
        ),
    )
    lo, hi = line_of(text, "def read_token"), line_of(text, "def sourcehook") - 1
    s.turn(
        "Several branches test self.escape. Read the whole read_token state machine.",
        "",
        (
            "read_file",
            {"path": "Lib/shlex.py", "start_line": lo, "end_line": hi},
            numbered(text, lo, hi),
        ),
    )
    fail = (
        "    def testPunctuationWithPosix(self):\n...\n    def testEscapeInWord(self):\n>       "
        "self.assertEqual(shlex.split(r'foo\\ bar\\ baz'), ['foo bar baz'])\nE       AssertionError: Lists "
        "differ: ['foo\\\\', 'bar\\\\', 'baz'] != ['foo bar baz']\nE\nE       First differing element 0:\nE       "
        "'foo\\\\'\nE       'foo bar baz'\nE\nE       First list contains 2 additional elements.\nE       First "
        "extra element 1:\nE       'bar\\\\'\n\nLib/test/test_shlex.py:188: AssertionError"
    )
    s.turn(
        "In state 'a' the escape branch carries `and self.state != 'a'`, which can never hold inside that branch, "
        "so an escape mid-word is treated as an ordinary character. Before editing, confirm with a test that "
        "exercises it.",
        "",
        (
            "run_command",
            {"command": "./python -m pytest Lib/test/test_shlex.py -q -k Escape"},
            run(
                "./python -m pytest Lib/test/test_shlex.py -q -k Escape",
                1,
                pytest_log(
                    "Lib/test/test_shlex.py",
                    3,
                    [("ShlexTest.testEscapeInWord", fail)],
                    0.08,
                ),
            ),
        ),
    )
    return s


def glob_magic() -> _Session:
    """~6k ids: two modules read, an edit, a rerun that still fails."""
    bug = ("magic_check = re.compile('([*?[])')", "magic_check = re.compile('([*?])')")
    s = _Session(
        "glob.glob('data/[ab].csv') returns ['data/[ab].csv'] only when that literal file exists, it "
        "never expands the character class. glob.has_magic('[ab]') is False too. fnmatch handles the "
        "same pattern fine, so I suspect glob's own check. Please investigate and fix."
    )
    text = s.source("glob.py", bug)
    fn = s.source("fnmatch.py")
    s.turn(
        "has_magic decides whether glob treats a pattern as literal. Read glob.py.",
        "",
        ("read_file", {"path": "Lib/glob.py"}, numbered(text)),
    )
    s.turn(
        "magic_check only matches '*' and '?': the '[' is missing, so a pattern whose only wildcard is a "
        "character class is taken as a literal path. fnmatch's translate handles '[' itself; check how it "
        "treats the bracket so glob's notion of magic agrees with it.",
        "",
        (
            "read_file",
            {"path": "Lib/fnmatch.py", "start_line": line_of(fn, "def translate")},
            numbered(fn, line_of(fn, "def translate")),
        ),
    )
    s.turn(
        "fnmatch treats '[' as the start of a class. Restore it in glob's magic_check.",
        "",
        (
            "edit_file",
            {"path": "Lib/glob.py", "old_string": bug[1], "new_string": bug[0]},
            "Edited Lib/glob.py: 1 replacement.",
        ),
    )
    fail = (
        "    def test_glob_character_class(self):\n        eq = self.assertSequencesEqual_noorder\n>       "
        "eq(self.glob('a', '[bc]'), map(self.norm, ['a/b', 'a/c']))\n\nLib/test/test_glob.py:142:\n"
        "_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _\nLib/test/test_glob.py:"
        "62: in assertSequencesEqual_noorder\n    self.assertEqual(set(l1), set(l2))\nE   AssertionError: Items "
        "in the second set but not the first:\nE   '/tmp/test_python_ab2ns/a/c'\n\n-------------------------- "
        "Captured stdout call ---------------------------\nstale __pycache__/glob.cpython-312.pyc used "
        "(mtime 1729871022 > 1729870811)"
    )
    s.turn(
        "Rerun glob's tests.",
        "",
        (
            "run_command",
            {"command": "./python -m pytest Lib/test/test_glob.py -q"},
            run(
                "./python -m pytest Lib/test/test_glob.py -q",
                1,
                pytest_log(
                    "Lib/test/test_glob.py",
                    31,
                    [("GlobTests.test_glob_character_class", fail)],
                    0.94,
                ),
            ),
        ),
    )
    return s


def textwrap_tabs() -> _Session:
    """~8k ids: a review of a pasted diff, the module read, the tests run with it, then a follow-up."""
    s = _Session("")
    text = s.source("textwrap.py")
    lo = line_of(text, "def _munge_whitespace")
    old = "            text = text.expandtabs(self.tabsize)\n"
    changed = text.replace(old, "            text = text.expandtabs(8)\n", 1)
    s.messages[1]["content"] = (
        "A contributor sent this patch for Lib/textwrap.py. Review it: is it correct, and does it keep the "
        "documented behaviour of TextWrapper.tabsize?\n\n```diff\n"
        + diff("textwrap.py", text, changed)
        + "```"
    )
    s.turn(
        "The patch hardcodes 8 in _munge_whitespace instead of self.tabsize. Read the class to see how tabsize "
        "is documented and used.",
        "",
        ("read_file", {"path": "Lib/textwrap.py"}, numbered(text)),
    )
    s.turn(
        "tabsize is documented as the column width tabs expand to, default 8, so the patch breaks every wrapper "
        "built with another tabsize. Check what the tests say.",
        "",
        (
            "grep",
            {"pattern": "tabsize", "path": "Lib/test/test_textwrap.py"},
            "Lib/test/test_textwrap.py:173:    def test_expand_tabs_tabsize(self):\n"
            "Lib/test/test_textwrap.py:176:        wrapper = TextWrapper(width=10, tabsize=4)\n"
            "Lib/test/test_textwrap.py:181:        wrapper = TextWrapper(width=10, tabsize=2)",
        ),
        (
            "run_command",
            {
                "command": "git apply /tmp/contrib.patch && ./python -m pytest Lib/test/test_textwrap.py "
                "-q -k tabs; git checkout Lib/textwrap.py"
            },
            run(
                "git apply /tmp/contrib.patch && ./python -m pytest Lib/test/test_textwrap.py -q -k tabs",
                1,
                pytest_log(
                    "Lib/test/test_textwrap.py",
                    3,
                    [
                        (
                            "WrapTestCase.test_expand_tabs_tabsize",
                            '    def test_expand_tabs_tabsize(self):\n        text = "aaa\\tbbb\\tccc"\n'
                            "        wrapper = TextWrapper(width=10, tabsize=4)\n>       self.check("
                            'wrapper.wrap(text), ["aaa bbb", "ccc"])\nE       AssertionError: [\'aaa     bbb\','
                            " 'ccc'] != ['aaa bbb', 'ccc']\n\nLib/test/test_textwrap.py:177: AssertionError",
                        )
                    ],
                    0.12,
                )
                + "\nUpdated 1 path from the index",
            ),
        ),
    )
    s.answer(
        "The test confirms it; the patch should not be merged as is.",
        "The patch is not correct. `_munge_whitespace` must expand tabs with `self.tabsize`; hardcoding 8 "
        "ignores the documented `tabsize` argument, and `test_expand_tabs_tabsize` fails with it applied "
        "(`'aaa     bbb'` instead of `'aaa bbb'` for tabsize=4). The current code at line "
        f"{lo + line_of(text[text.index('def _munge_whitespace') :], 'expandtabs') - 1} is right; I reverted "
        "the patch in the working tree.",
    )
    s.user(
        "Thanks. Then let's do what they actually wanted: they need `shorten()` to accept a `tabsize` keyword "
        "and pass it through to the TextWrapper it builds. Implement that, update the docstring, and add a "
        "test next to the existing shorten tests."
    )
    return s


def configparser_interp() -> _Session:
    """~12.5k ids: a traceback, grep hits, a long module read in two windows, the fix and a passing run."""
    s = _Session(
        "Reading this INI with ConfigParser raises InterpolationSyntaxError even though `%%` is the "
        "documented escape:\n\n```ini\n[paths]\nbase = /srv/app\nlogfmt = %%(asctime)s %%(message)s\n"
        "cache = %(base)s/cache\n```\n\n```\nTraceback (most recent call last):\n  File "
        "\"/work/app/settings.py\", line 41, in load\n    fmt = cfg['paths']['logfmt']\n          "
        '~~~~~~~~~~~~~^^^^^^^^^^\n  File "/work/cpython/Lib/configparser.py", line 1304, in __getitem__'
        "\n    return self._parser.get(self._name, key)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
        "configparser.InterpolationSyntaxError: '%' must be followed by '%' or '(', found: '%(asctime)s "
        "%%(message)s'\n```\n\nWe're on main. Please fix the parser, not my file."
    )
    bug = (
        '            if c == "%":\n                accum.append("%")\n                rest = rest[2:]',
        '            if c == "%":\n                accum.append("%")\n                rest = rest[1:]',
    )
    text = s.source("configparser.py", bug)
    s.turn(
        "The error names '%(asctime)s ...' as the rest after the first '%', so the '%%' escape consumed only one "
        "character. That is BasicInterpolation._interpolate_some. Find it.",
        "",
        (
            "grep",
            {
                "pattern": r"def _interpolate_some|class .*Interpolation",
                "path": "Lib/configparser.py",
            },
            "\n".join(
                grep("configparser.py", text, "def _interpolate_some")
                + grep("configparser.py", text, "Interpolation):")
            ),
        ),
    )
    mid = line_of(text, "class RawConfigParser")
    s.turn(
        "Read the interpolation classes and the parser up to RawConfigParser in one go, since the getters call "
        "into them.",
        "",
        (
            "read_file",
            {"path": "Lib/configparser.py", "end_line": mid - 1},
            numbered(text, 1, mid - 1),
        ),
    )
    s.turn(
        "In BasicInterpolation._interpolate_some the '%%' branch advances rest by 1, leaving the second '%' to be "
        "parsed as the start of a reference. It must skip both. Before fixing, read how RawConfigParser.get "
        "and the section proxy reach it, to be sure nothing else strips the escape.",
        "",
        (
            "read_file",
            {"path": "Lib/configparser.py", "start_line": mid, "end_line": mid + 420},
            numbered(text, mid, mid + 420),
        ),
    )
    s.turn(
        "Nothing else touches the escape. Fix the slice.",
        "",
        (
            "edit_file",
            {"path": "Lib/configparser.py", "old_string": bug[1], "new_string": bug[0]},
            "Edited Lib/configparser.py: 1 replacement.",
        ),
        (
            "run_command",
            {"command": "./python -m pytest Lib/test/test_configparser.py -q -x"},
            run(
                "./python -m pytest Lib/test/test_configparser.py -q -x",
                0,
                pytest_log("Lib/test/test_configparser.py", 342, [], 3.87),
            ),
        ),
    )
    return s


def json_errors() -> _Session:
    """~15k ids: a multi-file session over the json package, an edit with its diff, a test run, a follow-up."""
    s = _Session(
        "Our 3.12 fork should give the clearer error 3.13 gives for a trailing comma in an object. Today "
        "json.loads('{\"a\": 1,}') says 'Expecting property name enclosed in double quotes: line 1 column 9 "
        "(char 8)'; 3.13 says 'Illegal trailing comma before end of object: line 1 column 8 (char 7)', "
        "pointing at the comma. Backport that to the pure-Python decoder, and tell me what the C "
        "accelerator needs."
    )
    s.turn(
        "The message comes from JSONObject in the decoder, but the package entry points choose between the C "
        "and the Python scanner. Start with the package layout.",
        "",
        (
            "list_dir",
            {"path": "Lib/json"},
            "__init__.py\n__main__.py\ndecoder.py\nencoder.py\nscanner.py\n"
            "tool.py\n__pycache__/",
        ),
    )
    files = {
        rel: s.source(rel)
        for rel in ("json/__init__.py", "json/decoder.py", "json/scanner.py")
    }
    s.turn(
        "Read the entry points first, then the decoder and the scanner it builds on.",
        "",
        *[("read_file", {"path": f"Lib/{rel}"}, numbered(files[rel])) for rel in files],
    )
    dec = files["json/decoder.py"]
    old = (
        "        end = _w(s, end).end()\n        nextchar = s[end:end + 1]\n        end += 1\n        if nextchar != "
        "'\"':\n            raise JSONDecodeError(\n                \"Expecting property name enclosed in double "
        'quotes", s, end - 1)\n'
    )
    new = (
        "        comma_idx = end - 1\n        end = _w(s, end).end()\n        nextchar = s[end:end + 1]\n        end "
        "+= 1\n        if nextchar != '\"':\n            if nextchar == '}':\n                raise JSONDecodeError("
        '"Illegal trailing comma before end of object", s, comma_idx)\n            raise JSONDecodeError(\n'
        '                "Expecting property name enclosed in double quotes", s, end - 1)\n'
    )
    if dec.count(old) != 1:
        raise SystemExit(
            "agent prompts: Lib/json/decoder.py of this Python has no single JSONObject comma branch"
        )
    patched = dec.replace(old, new)
    s.turn(
        "In JSONObject, after the ',' the decoder skips whitespace and requires a '\"'. A '}' there is the "
        "trailing comma: remember the comma's index before skipping and raise the new message at it, keeping "
        "the old message for anything else.",
        "",
        (
            "edit_file",
            {"path": "Lib/json/decoder.py", "old_string": old, "new_string": new},
            "Edited Lib/json/decoder.py: 1 replacement.",
        ),
    )
    fail = (
        "    def test_extra_data(self):\n        test_cases = [\n            ('{\"a\": 1,}', 'Illegal trailing comma "
        "before end of object', 7),\n        ]\n        for data, msg, idx in test_cases:\n            with "
        "self.assertRaises(self.JSONDecodeError) as cm:\n                self.loads(data)\n            err = "
        "cm.exception\n>           self.assertEqual(err.msg, msg)\nE           AssertionError: 'Expecting "
        "property name enclosed in double quotes' != 'Illegal trailing comma before end of object'\nE           "
        "- Expecting property name enclosed in double quotes\nE           + Illegal trailing comma before end "
        "of object\n\nLib/test/test_json/test_fail.py:121: AssertionError"
    )
    s.turn(
        "Check the diff, then run the json tests; the C suite is expected to fail until _json.c learns the same "
        "rule.",
        "",
        (
            "run_command",
            {"command": "git diff -U3 Lib/json/decoder.py"},
            run(
                "git diff -U3 Lib/json/decoder.py",
                0,
                diff("json/decoder.py", dec, patched),
            ),
        ),
        (
            "run_command",
            {"command": "./python -m pytest Lib/test/test_json -q"},
            run(
                "./python -m pytest Lib/test/test_json -q",
                1,
                pytest_log(
                    "Lib/test/test_json",
                    211,
                    [("TestCFail.test_extra_data", fail)],
                    2.41,
                ),
            ),
        ),
    )
    enc = s.source("json/encoder.py")
    s.turn(
        "TestPyFail passes and TestCFail fails, as expected. The encoder is not involved, but read its key "
        "handling before telling the user the package is otherwise consistent.",
        "",
        (
            "read_file",
            {
                "path": "Lib/json/encoder.py",
                "end_line": line_of(enc, "def _make_iterencode") - 1,
            },
            numbered(enc, 1, line_of(enc, "def _make_iterencode") - 1),
        ),
    )
    s.answer(
        "Report back: the Python side is done, the C side is the user's call.",
        "The pure-Python decoder now raises 'Illegal trailing comma before end of object' at the comma for "
        '`{"a": 1,}`: JSONObject remembers the comma\'s index before skipping whitespace and raises there '
        "when the next character is '}'; any other character keeps the old message. TestPyFail passes. "
        "TestCFail.test_extra_data still fails, because `json.decoder.scanstring` and `make_scanner` come "
        "from `_json` when it is built: Modules/_json.c's `_parse_object_unicode` needs the same check "
        "after it skips whitespace following a ','. The encoder needs no change.",
    )
    s.user(
        "Good. Do the same for arrays ('Illegal trailing comma before end of array' for `[1, 2,]`), in both "
        "the Python decoder and Modules/_json.c, and extend test_extra_data with both cases."
    )
    return s


SESSIONS = [
    ("agent-edit-hints", edit_bisect),
    ("agent-edit-rename", edit_rename),
    ("agent-fnmatch", fnmatch_bug),
    ("agent-shlex", shlex_bug),
    ("agent-glob", glob_magic),
    ("agent-textwrap", textwrap_tabs),
    ("agent-configparser", configparser_interp),
    ("agent-json", json_errors),
]


def conversations() -> list[tuple[str, list, list, dict]]:
    out = []
    for name, build in SESSIONS:
        s = build()
        out.append((name, s.messages, TOOLS, s.sources))
    return out
