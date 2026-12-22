#!/usr/bin/env python3
"""Dependency-free static checks for this coding practice pack.

Run from the coding directory:

    python reference/check_static.py

The script never imports torch. It checks that:

1. every Python file in reference/ parses and compiles;
2. every ```python fence in CORE_DRILLS.md / DATA_TASKS.md parses;
3. every function/class in torch_drills.py / data_tasks.py appears, AST-equal,
   inside the matching markdown document (the docs are generated from the
   reference modules, so they cannot silently drift);
4. drill / task heading counts and the "not executed without PyTorch" notice
   are present;
5. local markdown links resolve inside the pack (the link to ../README.md in
   the root docs points to the assembled knowledge pack and is allowed);
6. no machine-specific path leaked into the deliverables.

A pass means the files are consistent and syntactically valid. It does NOT
execute PyTorch code and makes no claim about its runtime behaviour.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference"

EXPECTED_DOCS = [
    "README.md",
    "CORE_DRILLS.md",
    "DATA_TASKS.md",
    "reference/README.md",
]
EXPECTED_PY = [
    "check_static.py",
    "data_tasks.py",
    "test_data_tasks.py",
    "test_torch_drills.py",
    "torch_drills.py",
]
UNVERIFIED_NOTICE = "需 PyTorch 环境，未在当前环境执行"
CORE_DRILL_COUNT = 12
DATA_TASK_COUNT = 5
DATA_EXAMPLE_COUNT = 5

PY_FENCE = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    raise SystemExit(1)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def python_fences(text: str) -> list[str]:
    return PY_FENCE.findall(text)


def module_defs(source: str) -> dict[str, str]:
    """Top-level function/class definitions: name -> normalized AST dump."""
    tree = ast.parse(source)
    result: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            result[node.name] = ast.dump(node)
    return result


def doc_defs(blocks: list[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for block in blocks:
        tree = ast.parse(block)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                result.setdefault(node.name, []).append(ast.dump(node))
    return result


def check_files_exist() -> None:
    missing = [name for name in EXPECTED_DOCS + [f"reference/{name}" for name in EXPECTED_PY]
               if not (ROOT / name).is_file()]
    if missing:
        fail("missing deliverable(s): " + ", ".join(missing))


def check_python_files() -> int:
    files = sorted(REF.glob("*.py"))
    names = [path.name for path in files]
    if names != EXPECTED_PY:
        fail(f"reference/*.py is {names}, expected {EXPECTED_PY}")
    for path in files:
        try:
            tree = ast.parse(read(path), filename=str(path))
            compile(tree, str(path), "exec")
        except SyntaxError as exc:
            fail(f"{rel(path)}: {exc}")
    return len(files)


def check_markdown_code(md_name: str, module_name: str, expected_headings: list[str],
                        heading_pattern: str) -> tuple[int, int, int]:
    md_path = ROOT / md_name
    text = read(md_path)
    blocks = python_fences(text)
    for index, block in enumerate(blocks):
        try:
            ast.parse(block)
        except SyntaxError as exc:
            fail(f"{md_name}: python block #{index + 1} does not parse: {exc}")

    headings = re.findall(heading_pattern, text, re.MULTILINE)
    if headings != expected_headings:
        fail(f"{md_name}: headings are {headings}, expected {expected_headings}")

    module_defs_map = module_defs(read(REF / module_name))
    doc_defs_map = doc_defs(blocks)
    missing = sorted(set(module_defs_map) - set(doc_defs_map))
    if missing:
        fail(f"{md_name}: definitions missing from code blocks: {missing}")
    drifted = sorted(
        name
        for name, dump in module_defs_map.items()
        if dump not in doc_defs_map[name]
    )
    if drifted:
        fail(f"{md_name}: definitions differ from reference/{module_name}: {drifted}")
    return len(blocks), len(module_defs_map), len(headings)


def check_notice() -> None:
    for name in ["README.md", "CORE_DRILLS.md", "reference/README.md"]:
        if UNVERIFIED_NOTICE not in read(ROOT / name):
            fail(f"{name}: missing PyTorch verification notice: {UNVERIFIED_NOTICE!r}")


def check_examples() -> int:
    text = read(ROOT / "DATA_TASKS.md")
    count = sum("example passed" in block for block in python_fences(text))
    if count != DATA_EXAMPLE_COUNT:
        fail(f"DATA_TASKS.md: found {count} runnable example blocks, expected {DATA_EXAMPLE_COUNT}")
    return count


def check_links() -> int:
    docs = [(ROOT / name, ROOT) for name in ["README.md", "CORE_DRILLS.md", "DATA_TASKS.md"]]
    docs.append((REF / "README.md", REF))
    checked = 0
    for path, base in docs:
        text = read(path)
        for target in MD_LINK.findall(text):
            target = target.strip("<>")
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            clean = target.split("#", 1)[0]
            if not clean:
                continue
            # Links from the pack root to ../README.md point at the assembled
            # knowledge pack index, which is outside this folder by design.
            if base == ROOT and clean == "../README.md":
                continue
            if clean.startswith("../../"):
                continue
            resolved = (base / clean).resolve()
            if not resolved.exists():
                fail(f"{rel(path)}: broken local link {target!r}")
            checked += 1
    return checked


def check_hygiene() -> int:
    # Generic machine-path patterns only. Do not ship a private identifier list;
    # put project-specific deny lists outside the public tree.
    local_path_patterns = [
        re.compile(r"\b[A-Za-z]:[\\/]"),
        re.compile(r"(?<![\w.])/(?:home|Users)/[A-Za-z0-9_]"),
        re.compile("http" + "://"),
    ]
    files = sorted(
        path for path in ROOT.rglob("*")
        if path.is_file() and path.suffix in {".md", ".py", ".txt"} and "__pycache__" not in path.parts
    )
    problems: list[str] = []
    for path in files:
        text = read(path)
        for pattern in local_path_patterns:
            match = pattern.search(text)
            if match:
                problems.append(f"{rel(path)}: machine-specific path {match.group(0)!r}")
    if problems:
        fail("hygiene scan failed:\n  " + "\n  ".join(problems))
    return len(files)


def main() -> None:
    check_files_exist()
    py_count = check_python_files()
    print(f"[ok] {py_count} reference/*.py files parsed and compiled")

    core_blocks, core_defs, core_headings = check_markdown_code(
        "CORE_DRILLS.md",
        "torch_drills.py",
        [f"{number:02d}" for number in range(1, CORE_DRILL_COUNT + 1)],
        r"^##\s+(\d{2})\s*·",
    )
    print(
        f"[ok] CORE_DRILLS.md: {core_headings} drills; {core_blocks} python blocks parse; "
        f"{core_defs}/{core_defs} definitions match torch_drills.py"
    )

    data_blocks, data_defs, data_headings = check_markdown_code(
        "DATA_TASKS.md",
        "data_tasks.py",
        [f"D{number}" for number in range(1, DATA_TASK_COUNT + 1)],
        r"^##\s+(D[1-5])\s*·",
    )
    examples = check_examples()
    print(
        f"[ok] DATA_TASKS.md: {data_headings} tasks; {data_blocks} python blocks parse; "
        f"{data_defs}/{data_defs} definitions match data_tasks.py; {examples} runnable examples"
    )

    links = check_links()
    print(f"[ok] local markdown links checked: {links}")
    files = check_hygiene()
    print(f"[ok] hygiene scan: {files} text files, no machine-specific paths")
    check_notice()
    print("[ok] PyTorch 'not executed here' notice present in all required docs")
    print("static checks passed (syntax/consistency only; PyTorch code was NOT executed)")


if __name__ == "__main__":
    main()
