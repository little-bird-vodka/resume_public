#!/usr/bin/env python3
"""Create a new private job-search workspace from the public resume_public kit.

Usage:
    python tools/init_workspace.py ../my-job-search
    python tools/init_workspace.py D:/job-search --no-git

The destination must be outside this public repository and must not already
contain files. The script copies the workspace template (profile, cv, roles,
projects, interviews, sources, archive, maintenance) together with skills,
docs, knowledge, examples and the audit tool, writes a workspace README,
generates the file index, runs the workspace audit, and (unless --no-git)
initializes a local Git repository with an initial commit when a Git identity
is configured. It never creates a remote or pushes anything.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]
COPY_DIRS = [
    "profile", "cv", "roles", "projects", "interviews", "sources",
    "tasks", "archive", "maintenance", "skills", "docs", "knowledge", "examples",
]
COPY_FILES = ["AGENTS.md", "CURRENT.md", "ROADMAP.md", "LICENSE", ".gitignore", ".gitattributes"]
COPY_TOOLS = ["audit_workspace.py"]
WORKSPACE_README = KIT_ROOT / "tools" / "templates" / "workspace-README.md.tpl"
IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store", "Thumbs.db", ".work", "exports"}
IGNORE_SUFFIXES = {".pyc", ".pyo", ".tmp"}


def fail(message):
    print("ERROR: " + message, file=sys.stderr)
    return 1


def ignore_unwanted(directory, names):
    ignored = set()
    for name in names:
        path = Path(directory) / name
        if name in IGNORE_NAMES or path.suffix in IGNORE_SUFFIXES:
            ignored.add(name)
    return ignored


def run(command, cwd=None, env=None):
    return subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def copy_tree(src, dest):
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=ignore_unwanted)


def init_git(dest, env):
    git = shutil.which("git")
    if not git:
        print("NOTE: Git not found on PATH; skipped local repository initialization.")
        return None
    result = run([git, "-C", str(dest), "init", "-b", "main"], env=env)
    if result.returncode != 0:
        result = run([git, "-C", str(dest), "init"], env=env)
        if result.returncode == 0:
            run([git, "-C", str(dest), "symbolic-ref", "HEAD", "refs/heads/main"], env=env)
    if result.returncode != 0:
        print("NOTE: Could not initialize Git: " + (result.stderr or result.stdout).strip())
        return None
    print("Initialized local Git repository (branch main). No remote was added.")

    name = run([git, "-C", str(dest), "config", "user.name"], env=env).stdout.strip()
    email = run([git, "-C", str(dest), "config", "user.email"], env=env).stdout.strip()
    if not name or not email:
        print("NOTE: Git user.name/user.email is not configured; skipped the initial commit.")
        print("      Configure it, then run: git add -A && git commit -m \"chore: initialize job-search workspace\"")
        return None

    add = run([git, "-C", str(dest), "add", "-A"], env=env)
    if add.returncode != 0:
        print("NOTE: git add failed; workspace files are ready but not committed.")
        return None
    commit = run([git, "-C", str(dest), "commit", "-m", "chore: initialize job-search workspace from resume_public"], env=env)
    if commit.returncode != 0:
        print("NOTE: Initial commit failed; workspace files are ready. Git said:")
        print("      " + (commit.stderr or commit.stdout).strip().splitlines()[-1])
        return None
    head = run([git, "-C", str(dest), "rev-parse", "--short", "HEAD"], env=env).stdout.strip()
    print("Created initial commit {}.".format(head))
    return head


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Create a private job-search workspace from the public resume_public kit."
    )
    parser.add_argument("dest", help="new directory outside this repository (must not already contain files)")
    parser.add_argument("--no-git", action="store_true", help="do not initialize a local Git repository")
    args = parser.parse_args(argv)

    dest = Path(args.dest).expanduser().resolve()
    kit = KIT_ROOT.resolve()

    if dest == kit or kit in dest.parents:
        return fail("destination must be outside the public kit repository: {}".format(dest))
    if dest.exists():
        if not dest.is_dir():
            return fail("destination exists and is not a directory: {}".format(dest))
        if any(dest.iterdir()):
            return fail("destination is not empty; refusing to overwrite: {}".format(dest))
        dest.rmdir()

    missing_kit = [p for p in ["README.md", "tools/validate_kit.py", "tools/templates/workspace-README.md.tpl"] if not (kit / p).is_file()]
    missing_kit += [d for d in COPY_DIRS if not (kit / d).is_dir()]
    missing_kit += [p for p in COPY_FILES + ["tools/" + name for name in COPY_TOOLS] if not (kit / p).is_file()]
    if missing_kit:
        return fail("incomplete kit, missing: " + ", ".join(missing_kit))

    try:
        dest.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        return fail("cannot create destination: {}".format(exc))

    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.setdefault("GCM_INTERACTIVE", "never")
    # Make Python scripts launched below use UTF-8 on Windows too.
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        for name in COPY_DIRS:
            copy_tree(kit / name, dest / name)
        for name in COPY_FILES:
            shutil.copy2(kit / name, dest / name)
        (dest / "tools").mkdir(exist_ok=True)
        for name in COPY_TOOLS:
            shutil.copy2(kit / "tools" / name, dest / "tools" / name)
        shutil.copy2(WORKSPACE_README, dest / "README.md")
    except OSError as exc:
        return fail("copy failed: {}. Partial directory left at {} for inspection.".format(exc, dest))

    audit_script = dest / "tools" / "audit_workspace.py"
    audit = run([sys.executable, str(audit_script), "--write-index"], cwd=dest, env=env)
    if audit.returncode != 0:
        print(audit.stdout)
        print(audit.stderr, file=sys.stderr)
        return fail("workspace audit failed after initialization; inspect the output above.")

    if not args.no_git:
        init_git(dest, env)

    file_count = sum(1 for p in dest.rglob("*") if p.is_file() and ".git" not in p.relative_to(dest).parts)
    print()
    print("Workspace created: {}".format(dest))
    print("Files copied: {} (including profile/, cv/, skills/, docs/, knowledge/ and examples/)".format(file_count))
    print("Workspace audit: PASS")
    print()
    print("Next steps")
    print("  1. cd \"{}\"".format(dest))
    print("  2. Open the folder in your AI coding tool.")
    print("  3. Paste this first prompt:")
    print()
    print("     请先阅读 AGENTS.md、README.md、CURRENT.md 和 ROADMAP.md，")
    print("     再按 skills/job-search-workspace/SKILL.md 的流程工作。")
    print("     先帮我盘点材料并建立事实与证据台账；不知道的写进 TBD，不要编造。")
    print("     我的目标岗位是：[填写]；已有材料在：[填写]；时间窗口：[填写]。")
    print()
    print("Keep this workspace private. Do not commit personal data to the public resume_public repository.")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
