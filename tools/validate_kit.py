#!/usr/bin/env python3
"""Validate the public resume_public job-search starter kit.

Checks:
  - required files and skill metadata (frontmatter name/description);
  - local Markdown links without treating code examples as live links;
  - JSON / YAML syntax and frozen manifest hashes;
  - obvious credential patterns and stray caches;
  - optional cold-start smoke test: initialize a temp workspace, audit it,
    and confirm the copied workspace is self-contained.

Usage:
    python tools/validate_kit.py
    python tools/validate_kit.py --no-smoke

Set RESUME_PUBLIC_TMP to a directory if you want the temporary smoke workspace
created somewhere specific (default: the OS temp directory; it is removed on exit).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_workspace as audit  # noqa: E402

SKILLS = [
    "job-search-workspace",
    "evidence-ledger",
    "resume-engineering",
    "interview-prep",
    "workspace-maintenance",
]

REQUIRED = [
    "README.md",
    "AGENTS.md",
    "CURRENT.md",
    "ROADMAP.md",
    "LICENSE",
    ".gitignore",
    ".gitattributes",
    "tools/init_workspace.py",
    "tools/validate_kit.py",
    "tools/audit_workspace.py",
    "tools/templates/workspace-README.md.tpl",
    "docs/workspace-model.md",
    "docs/lifecycle-playbook.md",
    "docs/resume-playbook.md",
    "docs/agent-collaboration.md",
    "docs/privacy-and-sharing.md",
    "skills/README.md",
    "profile/README.md",
    "profile/MASTER_FACTS.md",
    "profile/EVIDENCE_LEDGER.md",
    "profile/STYLE_GUIDE.md",
    "profile/TBD.md",
    "cv/README.md",
    "cv/FROZEN.json",
    "cv/FROZEN.md",
    "cv/content/README.md",
    "cv/content/resume_zh_v0.1.yaml",
    "cv/templates/resume_zh_v0.1.html.tpl",
    "cv/tools/render_resume.py",
    "cv/tools/build_resume_html.py",
    "cv/deliverables/README.md",
    "roles/README.md",
    "roles/_TEMPLATE/README.md",
    "projects/README.md",
    "interviews/README.md",
    "sources/README.md",
    "tasks/README.md",
    "archive/README.md",
    "maintenance/README.md",
    "maintenance/FILE_INDEX.md",
    "examples/demo/README.md",
    "examples/demo/FROZEN.json",
    "examples/demo/deliverables/resume_zh_v0.1-demo.pdf",
    "knowledge/README.md",
    "knowledge/llm-fundamentals.md",
    "knowledge/posttraining-rl.md",
    "knowledge/system-design.md",
    "knowledge/interview-qa.md",
    "knowledge/speech-and-audio.md",
    "knowledge/coding/README.md",
    "knowledge/coding/CORE_DRILLS.md",
    "knowledge/coding/DATA_TASKS.md",
    "knowledge/coding/reference/torch_drills.py",
    "knowledge/coding/reference/test_torch_drills.py",
    "knowledge/coding/reference/data_tasks.py",
    "knowledge/coding/reference/test_data_tasks.py",
    "knowledge/coding/reference/check_static.py",
    "knowledge/coding/reference/TEST_OUTPUT.txt",
]
REQUIRED += ["skills/{}/SKILL.md".format(name) for name in SKILLS]


def parse_frontmatter(text):
    """Parse simple YAML frontmatter without requiring PyYAML."""
    if not text.startswith("---"):
        return None
    lines = text.splitlines()
    if lines[0].strip() != "---":
        return None
    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        return None
    block = "\n".join(lines[1:end])
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(block)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    data = {}
    key = None
    for line in block.splitlines():
        if re.match(r"^[A-Za-z0-9_-]+:\s*", line):
            key, value = line.split(":", 1)
            value = value.strip()
            if value in {">-", ">", "|", "|-"}:
                data[key] = ""
            else:
                data[key] = value.strip("\"'")
        elif key and line.startswith((" ", "\t")):
            data[key] = (str(data.get(key, "")) + " " + line.strip()).strip()
    return data


def check_skills(errors, warnings):
    for name in SKILLS:
        path = ROOT / "skills" / name / "SKILL.md"
        if not path.is_file():
            continue
        data = parse_frontmatter(audit.read_text(path))
        if not isinstance(data, dict):
            errors.append("Skill frontmatter missing/invalid: {}".format(path.relative_to(ROOT)))
            continue
        if data.get("name") != name:
            errors.append("Skill name mismatch: {} has name={!r}".format(path.relative_to(ROOT), data.get("name")))
        description = data.get("description")
        if not isinstance(description, str) or len(description.strip()) < 20:
            errors.append("Skill description missing/too short: {}".format(path.relative_to(ROOT)))
        elif len(description) > 1024:
            warnings.append("Skill description longer than 1024 chars: {}".format(path.relative_to(ROOT)))
        if len(audit.read_text(path)) < 500:
            warnings.append("Skill body is unusually short: {}".format(path.relative_to(ROOT)))


def check_link_policy(files, errors):
    for path in files:
        if path.suffix.lower() != ".md":
            continue
        rel = path.relative_to(ROOT).as_posix()
        for target in audit.extract_markdown_links(audit.read_text(path)):
            if audit.is_external_target(target):
                continue
            normalized = target.replace("\\", "/")
            parts = [p for p in normalized.split("/") if p]
            if "template" in parts or normalized.startswith("template/"):
                errors.append("Stale template link: {} -> {} (paths should be workspace-root relative)".format(rel, target))


def syntax_checks(files, errors, warnings):
    json_count = 0
    yaml_count = 0
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() == ".json":
            json_count += 1
            try:
                json.loads(audit.read_text(path))
            except ValueError as exc:
                errors.append("Invalid JSON: {} ({})".format(rel, exc))
        if path.suffix.lower() in {".yaml", ".yml"}:
            yaml_count += 1
            try:
                import yaml  # type: ignore
            except ImportError:
                continue
            try:
                yaml.safe_load(audit.read_text(path))
            except Exception as exc:
                errors.append("Invalid YAML: {} ({})".format(rel, str(exc).splitlines()[0]))
    try:
        import yaml  # noqa: F401
    except ImportError:
        warnings.append("PyYAML not installed: YAML syntax and skill frontmatter were only checked structurally.")
    return json_count, yaml_count


def check_caches(warnings):
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in {".git", "_tmp"} for part in rel.parts):
            continue
        if "__pycache__" in rel.parts or rel.name.startswith(".work") or path.suffix in {".pyc", ".pyo"}:
            warnings.append("Cache/temporary artifact (git-ignored; remove before release): " + rel.as_posix())


def check_kit_frozen(errors, warnings):
    audit.check_frozen(ROOT, errors, warnings)
    audit.check_frozen(ROOT / "examples" / "demo", errors, warnings)


def smoke_init(errors, warnings):
    """Initialize a throwaway workspace and verify it is self-contained."""
    python = sys.executable
    tmp_root = os.environ.get("RESUME_PUBLIC_TMP")
    if tmp_root:
        Path(tmp_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="resume-public-smoke-", dir=tmp_root) as tmp:
        ws = Path(tmp) / "workspace"
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("GIT_TERMINAL_PROMPT", "0")
        env.setdefault("GCM_INTERACTIVE", "never")
        result = subprocess.run(
            [python, str(ROOT / "tools" / "init_workspace.py"), str(ws)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
        )
        if result.returncode != 0:
            errors.append("init_workspace.py smoke test failed:\n" + (result.stdout + result.stderr)[-2000:])
            return
        if "Workspace audit: PASS" not in result.stdout:
            errors.append("init_workspace.py did not report a passing workspace audit.")
        expected = [
            "AGENTS.md", "README.md", "CURRENT.md", "ROADMAP.md", "LICENSE",
            "skills/README.md", "skills/job-search-workspace/SKILL.md",
            "docs/workspace-model.md", "knowledge/README.md",
            "examples/demo/README.md", "profile/MASTER_FACTS.md",
            "cv/README.md", "cv/tools/render_resume.py",
            "maintenance/FILE_INDEX.md", "tools/audit_workspace.py",
        ]
        for rel in expected:
            if not (ws / rel).exists():
                errors.append("Initialized workspace missing: " + rel)
        if (ws / "tools" / "init_workspace.py").exists() or (ws / "tools" / "validate_kit.py").exists():
            errors.append("Initialized workspace should not include kit-only tools (init_workspace.py / validate_kit.py).")
        readme = ws / "README.md"
        if readme.is_file() and "这个目录由" not in audit.read_text(readme) and "我的求职工作区" not in audit.read_text(readme):
            errors.append("Initialized workspace README does not look like the workspace template README.")
        audit_result = subprocess.run(
            [python, str(ws / "tools" / "audit_workspace.py")],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
        )
        if audit_result.returncode != 0:
            errors.append("Initialized workspace audit failed:\n" + (audit_result.stdout + audit_result.stderr)[-2000:])
        if shutil.which("git") and not (ws / ".git").is_dir():
            warnings.append("Git is available but the smoke workspace has no .git directory.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the public resume_public starter kit.")
    parser.add_argument("--no-smoke", action="store_true", help="skip the temp-workspace init smoke test")
    args = parser.parse_args(argv)

    errors = []
    warnings = []

    for rel in REQUIRED:
        if not (ROOT / rel).is_file():
            errors.append("Missing required file: " + rel)

    files = audit.iter_files(ROOT)
    check_caches(warnings)
    checked_links = audit.check_links(ROOT, files, errors)
    check_link_policy(files, errors)
    audit.check_secrets(files, errors, root=ROOT)
    check_skills(errors, warnings)
    json_count, yaml_count = syntax_checks(files, errors, warnings)
    check_kit_frozen(errors, warnings)

    # The repository itself is a valid workspace template; audit its required
    # files and generated index as well.
    audit_errors = []
    audit_warnings = []
    for rel in audit.REQUIRED:
        if rel == "tools/audit_workspace.py" or rel == "maintenance/FILE_INDEX.md":
            continue
        if not (ROOT / rel).is_file():
            audit_errors.append("Missing workspace entry: " + rel)
    index = ROOT / "maintenance" / "FILE_INDEX.md"
    if index.is_file():
        expected = audit.build_catalog(ROOT)
        if audit.read_text(index).replace("\r\n", "\n") != expected:
            audit_errors.append("maintenance/FILE_INDEX.md is stale; run python tools/audit_workspace.py --write-index")
    for message in audit_errors:
        errors.append(message)

    if not args.no_smoke:
        smoke_init(errors, warnings)

    if errors:
        print("VALIDATION ERRORS")
        for message in errors:
            print("  FAIL: " + message)
    for warning in warnings:
        print("WARN: " + warning)
    if errors:
        print("KIT VALIDATION FAILED: {} error(s), {} warning(s)".format(len(errors), len(warnings)))
        return 1
    print("KIT VALIDATION PASSED: {} files, {} Markdown links, {} skills, {} JSON, {} YAML, {} warning(s)".format(
        len(files), checked_links, len(SKILLS), json_count, yaml_count, len(warnings)))
    if not args.no_smoke:
        print("Cold-start smoke: initialize + workspace audit PASS")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
