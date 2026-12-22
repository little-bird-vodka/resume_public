#!/usr/bin/env python3
"""Validate a job-search workspace: required files, links, secrets, frozen hashes.

Standard library only. Run from anywhere:

    python tools/audit_workspace.py
    python tools/audit_workspace.py --write-index
    python tools/audit_workspace.py --strict
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "maintenance" / "FILE_INDEX.md"
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "exports",
    "_tmp",
    "_scratch",
    ".work",
}
TEXT_SUFFIXES = {
    ".md", ".txt", ".py", ".js", ".mjs", ".json", ".yaml", ".yml", ".tpl",
    ".html", ".htm", ".sh", ".ps1", ".toml", ".ini", ".cfg", ".cff",
}
SENSITIVE_PATTERNS = [
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("private key block", re.compile(r"-----BEGIN (?:OPENSSH|RSA|EC|DSA|ENCRYPTED)? ?PRIVATE KEY-----")),
    ("credentials in URL", re.compile(r"https?://[^\s/:]+:[^\s/@]+@")),
]
PLACEHOLDER_RE = re.compile(
    r"YYYY-MM-DD|\[(?:你的|填写|暂无|待|示例|目标|日期|公司|岗位|姓名|项目|本条|尚未)[^\]\n]*\]"
)

REQUIRED = [
    "AGENTS.md",
    "README.md",
    "CURRENT.md",
    "ROADMAP.md",
    "profile/README.md",
    "profile/MASTER_FACTS.md",
    "profile/EVIDENCE_LEDGER.md",
    "profile/STYLE_GUIDE.md",
    "profile/TBD.md",
    "cv/README.md",
    "cv/content/README.md",
    "roles/README.md",
    "projects/README.md",
    "interviews/README.md",
    "sources/README.md",
    "tasks/README.md",
    "archive/README.md",
    "maintenance/README.md",
    "skills/README.md",
    "docs/workspace-model.md",
    "docs/lifecycle-playbook.md",
    "docs/resume-playbook.md",
    "docs/agent-collaboration.md",
    "docs/privacy-and-sharing.md",
    "knowledge/README.md",
    "tools/audit_workspace.py",
]

PURPOSES = {
    "AGENTS.md": "AI 启动顺序、事实纪律、技能路由与写入/验证规则",
    "README.md": "工作区入口：导航、最短上手路径与常用命令",
    "CURRENT.md": "当前状态、最近验证、阻塞与唯一下一步（实时交接入口）",
    "ROADMAP.md": "本轮目标、阶段、优先级与已确认取舍",
    "profile/README.md": "个人事实层的填写顺序与规则",
    "profile/MASTER_FACTS.md": "个人基础事实的唯一权威主档",
    "profile/EVIDENCE_LEDGER.md": "主张 → 证据 → 贡献边界 → 状态 的台账",
    "profile/STYLE_GUIDE.md": "个人写作、版式、语言与版本冻结偏好",
    "profile/TBD.md": "尚未确认、冲突或需要补充的事实",
    "cv/README.md": "简历版本、构建与冻结入口",
    "cv/content/README.md": "简历 YAML schema 与编辑说明",
    "cv/FROZEN.json": "冻结版本的机器可读校验清单",
    "cv/FROZEN.md": "冻结版本的人类可读摘要",
    "roles/README.md": "岗位索引、状态表与新增岗位流程",
    "projects/README.md": "项目事实卡的写法与边界",
    "interviews/README.md": "练习、题库与复盘的使用说明",
    "sources/README.md": "原始材料、来源记录与隐私边界",
    "tasks/README.md": "历史任务简报的保存规则",
    "archive/README.md": "旧周期与旧入口的归档规则",
    "maintenance/README.md": "验证、索引、交接、冷启动与备份说明",
    "maintenance/FILE_INDEX.md": "逐文件用途索引（自动生成）",
    "skills/README.md": "技能总览、调用方式与自定义规则",
    "docs/workspace-model.md": "工作区模型：分层、唯一事实源与生命周期",
    "docs/lifecycle-playbook.md": "从启动到归档的完整工作流与维护节奏",
    "docs/resume-playbook.md": "简历写作、版式、版本与验收方法",
    "docs/agent-collaboration.md": "如何驱动 AI、验证结果与防止跑偏",
    "docs/privacy-and-sharing.md": "隐私、脱敏与公开发布边界",
    "knowledge/README.md": "通用知识包地图与使用方式",
    "tools/audit_workspace.py": "工作区校验脚本（必需文件、链接、敏感模式、冻结哈希、索引）",
}


def read_text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def iter_files(root=ROOT):
    found = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(part in SKIP_DIRS for part in parts[:-1]):
            continue
        if rel.startswith("sources/private/"):
            continue
        if path.name.startswith(".env"):
            continue
        if path.suffix in {".pyc", ".pyo", ".tmp", ".pem", ".key"}:
            continue
        found.append(path)
    return sorted(set(found), key=lambda p: p.relative_to(root).as_posix())


def strip_code(text):
    """Remove fenced and inline code so examples are not treated as live links."""
    text = re.sub(r"(?ms)^[ \t]*```[^\n]*\n.*?^[ \t]*```[ \t]*$", "", text)
    text = re.sub(r"(?ms)^[ \t]*~~~[^\n]*\n.*?^[ \t]*~~~[ \t]*$", "", text)
    text = re.sub(r"`[^`\n]*`", "", text)
    return text


def extract_markdown_links(text):
    links = []
    pattern = re.compile(r"!?\[[^\]\n]*\]\((?:<([^>\n]+)>|([^)\s]+))(?:[ \t]+[\"'][^\"'\n]*[\"'])?\)")
    for match in pattern.finditer(strip_code(text)):
        target = (match.group(1) or match.group(2) or "").strip()
        if target:
            links.append(target)
    return links


def is_external_target(target):
    return bool(
        not target
        or target.startswith("#")
        or target.startswith("/")
        or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target)
    )


def resolve_local_link(source_path, target, root=ROOT):
    """Resolve a Markdown link relative to its source file."""
    raw = target.split("#", 1)[0].split("?", 1)[0]
    if not raw:
        return True, source_path
    candidate = (source_path.resolve().parent / unquote(raw)).resolve()
    if candidate.exists():
        return True, candidate
    return False, candidate


def check_links(root, files, errors):
    checked = 0
    for path in files:
        if path.suffix.lower() != ".md":
            continue
        text = read_text(path)
        for target in extract_markdown_links(text):
            if is_external_target(target):
                continue
            checked += 1
            ok, resolved = resolve_local_link(path, target, root=root)
            if not ok:
                rel = path.relative_to(root).as_posix()
                errors.append("Broken local link: {} -> {}".format(rel, target))
    return checked


def check_secrets(files, errors, root=ROOT):
    for path in files:
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {".gitignore", ".gitattributes"}:
            continue
        try:
            text = read_text(path)
        except OSError:
            continue
        for label, pattern in SENSITIVE_PATTERNS:
            if pattern.search(text):
                try:
                    rel = path.relative_to(root).as_posix()
                except ValueError:
                    rel = path.name
                errors.append("Possible {} (value hidden): {}".format(label, rel))


def _is_hash(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def collect_frozen_entries(data):
    """Collect (path, sha256) pairs from common manifest layouts.

    Supported shapes include:
      {"files": {"cv/content/a.yaml": "<sha>"}}
      {"versions": {"v0.1": {"files": [{"path": "...", "sha256": "..."}]}}}
      {"files": [{"path": "...", "sha256": "..."}]}
      {"versions": [{"version": "v0.1", "files": {...}}]}
    """
    entries = []

    def walk(obj):
        if isinstance(obj, dict):
            path_value = obj.get("path") or obj.get("file")
            hash_value = obj.get("sha256") or obj.get("sha")
            if isinstance(path_value, str) and _is_hash(hash_value):
                entries.append((path_value, hash_value.lower()))
            for key, value in obj.items():
                if isinstance(key, str) and _is_hash(value) and ("/" in key or key.endswith((".yaml", ".yml", ".tpl", ".html", ".pdf", ".md", ".json"))):
                    entries.append((key, value.lower()))
                else:
                    walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for p, h in entries:
        key = (p.lstrip("./"), h)
        if key not in seen:
            seen.add(key)
            unique.append((p, h))
    return unique


def resolve_frozen_path(root, path):
    clean = path.replace("\\", "/").lstrip("./")
    candidates = [root / clean, root / "cv" / clean]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Last-resort basename lookup only when unambiguous.
    matches = [p for p in (root / "cv").rglob(Path(clean).name) if p.is_file()]
    if len(matches) == 1:
        return matches[0]
    return None


def check_frozen(root, errors, warnings):
    candidates = [root / "cv" / "FROZEN.json", root / "FROZEN.json"]
    manifest = next((candidate for candidate in candidates if candidate.is_file()), None)
    if manifest is None:
        warnings.append("No cv/FROZEN.json yet; freeze a resume version to enable hash checks.")
        return 0
    manifest_dir = manifest.parent
    try:
        data = json.loads(read_text(manifest))
    except (ValueError, OSError) as exc:
        errors.append("Invalid cv/FROZEN.json: {}".format(exc))
        return 0
    entries = collect_frozen_entries(data)
    if not entries:
        if isinstance(data, dict) and isinstance(data.get("frozen"), list) and not data["frozen"]:
            warnings.append("cv/FROZEN.json has no frozen versions yet; freeze a resume version when it is ready.")
            return 0
        errors.append("cv/FROZEN.json contains no recognizable (path, sha256) entries.")
        return 0
    checked = 0
    for rel, expected in entries:
        path = resolve_frozen_path(manifest_dir, rel)
        if path is None:
            path = resolve_frozen_path(root, rel)
        if path is None:
            errors.append("Frozen file missing: {}".format(rel))
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != expected:
            errors.append("Frozen bytes changed: {} (expected {}, got {})".format(rel, expected[:12], actual[:12]))
    return checked


def purpose(path, root=ROOT):
    rel = path.relative_to(root).as_posix()
    if rel in PURPOSES:
        return PURPOSES[rel]
    if rel.startswith("skills/"):
        return "AI 技能 · " + (first_heading(path) or path.parent.name)
    if rel.startswith("docs/"):
        return "方法手册 · " + (first_heading(path) or path.stem)
    if rel.startswith("knowledge/"):
        return "通用知识包 · " + (first_heading(path) or path.stem)
    if rel.startswith("examples/"):
        return "虚构示例 · " + (first_heading(path) or path.name)
    if rel.startswith("profile/"):
        return "个人事实层 · " + path.name
    if rel.startswith("cv/"):
        if path.suffix == ".yaml":
            return "简历内容源 · " + path.name
        if path.suffix == ".tpl":
            return "简历 HTML/CSS 版本模板 · " + path.name
        if path.suffix in {".html", ".pdf"}:
            return "简历构建产物 · " + path.name
        if path.suffix == ".py":
            return "简历构建/校验工具 · " + path.name
        return "简历工程文件 · " + path.name
    if rel.startswith("roles/"):
        return "岗位材料 · " + (first_heading(path) or path.name)
    if rel.startswith("projects/"):
        return "项目事实卡 · " + (first_heading(path) or path.name)
    if rel.startswith("interviews/"):
        return "练习与复盘 · " + (first_heading(path) or path.name)
    if rel.startswith("sources/"):
        return "来源与原件说明 · " + (first_heading(path) or path.name)
    if path.suffix == ".md":
        return first_heading(path) or path.stem
    if path.suffix == ".py":
        return "Python 工具 · " + path.name
    if path.suffix in {".yaml", ".yml"}:
        return "结构化配置 · " + path.name
    if path.suffix == ".json":
        return "机器可读数据 · " + path.name
    if path.suffix in {".sh", ".ps1"}:
        return "脚本 · " + path.name
    if path.suffix in {".pdf", ".doc", ".docx", ".pptx", ".xlsx"}:
        return "二进制材料或交付物 · " + path.name
    if path.suffix in {".png", ".jpg", ".jpeg", ".svg", ".webp"}:
        return "图片或预览 · " + path.name
    if path.name in {".gitignore", ".gitattributes"}:
        return "仓库忽略与字节保护配置"
    return "文件 · " + path.name


def first_heading(path):
    try:
        for line in read_text(path).splitlines():
            stripped = line.strip()
            if not stripped.startswith("#"):
                continue
            if stripped.startswith("#!"):  # shebang, not a heading
                continue
            title = stripped.lstrip("#").strip()
            if not title or re.fullmatch(r"[-=_*#~`\s]+", title):
                continue
            return title
    except OSError:
        pass
    return None


def build_catalog(root=ROOT):
    files = iter_files(root)
    paths = set(files) | {root / "maintenance" / "FILE_INDEX.md"}
    paths = sorted(paths, key=lambda p: p.relative_to(root).as_posix())
    lines = [
        "# 逐文件目录",
        "",
        "由 `python tools/audit_workspace.py --write-index` 自动生成；不要手工编辑。",
        "每个纳入工作区的文件都有一行用途说明；依赖缓存、凭据与本地导出不在其中。",
        "",
    ]
    groups = {}
    for path in paths:
        rel = path.relative_to(root).as_posix()
        group = rel.split("/", 1)[0] if "/" in rel else "根目录"
        groups.setdefault(group, []).append(path)
    order = ["根目录"] + sorted(g for g in groups if g != "根目录")
    for group in order:
        lines.extend(["## " + group, "", "| 文件 | 用途 |", "|---|---|"])
        for path in groups[group]:
            rel = path.relative_to(root).as_posix()
            label = rel.replace("|", "\\|")
            note = purpose(path, root).replace("|", "／").replace("\n", " ")
            target = "../" + rel.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
            lines.append("| [{}](<{}>) | {} |".format(label, target, note))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def audit(root=ROOT, strict=False):
    errors = []
    warnings = []

    for rel in REQUIRED:
        if not (root / rel).is_file():
            errors.append("Missing required file: " + rel)

    files = iter_files(root)
    checked_links = check_links(root, files, errors)
    check_secrets(files, errors)
    frozen_checked = check_frozen(root, errors, warnings)
    demo_root = root / "examples" / "demo"
    if (demo_root / "FROZEN.json").is_file():
        frozen_checked += check_frozen(demo_root, errors, warnings)

    # Check the generated index if it exists (or if --write-index was just used).
    index = root / "maintenance" / "FILE_INDEX.md"
    if index.is_file():
        expected = build_catalog(root)
        actual = read_text(index).replace("\r\n", "\n")
        if actual != expected:
            errors.append("maintenance/FILE_INDEX.md is stale; run with --write-index")
    else:
        errors.append("Missing maintenance/FILE_INDEX.md; run with --write-index")

    # Placeholder warnings are intentionally non-blocking: a fresh workspace has them.
    placeholders = 0
    for rel in ["README.md", "CURRENT.md", "ROADMAP.md", "profile/MASTER_FACTS.md",
                "profile/EVIDENCE_LEDGER.md", "profile/STYLE_GUIDE.md", "profile/TBD.md"]:
        path = root / rel
        if path.is_file():
            placeholders += len(PLACEHOLDER_RE.findall(read_text(path)))
    if placeholders:
        warnings.append("{} template placeholder(s) remain in the main entry/profile files; fill them in as you go.".format(placeholders))

    if errors:
        for message in errors:
            print("FAIL: " + message)
    for message in warnings:
        print("WARN: " + message)
    if errors or (strict and warnings):
        print("AUDIT FAILED: {} error(s), {} warning(s)".format(len(errors), len(warnings)))
        return 1
    print("AUDIT PASSED: {} files, {} Markdown links checked, {} frozen hashes verified, {} warning(s)".format(
        len(files), checked_links, frozen_checked, len(warnings)))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a job-search workspace.")
    parser.add_argument("--write-index", action="store_true", help="regenerate maintenance/FILE_INDEX.md before auditing")
    parser.add_argument("--strict", action="store_true", help="treat placeholder warnings as errors")
    args = parser.parse_args(argv)

    if args.write_index:
        (ROOT / "maintenance").mkdir(parents=True, exist_ok=True)
        with open(INDEX, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(build_catalog(ROOT))
        print("Wrote " + str(INDEX))
    return audit(ROOT, strict=args.strict)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
