#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build, version and freeze an A4 resume: YAML -> HTML -> PDF.

Commands
--------
  build         validate YAML, render HTML and (when a Chromium browser is
                available) print the HTML to an A4 PDF, then verify page count,
                A4 size and optional required text.
  new-version   copy a version's YAML + template to a new version.
  freeze        record SHA-256 hashes of sources + deliverables in FROZEN.json
                (and the human-readable FROZEN.md).
  check-frozen  verify all recorded hashes and rebuild frozen HTML in memory.
  check-pdf     inspect an existing PDF: pages, A4 size, extractable text.

Dependencies: Python 3.9+, PyYAML.  Optional: pypdf (or pdftotext) for text
checks; Chrome / Edge / Chromium (or CHROME_BIN) for PDF output.  No other
third-party packages are imported.

Exit codes: 0 success / checks passed; 1 validation, build or check error;
2 argparse usage error; 3 HTML was written but PDF was skipped because no
browser was found (re-run with --html-only to accept HTML-only explicitly).
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from build_resume_html import (  # noqa: E402
    DEFAULT_LABELS,
    VERSION_RE,
    PLACEHOLDER_RE,
    ResumeError,
    check_frozen_before_write,
    fail,
    get_frozen_entry,
    language_of,
    load_content,
    load_frozen_manifest,
    relative_posix,
    render_html,
    save_frozen_manifest,
    sha256_file,
    validate_data,
    version_of,
    write_bytes_atomic,
    write_text_atomic,
)


DEFAULT_PROJECT_ROOT = _TOOLS_DIR.parent
A4_WIDTH_PT = 595.28
A4_HEIGHT_PT = 841.89
A4_TOLERANCE_PT = 2.0
PDF_TIMEOUT_SECONDS = 120
STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


# ---------------------------------------------------------------------------
# Small CLI helpers
# ---------------------------------------------------------------------------


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _display(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("必须是正整数，当前为 {!r}".format(value))
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是正整数，当前为 {!r}".format(value))
    return number


def _resolve_project_root(value: Optional[Path]) -> Path:
    root = Path(value).expanduser().resolve() if value else DEFAULT_PROJECT_ROOT.resolve()
    if not root.is_dir():
        fail("项目根目录不存在：{}".format(root))
    return root


def _normalize_lang(value: str) -> str:
    lang = str(value or "").strip().lower()
    if lang not in DEFAULT_LABELS:
        fail("语言必须是 zh 或 en（当前：{!r}）".format(value))
    return lang


def _check_version(value: Optional[str]) -> str:
    version = str(value or "").strip()
    if not VERSION_RE.match(version):
        fail(
            "版本号必须是 1–40 位的字母、数字、点、下划线或连字符，"
            "并以字母或数字开头（当前：{!r}）".format(value)
        )
    return version


def _read_text(path: Path, label: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        fail("无法读取{} {}：{}".format(label, path, exc))


def _paths_for(root: Path, lang: str, version: str) -> Dict[str, Path]:
    return {
        "content": root / "content" / "resume_{}_{}.yaml".format(lang, version),
        "template": root / "templates" / "resume_{}_{}.html.tpl".format(lang, version),
        "html": root / "deliverables" / "resume_{}_{}.html".format(lang, version),
        "pdf": root / "deliverables" / "resume_{}_{}.pdf".format(lang, version),
    }


def _confirm_content_version(data: Dict[str, Any], expected: str, path: Path) -> None:
    actual = version_of(data)
    if actual != expected:
        fail(
            "{} 中的 resume_version={!r} 与请求的版本 {!r} 不一致；"
            "请确认文件与 --version 对应".format(path, actual, expected)
        )


# ---------------------------------------------------------------------------
# Browser discovery and PDF printing
# ---------------------------------------------------------------------------


def _browser_candidates() -> List[Path]:
    candidates: List[Path] = []
    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "microsoft-edge-stable",
        "chrome",
        "msedge",
    ):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    if os.name == "nt":
        for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_name)
            if not base:
                continue
            root = Path(base)
            candidates.extend(
                [
                    root / "Google" / "Chrome" / "Application" / "chrome.exe",
                    root / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                    root / "Chromium" / "Application" / "chrome.exe",
                ]
            )
    elif sys.platform == "darwin":
        candidates.extend(
            [
                Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/bin/google-chrome"),
                Path("/usr/bin/google-chrome-stable"),
                Path("/usr/bin/chromium"),
                Path("/usr/bin/chromium-browser"),
                Path("/snap/bin/chromium"),
            ]
        )

    seen = set()
    unique: List[Path] = []
    for candidate in candidates:
        key = str(candidate).lower() if os.name == "nt" else str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def find_browser(explicit: Optional[str] = None) -> Optional[str]:
    """Return a browser executable, or None when none can be found.

    Search order: --browser, CHROME_BIN, PATH command names, common install
    locations (Windows/macOS/Linux).  An invalid --browser is an error; an
    invalid CHROME_BIN only produces a warning before auto-detection.
    """
    if explicit:
        value = str(explicit).strip().strip('"')
        path = Path(value).expanduser()
        if not path.is_file():
            fail("--browser 指定的浏览器不存在：{}".format(explicit))
        return str(path.resolve())
    env_value = os.environ.get("CHROME_BIN", "").strip().strip('"')
    if env_value:
        env_path = Path(env_value).expanduser()
        if env_path.is_file():
            return str(env_path.resolve())
        print(
            "警告：环境变量 CHROME_BIN 指向的文件不存在：{}；继续自动查找。".format(
                env_value
            ),
            file=sys.stderr,
        )
    for candidate in _browser_candidates():
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def _remove_tree(path: Path) -> bool:
    """Best-effort rmtree with a few retries for Windows file locks."""
    path = Path(path)
    for attempt in range(6):
        if not path.exists():
            return True
        try:
            shutil.rmtree(str(path))
            return True
        except OSError:
            time.sleep(0.35 * (attempt + 1))
    return not path.exists()


def _run_browser_once(
    browser: str,
    headless_flag: str,
    html_path: Path,
    pdf_path: Path,
    attempt_dir: Path,
) -> Tuple[bool, str]:
    """Invoke a Chromium browser once; return (ok, diagnostic)."""
    attempt_dir = Path(attempt_dir)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = attempt_dir / "profile"
    cache_dir = attempt_dir / "cache"
    crash_dir = attempt_dir / "crash"
    tmp_dir = attempt_dir / "tmp"
    for directory in (profile_dir, cache_dir, crash_dir, tmp_dir):
        directory.mkdir(parents=True, exist_ok=True)

    args = [
        browser,
        headless_flag,
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-sync",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-crash-reporter",
        "--disable-breakpad",
        "--metrics-recording-only",
        "--hide-scrollbars",
        "--no-pdf-header-footer",
        "--user-data-dir={}".format(profile_dir),
        "--disk-cache-dir={}".format(cache_dir),
        "--crash-dumps-dir={}".format(crash_dir),
        "--print-to-pdf={}".format(pdf_path),
        Path(html_path).resolve().as_uri(),
    ]
    env = os.environ.copy()
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMPDIR"] = str(tmp_dir)
    kwargs: Dict[str, Any] = {
        "cwd": str(attempt_dir),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": PDF_TIMEOUT_SECONDS,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        completed = subprocess.run(args, **kwargs)
    except subprocess.TimeoutExpired:
        return False, "浏览器渲染超时（{} 秒）".format(PDF_TIMEOUT_SECONDS)
    except OSError as exc:
        return False, "无法启动浏览器 {}：{}".format(browser, exc)

    stderr_text = completed.stderr.decode("utf-8", errors="replace") if completed.stderr else ""
    tail = " | ".join(
        line.strip() for line in stderr_text.strip().splitlines()[-4:] if line.strip()
    )
    if completed.returncode != 0:
        message = "浏览器退出码 {}（{}）".format(completed.returncode, browser)
        if tail:
            message += "；输出：" + tail[:900]
        return False, message
    if not Path(pdf_path).is_file() or Path(pdf_path).stat().st_size == 0:
        message = "浏览器退出码 0，但没有生成 PDF（{}）".format(browser)
        if tail:
            message += "；输出：" + tail[:900]
        return False, message
    return True, ""


def _print_pdf_with_browser(
    browser: str, html_path: Path, pdf_path: Path, run_dir: Path
) -> None:
    """Try --headless=new, then fall back to legacy --headless once."""
    first_ok, first_message = _run_browser_once(
        browser, "--headless=new", html_path, pdf_path, Path(run_dir) / "attempt-new"
    )
    if first_ok:
        return
    try:
        Path(pdf_path).unlink(missing_ok=True)
    except OSError:
        pass
    if "超时" in first_message:
        fail("浏览器渲染 PDF 失败：{}".format(first_message))
    second_ok, second_message = _run_browser_once(
        browser, "--headless", html_path, pdf_path, Path(run_dir) / "attempt-old"
    )
    if second_ok:
        return
    fail(
        "浏览器渲染 PDF 失败：{}\n"
        "已尝试 --headless=new 与 --headless。HTML 已生成，可手动打开并打印为 PDF；"
        "也可用 --browser 指定其他 Chrome / Edge / Chromium 可执行文件。".format(
            second_message or first_message
        )
    )


# ---------------------------------------------------------------------------
# PDF inspection / validation (pypdf optional; structure fallback)
# ---------------------------------------------------------------------------


def _contains_text(text: str, needle: str) -> bool:
    if needle in text:
        return True
    return re.sub(r"\s+", "", needle) in re.sub(r"\s+", "", text)


def inspect_pdf(pdf_path: Path, want_text: bool = False) -> Dict[str, Any]:
    """Return pages, page sizes (pt), extractor and optional extracted text.

    pypdf is used when importable.  Otherwise page count and MediaBox sizes are
    read from the PDF structure produced by headless Chromium (no third-party
    dependency); pdftotext is used for text if present.  The structural
    fallback is deliberately not a general scanned-PDF parser.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        fail("找不到 PDF：{}".format(pdf_path))
    try:
        data = pdf_path.read_bytes()
    except OSError as exc:
        fail("无法读取 PDF {}：{}".format(pdf_path, exc))
    if not data.startswith(b"%PDF-"):
        fail("{} 不是有效的 PDF（缺少 %PDF- 文件头）".format(pdf_path))

    info: Dict[str, Any] = {
        "pages": None,
        "sizes": [],
        "text": None,
        "extractor": None,
        "source": "structure",
        "warnings": [],
    }

    reader = None
    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(str(pdf_path))
        info["pages"] = len(reader.pages)
        info["sizes"] = [
            (float(page.mediabox.width), float(page.mediabox.height))
            for page in reader.pages
        ]
        info["source"] = "pypdf"
    except ImportError:
        reader = None
    except Exception as exc:  # pypdf exists but could not parse the file
        info["warnings"].append("pypdf 读取失败，改用文件结构解析：{}".format(exc))
        reader = None

    if info["pages"] is None:
        info["pages"] = len(re.findall(rb"/Type\s*/Page\b", data))
        sizes: List[Tuple[float, float]] = []
        for match in re.finditer(
            rb"/MediaBox\s*\[\s*([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s*\]",
            data,
        ):
            x0, y0, x1, y1 = (float(value) for value in match.groups())
            sizes.append((x1 - x0, y1 - y0))
        info["sizes"] = sizes

    if want_text:
        if reader is not None:
            try:
                plain_pages: List[str] = []
                layout_pages: List[str] = []
                for page in reader.pages:
                    plain = page.extract_text() or ""
                    plain_pages.append(plain)
                    try:
                        layout = page.extract_text(extraction_mode="layout") or ""
                    except (TypeError, ValueError):
                        layout = ""
                    layout_pages.append(layout if layout.strip() else plain)
                info["text_plain"] = "\n".join(plain_pages)
                # Layout mode follows the visual reading order across positioned /
                # flex boxes; plain mode is kept as a fallback for required-text checks.
                info["text"] = "\n".join(layout_pages)
                info["extractor"] = "pypdf"
            except Exception as exc:
                info["warnings"].append("pypdf 文本抽取失败：{}".format(exc))
        if info["text"] is None:
            pdftotext = shutil.which("pdftotext")
            if pdftotext:
                try:
                    completed = subprocess.run(
                        [pdftotext, "-layout", str(pdf_path), "-"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=60,
                    )
                    if completed.returncode == 0:
                        info["text"] = completed.stdout.decode("utf-8", errors="replace")
                        info["extractor"] = "pdftotext"
                    else:
                        info["warnings"].append("pdftotext 文本抽取失败")
                except Exception as exc:
                    info["warnings"].append("pdftotext 文本抽取失败：{}".format(exc))
    return info


def validate_pdf(
    pdf_path: Path,
    expect_pages: Optional[int] = None,
    require_text: Optional[Sequence[str]] = None,
    want_text: bool = False,
) -> Dict[str, Any]:
    """Check page count, A4 size and optional extractable text; return info."""
    require_text = [text for text in (require_text or []) if text]
    info = inspect_pdf(pdf_path, want_text=bool(require_text) or want_text)
    pages = info["pages"]
    if not isinstance(pages, int) or pages <= 0:
        fail(
            "无法从 PDF 解析页数（{}）；文件可能损坏，或不是由 Chromium 系浏览器导出。".format(
                pdf_path
            )
        )
    if not info.get("sizes"):
        fail(
            "无法从 PDF 解析页面尺寸，不能确认是 A4 纵向；请重新生成 PDF，"
            "或用人眼检查后再决定是否冻结/交付。"
        )
    for index, (width, height) in enumerate(info["sizes"], 1):
        if (
            abs(width - A4_WIDTH_PT) > A4_TOLERANCE_PT
            or abs(height - A4_HEIGHT_PT) > A4_TOLERANCE_PT
        ):
            fail(
                "第 {} 页尺寸为 {:.2f} × {:.2f} pt，不是 A4 纵向（{:.2f} × {:.2f} pt）".format(
                    index, width, height, A4_WIDTH_PT, A4_HEIGHT_PT
                )
            )
    if expect_pages is not None and pages != expect_pages:
        fail(
            "PDF 实际为 {} 页，与 --expect-pages {} 不符。\n"
            "请检查 YAML 内容长度或每页密度；不要通过压缩字号强行塞页。".format(
                pages, expect_pages
            )
        )
    if require_text:
        if info.get("text") is None:
            fail(
                "无法执行 --require-text 文本检查：当前 Python 没有 pypdf，"
                "也未找到 pdftotext。\n"
                "请改用安装了 pypdf 的 Python 运行 `check-pdf`（它与 PyYAML 可分开安装），"
                "或移除 --require-text。"
            )
        candidates = [
            candidate
            for candidate in (info.get("text"), info.get("text_plain"))
            if candidate
        ]
        missing = [
            text
            for text in require_text
            if not any(_contains_text(candidate, text) for candidate in candidates)
        ]
        if missing:
            fail(
                "PDF 可抽取文本中缺少以下内容：\n  - {}\n"
                "页数：{}；文本抽取器：{}。\n"
                "请确认字体能输出可检索文字，且这些文字确实渲染进了 PDF。".format(
                    "\n  - ".join(repr(text) for text in missing),
                    pages,
                    info.get("extractor") or "unknown",
                )
            )
    return info


def _pdf_size_summary(info: Dict[str, Any]) -> str:
    if info.get("sizes"):
        width, height = info["sizes"][0]
        if all(
            abs(width - A4_WIDTH_PT) <= A4_TOLERANCE_PT
            and abs(height - A4_HEIGHT_PT) <= A4_TOLERANCE_PT
            for width, height in info["sizes"]
        ):
            return "A4 纵向（{:.2f} × {:.2f} pt）× {} 页".format(
                info["sizes"][0][0], info["sizes"][0][1], info["pages"]
            )
        return "页面尺寸：{}".format(
            "、".join(
                "{:.1f}×{:.1f}pt".format(width, height)
                for width, height in info["sizes"]
            )
        )
    return "{} 页（页面尺寸未能解析）".format(info["pages"])


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _read_template(path: Path) -> str:
    return _read_text(path, "模板")


def cmd_build(args: argparse.Namespace) -> int:
    root = _resolve_project_root(args.project_root)
    lang = _normalize_lang(args.lang)
    version = _check_version(args.version)
    defaults = _paths_for(root, lang, version)
    content_path = Path(args.content).expanduser().resolve() if args.content else defaults["content"]
    template_path = Path(args.template).expanduser().resolve() if args.template else defaults["template"]

    if not content_path.is_file():
        fail(
            "找不到内容源：{}\n"
            "请确认 --project-root / --lang / --version，或先用 new-version 复制已有版本。".format(
                content_path
            )
        )
    if not template_path.is_file():
        fail(
            "找不到版本模板：{}\n"
            "每个版本都要有对应的模板；请用 new-version 从上一版本复制 YAML 与模板。".format(
                template_path
            )
        )

    data = load_content(content_path)
    _confirm_content_version(data, version, content_path)
    template_text = _read_template(template_path)
    rendered = render_html(data, template_text)
    placeholders = len(PLACEHOLDER_RE.findall(rendered))
    if placeholders:
        message = "检测到 {} 处 [待填写：…] 占位符".format(placeholders)
        if args.strict:
            fail(
                message
                + "；--strict 要求先替换全部占位内容再构建。请完成内容后重试。"
            )
        print("警告：" + message + "；投递前请全部替换（可用 --strict 强制检查）。")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (root / "deliverables").resolve()
    )
    stem = args.stem.strip() if args.stem else "resume_{}_{}".format(lang, version)
    if not STEM_RE.match(stem):
        fail("--stem 只能包含字母、数字、点、下划线和连字符，并以字母或数字开头")
    html_path = output_dir / (stem + ".html")
    pdf_path = output_dir / (stem + ".pdf")
    target_paths = [html_path] if args.html_only else [html_path, pdf_path]

    warnings = check_frozen_before_write(
        root,
        data,
        content_path,
        template_path,
        target_paths,
        allow_overwrite=args.allow_overwrite,
    )
    for warning in warnings:
        print("警告：" + warning)

    write_text_atomic(html_path, rendered)
    print("已生成 HTML：{}（{} 字节）".format(_display(html_path), len(rendered.encode("utf-8"))))
    if args.allow_overwrite:
        print(
            "注意：本次使用了 --allow-overwrite；如覆盖了冻结交付物，FROZEN.json 中的校验值可能已过期。"
        )
    if args.html_only:
        print("已按 --html-only 跳过 PDF。")
        return 0

    browser = find_browser(args.browser)
    if browser is None:
        sys.stderr.write(
            "未找到可用的 Chromium 系浏览器（Chrome / Edge / Chromium）。\n"
            "HTML 已生成：{}\n"
            "PDF 未生成。可任选其一：\n"
            "  1. 设置环境变量 CHROME_BIN 指向浏览器可执行文件，或用 --browser 指定路径后重跑；\n"
            "  2. 用浏览器打开上面的 HTML，手动打印为 PDF（A4、默认边距、关闭页眉页脚、开启背景图形）；\n"
            "  3. 如果只需要 HTML，显式加 --html-only，脚本会以退出码 0 结束。\n".format(
                _display(html_path)
            )
        )
        return 3

    temp_parent: Optional[Path] = None
    if args.temp_dir:
        temp_parent = Path(args.temp_dir).expanduser().resolve()
        temp_parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        tempfile.mkdtemp(
            prefix="resume-render-",
            dir=str(temp_parent) if temp_parent else None,
        )
    )
    pdf_temp = run_dir / "output.pdf"
    try:
        _print_pdf_with_browser(browser, html_path, pdf_temp, run_dir)
        try:
            info = validate_pdf(
                pdf_temp,
                expect_pages=args.expect_pages,
                require_text=args.require_text,
                want_text=False,
            )
        except ResumeError as exc:
            fail(
                "PDF 已生成到临时目录，但未通过检查：{}\n"
                "HTML 已保留：{}；PDF 未写入交付目录。".format(exc, _display(html_path))
            )
        write_bytes_atomic(pdf_path, pdf_temp.read_bytes())
        print("已生成 PDF：{}".format(_display(pdf_path)))
        print("PDF 检查：{}；浏览器：{}".format(_pdf_size_summary(info), browser))
        if args.require_text:
            print(
                "文本检查：通过（{} 项，抽取器：{}）".format(
                    len(args.require_text), info.get("extractor") or "unknown"
                )
            )
        for warning in info.get("warnings", []):
            print("提示：" + warning)
        if not info.get("sizes"):
            print("提示：未能从 PDF 结构解析页面尺寸，请人工确认是 A4 纵向。")
        return 0
    finally:
        if not _remove_tree(run_dir):
            sys.stderr.write(
                "警告：临时目录未能完全清理，请手动删除：{}\n".format(run_dir)
            )


# ---------------------------------------------------------------------------
# new-version
# ---------------------------------------------------------------------------


def _replace_top_level_scalar(text: str, key: str, value: str, path: Path) -> str:
    pattern = re.compile(r"(?m)^" + re.escape(key) + r":[ \t]*[^\n]*$")
    matches = pattern.findall(text)
    if len(matches) != 1:
        fail(
            "{} 中必须恰好有一个顶层 `{}:` 字段（当前 {} 个），无法自动改名。".format(
                path, key, len(matches)
            )
        )
    return pattern.sub("{}: {}".format(key, value), text, count=1)


def cmd_new_version(args: argparse.Namespace) -> int:
    root = _resolve_project_root(args.project_root)
    from_lang = _normalize_lang(args.from_lang)
    to_lang = _normalize_lang(args.lang if args.lang else args.from_lang)
    from_version = _check_version(args.from_version)
    to_version = _check_version(args.to_version)
    if from_lang == to_lang and from_version == to_version:
        fail("源版本与目标版本相同；请指定新的 --to-version（例如 v0.2）")

    src_content = root / "content" / "resume_{}_{}.yaml".format(from_lang, from_version)
    src_template = root / "templates" / "resume_{}_{}.html.tpl".format(from_lang, from_version)
    dst_content = root / "content" / "resume_{}_{}.yaml".format(to_lang, to_version)
    dst_template = root / "templates" / "resume_{}_{}.html.tpl".format(to_lang, to_version)
    if not src_content.is_file():
        fail("找不到源内容：{}".format(src_content))
    if not src_template.is_file():
        fail("找不到源模板：{}".format(src_template))
    for destination in (dst_content, dst_template):
        if destination.exists():
            fail(
                "目标文件已存在：{}\n"
                "请换一个版本号；不要覆盖已有版本。".format(destination)
            )
    manifest = load_frozen_manifest(root)
    if get_frozen_entry(manifest, to_version, to_lang) is not None:
        fail(
            "目标版本 {}（{}）已在冻结清单中；请换一个新的版本号。".format(
                to_version, to_lang
            )
        )

    source_data = load_content(src_content)
    validate_data(source_data)
    original_text = _read_text(src_content, "内容源")
    new_text = _replace_top_level_scalar(
        original_text, "resume_version", to_version, src_content
    )
    new_text = _replace_top_level_scalar(new_text, "language", to_lang, src_content)

    dst_content.parent.mkdir(parents=True, exist_ok=True)
    dst_template.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(dst_content, new_text)
    created = [dst_content]
    try:
        write_bytes_atomic(dst_template, src_template.read_bytes())
        created.append(dst_template)
        copied = load_content(dst_content)
        validate_data(copied)
        if version_of(copied) != to_version or language_of(copied) != to_lang:
            fail("新版本的版本号或语言未能正确写入")
    except BaseException:
        for path in created:
            try:
                path.unlink()
            except OSError:
                pass
        raise

    script = _display(Path(__file__).resolve())
    root_display = _display(root)
    print("已创建新版本 {}（{}）：".format(to_version, to_lang))
    print("  {}".format(_display(dst_content)))
    print("  {}".format(_display(dst_template)))
    print("")
    print("下一步：编辑新 YAML，然后构建：")
    print(
        "  python {} build --project-root {} --version {} --lang {}".format(
            script, root_display, to_version, to_lang
        )
    )
    print("检查通过后冻结：")
    print(
        "  python {} freeze --project-root {} --version {} --lang {}".format(
            script, root_display, to_version, to_lang
        )
    )
    return 0


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


def _entry_hashes_match(existing: Dict[str, Any], candidate: Dict[str, Any]) -> bool:
    return (
        existing.get("content") == candidate.get("content")
        and existing.get("template") == candidate.get("template")
        and existing.get("deliverables") == candidate.get("deliverables")
    )


def cmd_freeze(args: argparse.Namespace) -> int:
    root = _resolve_project_root(args.project_root)
    lang = _normalize_lang(args.lang)
    version = _check_version(args.version)
    paths = _paths_for(root, lang, version)
    for key, label in (
        ("content", "内容源"),
        ("template", "模板"),
        ("html", "HTML 交付物"),
        ("pdf", "PDF 交付物"),
    ):
        if not paths[key].is_file():
            fail(
                "冻结前需要{}已存在：{}\n请先完成 build 并检查输出。".format(
                    label, paths[key]
                )
            )

    data = load_content(paths["content"])
    _confirm_content_version(data, version, paths["content"])
    rendered = render_html(data, _read_template(paths["template"]))
    placeholders = len(PLACEHOLDER_RE.findall(rendered))
    if placeholders:
        fail(
            "仍有 {} 处 [待填写：…] 占位符，不能冻结；请先替换全部占位内容并重新 build。".format(
                placeholders
            )
        )
    html_bytes = paths["html"].read_bytes()
    if html_bytes != rendered.encode("utf-8"):
        fail(
            "现有 HTML 与当前 YAML / 模板的重建结果不一致：{}\n"
            "请先重新运行 build，再执行 freeze。".format(paths["html"])
        )
    info = validate_pdf(paths["pdf"], want_text=False)
    if not info.get("sizes"):
        print("提示：未能解析 PDF 页面尺寸；冻结仅记录字节校验值，请人工确认 A4。")

    try:
        rel_content = relative_posix(paths["content"], root)
        rel_template = relative_posix(paths["template"], root)
        rel_html = relative_posix(paths["html"], root)
        rel_pdf = relative_posix(paths["pdf"], root)
    except ValueError as exc:
        fail("待冻结文件不在项目根 {} 下，无法写入 FROZEN.json：{}".format(root, exc))

    candidate = {
        "version": version,
        "language": lang,
        "frozen_at": datetime.date.today().isoformat(),
        "content": {"path": rel_content, "sha256": sha256_file(paths["content"])},
        "template": {"path": rel_template, "sha256": sha256_file(paths["template"])},
        "deliverables": [
            {"path": rel_html, "sha256": sha256_file(paths["html"])},
            {"path": rel_pdf, "sha256": sha256_file(paths["pdf"])},
        ],
    }

    manifest = load_frozen_manifest(root)
    existing = get_frozen_entry(manifest, version, lang)
    if existing is not None:
        if _entry_hashes_match(existing, candidate):
            print(
                "版本 {}（{}）已处于冻结状态，校验值一致，无需修改。".format(
                    version, lang
                )
            )
            return 0
        if not args.allow_overwrite:
            fail(
                "版本 {}（{}）已在 FROZEN.json 中冻结，且当前源文件或交付物与记录不一致。\n"
                "不要改写已冻结版本；请用 new-version 新建版本后再改。\n"
                "如确需修复冻结记录，可显式加 --allow-overwrite（会改动 FROZEN.json）。".format(
                    version, lang
                )
            )
        print(
            "警告：按 --allow-overwrite 更新已冻结版本 {}（{}）的校验值。".format(
                version, lang
            )
        )
        entries = [
            candidate
            if (item.get("version") == version and item.get("language") == lang)
            else item
            for item in manifest["frozen"]
        ]
        manifest = {"schema": manifest["schema"], "frozen": entries}
    else:
        manifest["frozen"].append(candidate)

    save_frozen_manifest(root, manifest)
    print("已冻结 {}（{}），并更新：".format(version, lang))
    print("  {}".format(_display(root / "FROZEN.json")))
    print("  {}".format(_display(root / "FROZEN.md")))
    print("  - 内容源：{}".format(candidate["content"]["path"]))
    print("  - 模板：{}".format(candidate["template"]["path"]))
    for deliverable in candidate["deliverables"]:
        print("  - 交付物：{}".format(deliverable["path"]))
    print("后续 build 默认拒绝覆盖冻结交付物或修改冻结源；验证复现请用 --output-dir 指向临时目录。")
    return 0


# ---------------------------------------------------------------------------
# check-frozen
# ---------------------------------------------------------------------------


def cmd_check_frozen(args: argparse.Namespace) -> int:
    root = _resolve_project_root(args.project_root)
    manifest_path = root / "FROZEN.json"
    if not manifest_path.is_file():
        print("未找到 {}；没有冻结版本可校验。".format(_display(manifest_path)))
        return 0
    manifest = load_frozen_manifest(root)
    entries = manifest.get("frozen", [])
    if not entries:
        print("FROZEN.json 中没有已冻结版本。")
        return 0

    errors: List[str] = []
    for entry in entries:
        version = entry["version"]
        lang = entry["language"]
        print("== 检查 {}（{}） ==".format(version, lang))
        source_paths: Dict[str, Path] = {}
        for source_key, label in (("content", "内容源"), ("template", "模板")):
            recorded = entry[source_key]
            path = root / recorded["path"]
            source_paths[source_key] = path
            if not path.is_file():
                errors.append("{} 缺失：{}".format(label, recorded["path"]))
                print("  [FAIL] {} 缺失：{}".format(label, recorded["path"]))
                continue
            actual = sha256_file(path)
            if actual == recorded["sha256"]:
                print("  [ OK ] {} 校验值一致：{}".format(label, recorded["path"]))
            else:
                errors.append("{} 校验值不一致：{}".format(label, recorded["path"]))
                print("  [FAIL] {} 校验值不一致：{}".format(label, recorded["path"]))

        html_deliverable = next(
            (
                item
                for item in entry.get("deliverables", [])
                if item["path"].lower().endswith((".html", ".htm"))
            ),
            None,
        )
        if html_deliverable is not None:
            html_path = root / html_deliverable["path"]
            try:
                if not source_paths["content"].is_file() or not source_paths["template"].is_file():
                    raise ResumeError("源文件缺失，无法重建 HTML")
                rebuilt = render_html(
                    load_content(source_paths["content"]),
                    _read_template(source_paths["template"]),
                )
                if html_path.is_file() and html_path.read_bytes() == rebuilt.encode("utf-8"):
                    print("  [ OK ] HTML 与当前 YAML/模板重建结果逐字节一致")
                else:
                    errors.append(
                        "HTML 与当前 YAML/模板重建结果不一致：{}".format(
                            html_deliverable["path"]
                        )
                    )
                    print(
                        "  [FAIL] HTML 与当前 YAML/模板重建结果不一致：{}".format(
                            html_deliverable["path"]
                        )
                    )
            except (ResumeError, OSError) as exc:
                errors.append("重建 HTML 失败：{}".format(exc))
                print("  [FAIL] 重建 HTML 失败：{}".format(exc))

        for deliverable in entry.get("deliverables", []):
            path = root / deliverable["path"]
            if not path.is_file():
                errors.append("交付物缺失：{}".format(deliverable["path"]))
                print("  [FAIL] 交付物缺失：{}".format(deliverable["path"]))
                continue
            actual = sha256_file(path)
            if actual == deliverable["sha256"]:
                print("  [ OK ] 交付物校验值一致：{}".format(deliverable["path"]))
            else:
                errors.append("交付物校验值不一致：{}".format(deliverable["path"]))
                print("  [FAIL] 交付物校验值不一致：{}".format(deliverable["path"]))

    if errors:
        print("结果：FAIL（{} 个问题）".format(len(errors)))
        return 1
    print("结果：PASS（{} 个冻结版本全部通过）".format(len(entries)))
    return 0


# ---------------------------------------------------------------------------
# check-pdf
# ---------------------------------------------------------------------------


def cmd_check_pdf(args: argparse.Namespace) -> int:
    pdf_path = Path(args.pdf).expanduser().resolve()
    require_text = list(args.require_text or [])
    for text in require_text:
        if not text.strip():
            fail("--require-text 不能为空字符串")
    info = validate_pdf(
        pdf_path,
        expect_pages=args.expect_pages,
        require_text=require_text,
        want_text=True,
    )
    print("PDF：{}".format(_display(pdf_path)))
    print("页数：{}".format(info["pages"]))
    print("页面：{}".format(_pdf_size_summary(info)))
    if not info.get("sizes"):
        print("提示：未能从 PDF 结构解析页面尺寸，无法确认 A4；请人工检查。")
    if info.get("text") is not None:
        print(
            "文本抽取：{}（{} 字符）".format(
                info.get("extractor") or "unknown", len(info["text"])
            )
        )
    else:
        print("文本抽取：不可用（当前 Python 没有 pypdf，且未找到 pdftotext）")
    if require_text:
        print("必含文本：{}/{} 命中".format(len(require_text), len(require_text)))
    for warning in info.get("warnings", []):
        print("提示：" + warning)
    print("结果：PASS")
    return 0


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_resume.py",
        description="简历构建器：YAML → HTML → A4 PDF；新建版本、冻结与校验。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "常用流程（在工作区根目录执行）：\n"
            "  python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2\n"
            "  # 编辑 cv/content/resume_zh_v0.2.yaml\n"
            "  python cv/tools/render_resume.py build --version v0.2 --expect-pages 2\n"
            "  python cv/tools/render_resume.py freeze --version v0.2\n"
            "  python cv/tools/render_resume.py check-frozen\n"
            "验证虚构示例（已冻结，复现请输出到其他目录）：\n"
            "  python cv/tools/render_resume.py build --project-root examples/demo \\\n"
            "    --version v0.1-demo --output-dir repro-demo\n"
            "  python cv/tools/render_resume.py check-frozen --project-root examples/demo\n"
            "  python cv/tools/render_resume.py check-pdf \\\n"
            "    --pdf examples/demo/deliverables/resume_zh_v0.1-demo.pdf --expect-pages 2\n"
            "详见 cv/README.md 与 cv/content/README.md。"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    build = sub.add_parser(
        "build",
        help="校验 YAML → HTML → PDF（缺少浏览器时只生成 HTML 并返回退出码 3）",
        description="构建一个版本的 HTML 与 PDF。",
    )
    build.add_argument("--version", required=True, help="版本号，如 v0.2 或 v0.1-demo")
    build.add_argument("--lang", default="zh", help="语言：zh（默认）或 en")
    build.add_argument("--project-root", type=Path, default=None, help="项目根；默认是本脚本所在的 cv 目录")
    build.add_argument("--content", type=Path, default=None, help="覆盖内容源路径（高级用法）")
    build.add_argument("--template", type=Path, default=None, help="覆盖模板路径（高级用法）")
    build.add_argument("--output-dir", type=Path, default=None, help="输出目录；默认是 <project-root>/deliverables")
    build.add_argument("--stem", default=None, help="输出文件名主干；默认 resume_<lang>_<version>")
    build.add_argument("--browser", default=None, help="Chrome/Edge/Chromium 可执行文件路径；优先于 CHROME_BIN")
    build.add_argument("--temp-dir", type=Path, default=None, help="浏览器临时 profile/缓存的父目录（验证后自动清理其子目录）")
    build.add_argument("--html-only", action="store_true", help="只生成 HTML，不查找浏览器、不生成 PDF")
    build.add_argument("--expect-pages", type=_positive_int, default=None, help="要求 PDF 页数恰好等于该值")
    build.add_argument("--require-text", action="append", default=[], metavar="TEXT", help="要求 PDF 可抽取文本包含该字符串（可重复；需要 pypdf 或 pdftotext）")
    build.add_argument("--strict", action="store_true", help="发现 [待填写：…] 占位符时报错，不写任何输出")
    build.add_argument("--allow-overwrite", action="store_true", help="显式允许覆盖冻结交付物或修改冻结源（破坏冻结校验值，慎用）")
    build.set_defaults(func=cmd_build)

    new_version = sub.add_parser(
        "new-version",
        help="复制 YAML + 模板并改写版本号/语言，建立新版本",
        description="从已有版本复制 YAML 与模板，生成一个新版本；不覆盖已有文件，不冻结新版本。",
    )
    new_version.add_argument("--from-version", required=True, help="源版本号")
    new_version.add_argument("--from-lang", default="zh", help="源语言：zh（默认）或 en")
    new_version.add_argument("--to-version", required=True, help="新版本号")
    new_version.add_argument("--lang", default=None, help="新语言；省略时沿用源语言")
    new_version.add_argument("--project-root", type=Path, default=None, help="项目根；默认是本脚本所在的 cv 目录")
    new_version.set_defaults(func=cmd_new_version)

    freeze = sub.add_parser(
        "freeze",
        help="把当前版本写入 FROZEN.json / FROZEN.md",
        description="校验当前构建可复现后，记录源文件与交付物的 SHA-256，冻结该版本。",
    )
    freeze.add_argument("--version", required=True, help="要冻结的版本号")
    freeze.add_argument("--lang", default="zh", help="语言：zh（默认）或 en")
    freeze.add_argument("--project-root", type=Path, default=None, help="项目根；默认是本脚本所在的 cv 目录")
    freeze.add_argument("--allow-overwrite", action="store_true", help="显式允许更新已冻结版本的校验值（仅用于修复记录）")
    freeze.set_defaults(func=cmd_freeze)

    check_frozen = sub.add_parser(
        "check-frozen",
        help="校验 FROZEN.json 中所有源文件、交付物与 HTML 可复现性",
        description="按 FROZEN.json 校验已冻结版本；不需要浏览器。",
    )
    check_frozen.add_argument("--project-root", type=Path, default=None, help="项目根；默认是本脚本所在的 cv 目录")
    check_frozen.set_defaults(func=cmd_check_frozen)

    check_pdf = sub.add_parser(
        "check-pdf",
        help="检查现有 PDF 的页数、A4 尺寸与可抽取文本",
        description="检查一个已有 PDF。安装 pypdf 的 Python 可做文本抽取；否则仅做页数与 A4 检查。",
    )
    check_pdf.add_argument("--pdf", required=True, type=Path, help="要检查的 PDF 路径")
    check_pdf.add_argument("--expect-pages", type=_positive_int, default=None, help="要求页数恰好等于该值")
    check_pdf.add_argument("--require-text", action="append", default=[], metavar="TEXT", help="要求可抽取文本包含该字符串（可重复）")
    check_pdf.set_defaults(func=cmd_check_pdf)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ResumeError as exc:
        sys.stderr.write("错误：{}\n".format(exc))
        return 1
    except KeyboardInterrupt:
        sys.stderr.write("已取消。\n")
        return 130
    except OSError as exc:
        sys.stderr.write("错误：文件操作失败：{}\n".format(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
