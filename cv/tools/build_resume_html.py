#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate a resume YAML file and render it through a versioned HTML template.

This module is the single place that knows the public resume schema.  The
companion script ``render_resume.py`` imports the validation, rendering and
frozen-manifest helpers defined here.

Design goals:
  * fail closed with readable, path-specific errors instead of silently
    dropping malformed content;
  * keep the schema generic for experienced technical candidates (an ordered
    list of text / entries / skills sections), not tied to an academic CV;
  * never overwrite a frozen deliverable by accident;
  * produce deterministic HTML bytes from YAML + template.

Exit codes: 0 = success, 1 = validation / build / freeze error.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import yaml
except ImportError:  # keep check-pdf usable with a pypdf-only interpreter
    yaml = None  # type: ignore[assignment]


SCHEMA_VERSION = 1
SECTION_KINDS = ("text", "entries", "skills")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
SECTION_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
PLACEHOLDER_RE = re.compile(r"\[待填写[：:]")
TOKEN_NAME_RE = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
TOKEN_NAMES = (
    "LANG",
    "DOCUMENT_TITLE",
    "RESUME_BODY",
    "FOOTER_LEFT_CSS",
    "PAGE_COUNTER_CSS",
)
FROZEN_MANIFEST_NAME = "FROZEN.json"
FROZEN_VIEW_NAME = "FROZEN.md"
MANIFEST_SCHEMA = 1

DEFAULT_LABELS: Dict[str, Dict[str, str]] = {
    "zh": {
        "resume": "简历",
        "separator": "｜",
        "page_format": "第 {current} / {total} 页",
    },
    "en": {
        "resume": "Resume",
        "separator": " | ",
        "page_format": "Page {current} of {total}",
    },
}


class ResumeError(ValueError):
    """A user-facing validation or build error."""


def fail(message: str) -> None:
    raise ResumeError(message)


# ---------------------------------------------------------------------------
# YAML loading and text helpers
# ---------------------------------------------------------------------------


def _construct_unique_mapping(loader: Any, node: Any, deep: bool = False) -> Dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: Dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            fail(
                "YAML 映射的键必须是字符串（第 {} 行）".format(
                    key_node.start_mark.line + 1
                )
            )
        if key in mapping:
            fail(
                "YAML 存在重复键 {!r}（第 {} 行）；请只保留一处".format(
                    key, key_node.start_mark.line + 1
                )
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


YAML_MISSING_MESSAGE = (
    "缺少依赖 PyYAML，无法读取简历 YAML。\n"
    "请用已安装 PyYAML 的 Python 3.9+ 解释器运行，或执行 `pip install PyYAML`。"
)


def _yaml_loader_class() -> Any:
    """Build the duplicate-key-rejecting SafeLoader lazily so imports stay light."""
    if yaml is None:
        fail(YAML_MISSING_MESSAGE)

    class _UniqueKeyLoader(yaml.SafeLoader):
        """SafeLoader that rejects duplicate mapping keys (PyYAML keeps the last)."""

    _UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
    )
    return _UniqueKeyLoader


def load_content(path: Path) -> Dict[str, Any]:
    """Read and parse one YAML content file with duplicate-key detection."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        fail("无法读取内容源 {}：{}".format(path, exc))
    loader = _yaml_loader_class()
    try:
        data = yaml.load(text, Loader=loader)
    except ResumeError:
        raise
    except yaml.YAMLError as exc:
        detail = str(exc).strip().splitlines()
        summary = " / ".join(line.strip() for line in detail[:3])
        fail("YAML 解析失败（{}）：{}".format(path, summary))
    if not isinstance(data, dict):
        fail("YAML 根节点必须是映射（mapping），当前为 {}".format(type(data).__name__))
    return data


_CJK = "\u3400-\u9fff"
# 注意：不包含间隔号 "·"。它常被用作“时间 · 地点”“职位 · 方向”的
# 视觉分隔符，两侧空格有意义；去掉会把 “A · B” 粘成 “A·B”。
_CJK_PUNCT = "，。；：、！？“”‘’（）《》【】—…"


def normalize_text(value: Any) -> str:
    """Collapse whitespace and undo spaces introduced by YAML line folding.

    ``>-`` folds a long Chinese paragraph into a long line with ASCII spaces
    between Chinese characters. Those spaces are removed here so declared
    rich-text phrases still match. Spaces between Latin words are preserved.
    """
    text = str(value)
    text = text.replace("\u00a0", " ").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(
        r"(?<=[{} {}]) +(?=[{} {}])".format(_CJK, _CJK_PUNCT, _CJK, _CJK_PUNCT),
        "",
        text,
    )
    text = re.sub(r"(?<=[，。；：、！？）]) +(?=[A-Za-z0-9])", "", text)
    return text


def version_of(data: Dict[str, Any]) -> str:
    value = data.get("resume_version")
    return value.strip() if isinstance(value, str) else ""


def language_of(data: Dict[str, Any]) -> str:
    value = data.get("language")
    return value.strip().lower() if isinstance(value, str) else ""


def _escaped(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _require_mapping(value: Any, path: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        fail("{} 必须是映射（mapping），当前为 {}".format(path, type(value).__name__))
    return value


def _nonempty_text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        fail("{} 必须是非空字符串".format(path))
    text = normalize_text(value)
    if not text:
        fail("{} 不能为空".format(path))
    return text


def _optional_text(mapping: Dict[str, Any], key: str, path: str) -> Optional[str]:
    if key not in mapping or mapping[key] is None:
        return None
    return _nonempty_text(mapping[key], "{}.{}".format(path, key))


def _check_keys(mapping: Dict[str, Any], allowed: Iterable[str], path: str) -> None:
    allowed_set = set(allowed)
    unknown = [key for key in mapping if key not in allowed_set]
    if unknown:
        fail(
            "{} 含未知字段：{}；允许字段：{}".format(
                path,
                "、".join(str(key) for key in unknown),
                "、".join(sorted(allowed_set)),
            )
        )


def _normalized_string_list(value: Any, path: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        fail("{} 必须是字符串列表".format(path))
    result: List[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not normalize_text(item):
            fail("{}[{}] 必须是非空字符串".format(path, index))
        result.append(normalize_text(item))
    return result


def _check_rich_lists(mapping: Dict[str, Any], path: str) -> None:
    for key in ("bold", "highlights", "emphasis"):
        if key in mapping:
            _normalized_string_list(mapping.get(key), "{}.{}".format(path, key))


def _check_href(value: Any, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        fail("{} 必须是非空字符串".format(path))
    href = value.strip()
    if any(ch.isspace() for ch in href) or any(ord(ch) < 32 for ch in href):
        fail("{} 不能包含空白或控制字符".format(path))
    lower = href.lower()
    if not lower.startswith(("mailto:", "tel:", "https://", "http://")):
        fail(
            "{} 只允许 mailto:、tel:、http:// 或 https:// 链接，当前为 {!r}".format(
                path, href
            )
        )


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def labels_for(data: Dict[str, Any]) -> Dict[str, str]:
    """Return built-in labels for the YAML language plus optional overrides."""
    language = language_of(data)
    if language not in DEFAULT_LABELS:
        fail("language 必须是 'zh' 或 'en'（当前：{!r}）".format(data.get("language")))
    labels = dict(DEFAULT_LABELS[language])
    raw = data.get("labels")
    if raw is not None:
        overrides = _require_mapping(raw, "labels")
        _check_keys(overrides, labels.keys(), "labels")
        for key, value in overrides.items():
            if not isinstance(value, str) or not value.strip():
                fail("labels.{} 必须是非空字符串".format(key))
            if "\n" in value or "\r" in value:
                fail("labels.{} 必须是单行字符串".format(key))
            labels[key] = value
    page_format = labels["page_format"]
    if "{current}" not in page_format or "{total}" not in page_format:
        fail("labels.page_format 必须同时包含 {current} 与 {total}")
    return labels


def validate_data(data: Dict[str, Any]) -> None:
    """Validate structure, field names and required values.

    Rich-text phrase matching is checked during rendering (where each phrase
    is known to belong to one concrete text block).
    """
    _check_keys(
        data,
        ("schema_version", "resume_version", "language", "meta", "profile", "sections", "labels"),
        "root",
    )
    schema_version = data.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
    ):
        fail(
            "schema_version 必须是整数 {}（本模板只支持该版本）".format(SCHEMA_VERSION)
        )

    if "resume_version" not in data:
        fail("缺少必需字段 root.resume_version（例如 v0.2）")
    version = data.get("resume_version")
    if not isinstance(version, str) or not VERSION_RE.match(version.strip()):
        fail(
            "resume_version 必须是 1–40 位的字母、数字、点、下划线或连字符，"
            "并以字母或数字开头（当前：{!r}）".format(version)
        )

    if "language" not in data:
        fail("缺少必需字段 root.language（zh 或 en）")
    language = language_of(data)
    if language not in DEFAULT_LABELS:
        fail("language 必须是 'zh' 或 'en'（当前：{!r}）".format(data.get("language")))

    meta = data.get("meta")
    if meta is not None:
        meta = _require_mapping(meta, "meta")
        _check_keys(meta, ("title", "disclaimer", "footer_note"), "meta")
        for key in ("title", "disclaimer", "footer_note"):
            if key in meta:
                _nonempty_text(meta[key], "meta.{}".format(key))

    profile = data.get("profile")
    if profile is None:
        fail("缺少必需字段 root.profile")
    profile = _require_mapping(profile, "profile")
    _check_keys(profile, ("name", "headline", "contacts"), "profile")
    _nonempty_text(profile.get("name"), "profile.name")
    _nonempty_text(profile.get("headline"), "profile.headline")
    contacts = profile.get("contacts")
    if not isinstance(contacts, list) or not contacts:
        fail("profile.contacts 必须是非空列表（至少一个联系方式）")
    for index, contact in enumerate(contacts):
        path = "profile.contacts[{}]".format(index)
        contact = _require_mapping(contact, path)
        _check_keys(contact, ("label", "value", "href"), path)
        _nonempty_text(contact.get("value"), path + ".value")
        if "label" in contact and contact["label"] is not None:
            _nonempty_text(contact["label"], path + ".label")
        if "href" in contact and contact["href"] is not None:
            _check_href(contact["href"], path + ".href")

    sections = data.get("sections")
    if not isinstance(sections, list) or not sections:
        fail("sections 必须是非空列表（至少一个版块）")
    seen_ids: Dict[str, int] = {}
    for index, section in enumerate(sections):
        path = "sections[{}]".format(index)
        section = _require_mapping(section, path)
        _check_keys(
            section,
            ("id", "title", "kind", "text", "bold", "highlights", "emphasis", "items", "compact"),
            path,
        )
        _nonempty_text(section.get("title"), path + ".title")
        kind = section.get("kind")
        if kind not in SECTION_KINDS:
            fail(
                "{} .kind 必须是 {} 之一（当前：{!r}）".format(
                    path, " / ".join(SECTION_KINDS), kind
                )
            )
        if "id" in section and section["id"] is not None:
            raw_id = section["id"]
            if not isinstance(raw_id, str) or not SECTION_ID_RE.match(raw_id):
                fail(
                    "{}.id 必须以字母开头，只含字母、数字、下划线和连字符，最长 40 字符".format(
                        path
                    )
                )
            if raw_id in seen_ids:
                fail(
                    "{}.id={!r} 与 sections[{}] 重复".format(
                        path, raw_id, seen_ids[raw_id]
                    )
                )
            seen_ids[raw_id] = index
        if "compact" in section and not isinstance(section["compact"], bool):
            fail("{}.compact 必须是 true 或 false".format(path))

        if kind == "text":
            _nonempty_text(section.get("text"), path + ".text")
            if "items" in section:
                fail("{} 是 text 版块，不使用 items；正文放在 text 字段".format(path))
            _check_rich_lists(section, path)
        elif kind == "entries":
            if "text" in section or any(
                key in section for key in ("bold", "highlights", "emphasis")
            ):
                fail(
                    "{} 是 entries 版块：text / bold / highlights / emphasis 只用于 text 版块或 bullet；"
                    "条目标题用 title，条目内容放在 items".format(path)
                )
            items = section.get("items")
            if not isinstance(items, list) or not items:
                fail("{}.items 必须是非空列表".format(path))
            for item_index, item in enumerate(items):
                item_path = "{}.items[{}]".format(path, item_index)
                item = _require_mapping(item, item_path)
                _check_keys(
                    item,
                    ("heading", "subheading", "meta", "summary", "details", "bullets", "tags"),
                    item_path,
                )
                _nonempty_text(item.get("heading"), item_path + ".heading")
                for key in ("subheading", "meta", "summary", "details"):
                    if key in item and item[key] is not None:
                        _nonempty_text(item[key], "{}.{}".format(item_path, key))
                if "bullets" in item:
                    bullets = item["bullets"]
                    if not isinstance(bullets, list) or not bullets:
                        fail("{}.bullets 必须是非空列表".format(item_path))
                    for bullet_index, bullet in enumerate(bullets):
                        bullet_path = "{}.bullets[{}]".format(item_path, bullet_index)
                        if isinstance(bullet, str):
                            _nonempty_text(bullet, bullet_path)
                            continue
                        bullet = _require_mapping(bullet, bullet_path)
                        _check_keys(
                            bullet,
                            ("lead", "text", "bold", "highlights", "emphasis"),
                            bullet_path,
                        )
                        _nonempty_text(bullet.get("text"), bullet_path + ".text")
                        if "lead" in bullet and bullet["lead"] is not None:
                            _nonempty_text(bullet["lead"], bullet_path + ".lead")
                        _check_rich_lists(bullet, bullet_path)
                if "tags" in item and item["tags"] is not None:
                    tags = _normalized_string_list(item["tags"], item_path + ".tags")
                    if not tags:
                        fail("{}.tags 如果提供，至少包含一个非空字符串".format(item_path))
                has_body = bool(item.get("bullets")) or bool(item.get("summary")) or bool(
                    item.get("details")
                )
                if not has_body:
                    fail(
                        "{}. 至少需要 bullets、summary 或 details 之一；只有标题不足以说明经历".format(
                            item_path
                        )
                    )
        elif kind == "skills":
            if "text" in section or any(
                key in section for key in ("bold", "highlights", "emphasis")
            ):
                fail("{} 是 skills 版块：不要写 text 或格式短语；内容放在 items".format(path))
            items = section.get("items")
            if not isinstance(items, list) or not items:
                fail("{}.items 必须是非空列表".format(path))
            for item_index, item in enumerate(items):
                item_path = "{}.items[{}]".format(path, item_index)
                item = _require_mapping(item, item_path)
                _check_keys(item, ("label", "text"), item_path)
                _nonempty_text(item.get("label"), item_path + ".label")
                _nonempty_text(item.get("text"), item_path + ".text")

    labels_for(data)


# ---------------------------------------------------------------------------
# Rich text rendering
# ---------------------------------------------------------------------------


def rich_html(text: str, mapping: Optional[Dict[str, Any]], path: str) -> str:
    """Escape plain text, then wrap explicitly declared, non-overlapping phrases."""
    normalized = normalize_text(text)
    if not normalized:
        fail("{} 正文为空".format(path))
    mapping = mapping or {}
    specs: List[Tuple[str, str, Optional[str], str]] = []
    seen: Dict[str, str] = {}
    for key, tag, css_class in (
        ("highlights", "span", "metric"),
        ("bold", "strong", None),
        ("emphasis", "em", None),
    ):
        raw_list = mapping.get(key)
        if raw_list is None:
            continue
        if not isinstance(raw_list, list):
            fail("{}.{} 必须是字符串列表".format(path, key))
        for raw in raw_list:
            if not isinstance(raw, str) or not normalize_text(raw):
                fail("{}.{} 含空短语".format(path, key))
            phrase = normalize_text(raw)
            if phrase in seen:
                fail(
                    "{} 的格式短语 {!r} 被重复声明（{} 与 {}）；"
                    "同一短语只应出现在一个格式列表中".format(
                        path, phrase, seen[phrase], key
                    )
                )
            seen[phrase] = key
            specs.append((phrase, tag, css_class, key))

    if not specs:
        return _escaped(normalized)

    occurrences: List[Tuple[int, int, str]] = []
    for phrase, _tag, _css_class, key in specs:
        if phrase not in normalized:
            fail(
                "{} 的 {} 声明了正文中不存在的短语：{!r}；"
                "短语必须原样（或仅差 YAML 折行空白）出现在 text 中".format(
                    path, key, phrase
                )
            )
        start = 0
        while True:
            found = normalized.find(phrase, start)
            if found < 0:
                break
            occurrences.append((found, found + len(phrase), phrase))
            start = found + 1
    occurrences.sort(key=lambda row: (row[0], -(row[1] - row[0])))
    for previous, current in zip(occurrences, occurrences[1:]):
        if current[0] < previous[1]:
            fail(
                "{} 的格式短语互相重叠：{!r} 与 {!r}；"
                "请改成互不重叠、互不嵌套的短语".format(path, previous[2], current[2])
            )

    phrase_styles = {phrase: (tag, css_class) for phrase, tag, css_class, _key in specs}
    pattern = re.compile(
        "|".join(re.escape(phrase) for phrase in sorted(phrase_styles, key=len, reverse=True))
    )
    chunks: List[str] = []
    cursor = 0
    for match in pattern.finditer(normalized):
        chunks.append(_escaped(normalized[cursor : match.start()]))
        phrase = match.group(0)
        tag, css_class = phrase_styles[phrase]
        attr = ' class="{}"'.format(css_class) if css_class else ""
        chunks.append(
            "<{tag}{attr}>{body}</{tag}>".format(
                tag=tag, attr=attr, body=_escaped(phrase)
            )
        )
        cursor = match.end()
    chunks.append(_escaped(normalized[cursor:]))
    return "".join(chunks)


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------


def _css_literal(value: str) -> str:
    """Return a safe double-quoted CSS string, preserving leading/trailing spaces.

    Spaces matter inside page formats such as ``Page {current} of {total}``;
    normalising the literal would collapse them into ``Page1of2``.
    """
    text = re.sub(r"\s+", " ", str(value))
    text = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("<", "\\3c ")
        .replace(">", "\\3e ")
    )
    return '"' + text + '"'


def _css_string(value: str) -> str:
    """Return a safe double-quoted CSS string for a footer value."""
    return _css_literal(normalize_text(value))


def _page_counter_css(page_format: str) -> str:
    if "{current}" not in page_format or "{total}" not in page_format:
        fail("labels.page_format 必须同时包含 {current} 与 {total}")
    pieces = re.split(r"(\{current\}|\{total\})", page_format)
    output: List[str] = []
    for piece in pieces:
        if piece == "{current}":
            output.append("counter(page)")
        elif piece == "{total}":
            output.append("counter(pages)")
        elif piece:
            output.append(_css_literal(piece))
    return " ".join(output)


def _section_ids(sections: Sequence[Dict[str, Any]]) -> List[str]:
    ids: List[str] = []
    used: Dict[str, int] = {}
    for index, section in enumerate(sections):
        raw_id = section.get("id")
        sid = "sec-" + (raw_id if raw_id else "section-{}".format(index + 1))
        if sid in used:
            fail(
                "sections[{}] 自动生成的锚点 {!r} 与 sections[{}] 冲突；"
                "请为本版块显式填写唯一的 id".format(index, sid, used[sid])
            )
        used[sid] = index
        ids.append(sid)
    return ids


def _render_contact(contact: Dict[str, Any], path: str) -> str:
    value = _nonempty_text(contact.get("value"), path + ".value")
    label_html = ""
    if contact.get("label") is not None:
        label = _nonempty_text(contact["label"], path + ".label")
        label_html = '<span class="contact-label">{}</span>'.format(_escaped(label))
    href = contact.get("href")
    if href is not None:
        body = '<a href="{}">{}</a>'.format(_escaped(href.strip()), _escaped(value))
    else:
        body = _escaped(value)
    return "<li>{}{}</li>".format(label_html, body)


def _render_header(profile: Dict[str, Any]) -> str:
    name = _nonempty_text(profile.get("name"), "profile.name")
    headline = _nonempty_text(profile.get("headline"), "profile.headline")
    contacts = profile.get("contacts") or []
    contact_html = "\n".join(
        "        {}".format(_render_contact(contact, "profile.contacts[{}]".format(index)))
        for index, contact in enumerate(contacts)
    )
    return "\n".join(
        [
            '    <header class="hero">',
            '      <div class="hero-main">',
            "        <h1>{}</h1>".format(_escaped(name)),
            '        <p class="headline">{}</p>'.format(_escaped(headline)),
            "      </div>",
            '      <ul class="contact-list">',
            contact_html,
            "      </ul>",
            "    </header>",
        ]
    )


def _render_bullet(bullet: Any, path: str) -> str:
    if isinstance(bullet, str):
        bullet = {"text": bullet}
    bullet = _require_mapping(bullet, path)
    text = _nonempty_text(bullet.get("text"), path + ".text")
    lead_html = ""
    if bullet.get("lead") is not None:
        lead = _nonempty_text(bullet["lead"], path + ".lead")
        lead_html = '<span class="lead">{}</span>'.format(_escaped(lead))
    return "<li>{}{}</li>".format(lead_html, rich_html(text, bullet, path))


def _render_entry(entry: Dict[str, Any], path: str) -> str:
    heading = _nonempty_text(entry.get("heading"), path + ".heading")
    subheading = _optional_text(entry, "subheading", path)
    meta = _optional_text(entry, "meta", path)
    summary = _optional_text(entry, "summary", path)
    details = _optional_text(entry, "details", path)

    lines: List[str] = ['      <article class="entry">']
    lines.append('        <header class="entry-head">')
    lines.append('          <div class="entry-ident">')
    lines.append('            <h3 class="entry-heading">{}</h3>'.format(_escaped(heading)))
    if subheading:
        lines.append(
            '            <span class="entry-subheading">{}</span>'.format(
                _escaped(subheading)
            )
        )
    lines.append("          </div>")
    if meta:
        lines.append('          <div class="entry-meta">{}</div>'.format(_escaped(meta)))
    lines.append("        </header>")
    if summary:
        lines.append('        <p class="entry-summary">{}</p>'.format(_escaped(summary)))
    if details:
        lines.append('        <p class="entry-details">{}</p>'.format(_escaped(details)))
    if entry.get("bullets"):
        lines.append('        <ul class="bullets">')
        for bullet_index, bullet in enumerate(entry["bullets"]):
            lines.append(
                "          {}".format(
                    _render_bullet(
                        bullet, "{}.bullets[{}]".format(path, bullet_index)
                    )
                )
            )
        lines.append("        </ul>")
    if entry.get("tags"):
        tags = _normalized_string_list(entry["tags"], path + ".tags")
        lines.append(
            '        <div class="tags">{}</div>'.format(
                "".join('<span class="tag">{}</span>'.format(_escaped(tag)) for tag in tags)
            )
        )
    lines.append("      </article>")
    return "\n".join(lines)


def _render_section(section: Dict[str, Any], sid: str, index: int) -> str:
    path = "sections[{}]".format(index)
    title = _nonempty_text(section.get("title"), path + ".title")
    kind = section["kind"]
    compact = bool(section.get("compact", False))
    classes = "section section-{}".format(kind)
    if compact:
        classes += " compact"

    lines = [
        '  <section class="{}" id="{}" aria-labelledby="{}-title">'.format(
            classes, _escaped(sid), _escaped(sid)
        ),
        '    <h2 class="section-title" id="{}-title">{}</h2>'.format(
            _escaped(sid), _escaped(title)
        ),
    ]
    if kind == "text":
        text = _nonempty_text(section.get("text"), path + ".text")
        lines.append(
            '    <p class="prose">{}</p>'.format(rich_html(text, section, path + ".text"))
        )
    elif kind == "entries":
        lines.append('    <div class="entries">')
        for item_index, item in enumerate(section["items"]):
            lines.append(
                _render_entry(item, "{}.items[{}]".format(path, item_index))
            )
        lines.append("    </div>")
    elif kind == "skills":
        lines.append('    <dl class="skills">')
        for item_index, item in enumerate(section["items"]):
            item_path = "{}.items[{}]".format(path, item_index)
            label = _nonempty_text(item.get("label"), item_path + ".label")
            text = _nonempty_text(item.get("text"), item_path + ".text")
            lines.append(
                '      <div class="skill-row"><dt>{}</dt><dd>{}</dd></div>'.format(
                    _escaped(label), _escaped(text)
                )
            )
        lines.append("    </dl>")
    lines.append("  </section>")
    return "\n".join(lines)


def render_html(data: Dict[str, Any], template_text: str) -> str:
    """Validate ``data`` and return the complete generated HTML document."""
    validate_data(data)
    labels = labels_for(data)
    profile = data["profile"]
    language = language_of(data)
    name = _nonempty_text(profile.get("name"), "profile.name")
    meta = data.get("meta") or {}

    parts: List[str] = []
    disclaimer = _optional_text(meta, "disclaimer", "meta")
    if disclaimer:
        parts.append(
            '    <div class="disclaimer" role="note">'
            '<span class="disclaimer-mark" aria-hidden="true">!</span>'
            "<span>{}</span></div>".format(_escaped(disclaimer))
        )
    parts.append(_render_header(profile))
    sections = data["sections"]
    for index, (section, sid) in enumerate(zip(sections, _section_ids(sections))):
        parts.append(_render_section(section, sid, index))
    body = "\n\n".join(parts)

    footer_note = _optional_text(meta, "footer_note", "meta")
    if footer_note:
        footer_left = footer_note
    else:
        footer_left = "{}{}{}".format(name, labels["separator"], labels["resume"])
    title = _optional_text(meta, "title", "meta")
    if not title:
        title = "{}{}{}".format(name, labels["separator"], labels["resume"])

    replacements = {
        "LANG": "zh-CN" if language == "zh" else "en",
        "DOCUMENT_TITLE": _escaped(title),
        "RESUME_BODY": body,
        "FOOTER_LEFT_CSS": _css_string(footer_left),
        "PAGE_COUNTER_CSS": _page_counter_css(labels["page_format"]),
    }

    counts = {token: template_text.count("{{" + token + "}}") for token in TOKEN_NAMES}
    wrong = [
        "{{" + token + "}}（{} 次）".format(count)
        for token, count in counts.items()
        if count != 1
    ]
    unknown = sorted(set(TOKEN_NAME_RE.findall(template_text)) - set(TOKEN_NAMES))
    if unknown:
        fail(
            "模板含未知占位符：{}；模板必须且只能包含 {}".format(
                "、".join("{{" + name + "}}" for name in unknown),
                "、".join("{{" + token + "}}" for token in TOKEN_NAMES),
            )
        )
    if wrong:
        fail(
            "模板中的占位符必须恰好出现一次；当前不合要求：{}".format(
                "、".join(wrong)
            )
        )
    remaining = template_text
    for token in TOKEN_NAMES:
        remaining = remaining.replace("{{" + token + "}}", "")
    if "{{" in remaining:
        fail("模板含未识别或拼写错误的占位符（仍含 '{{'）；请检查模板顶部说明")

    rendered = template_text
    for token in TOKEN_NAMES:
        rendered = rendered.replace("{{" + token + "}}", replacements[token])
    return rendered.rstrip() + "\n"


# ---------------------------------------------------------------------------
# Frozen-version manifest helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        fail("找不到文件，无法计算校验值：{}".format(path))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes next to the destination, then replace it in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".tmp-", suffix=".part", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def write_text_atomic(path: Path, text: str) -> None:
    write_bytes_atomic(Path(path), text.encode("utf-8"))


def relative_posix(path: Path, root: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def find_project_root(paths: Iterable[Path]) -> Optional[Path]:
    """Find the nearest ancestor with FROZEN.json, preferring content/template paths."""
    for candidate in paths:
        current = Path(candidate).resolve()
        if current.is_file():
            current = current.parent
        for ancestor in (current, *current.parents):
            if (ancestor / FROZEN_MANIFEST_NAME).is_file():
                return ancestor
    return None


def load_frozen_manifest(project_root: Path) -> Dict[str, Any]:
    """Load and sanity-check FROZEN.json. Missing manifest means no frozen versions."""
    root = Path(project_root)
    path = root / FROZEN_MANIFEST_NAME
    if not path.exists():
        return {"schema": MANIFEST_SCHEMA, "frozen": []}
    if not path.is_file():
        fail("冻结清单 {} 不是普通文件".format(path))
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        fail("无法读取冻结清单 {}：{}".format(path, exc))
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        fail("冻结清单 {} 的 schema 必须为 {}".format(path, MANIFEST_SCHEMA))
    entries = manifest.get("frozen")
    if not isinstance(entries, list):
        fail("冻结清单 {} 缺少 frozen 列表".format(path))
    for index, entry in enumerate(entries):
        where = "FROZEN.json frozen[{}]".format(index)
        if not isinstance(entry, dict):
            fail("{} 必须是对象".format(where))
        for field in ("version", "language", "content", "template", "deliverables"):
            if field not in entry:
                fail("{} 缺少 {}".format(where, field))
        if not isinstance(entry.get("version"), str) or not isinstance(
            entry.get("language"), str
        ):
            fail("{} 的 version / language 必须是字符串".format(where))
        for source_key in ("content", "template"):
            source = entry.get(source_key)
            if not isinstance(source, dict) or not isinstance(
                source.get("path"), str
            ) or not isinstance(source.get("sha256"), str):
                fail("{} 的 {} 必须含 path 与 sha256".format(where, source_key))
        deliverables = entry.get("deliverables")
        if not isinstance(deliverables, list):
            fail("{} 的 deliverables 必须是列表".format(where))
        for deliverable in deliverables:
            if not isinstance(deliverable, dict) or not isinstance(
                deliverable.get("path"), str
            ) or not isinstance(deliverable.get("sha256"), str):
                fail("{} 的 deliverables 项必须含 path 与 sha256".format(where))
    return manifest


def get_frozen_entry(
    manifest: Dict[str, Any], version: str, language: str
) -> Optional[Dict[str, Any]]:
    for entry in manifest.get("frozen", []):
        if entry.get("version") == version and entry.get("language") == language:
            return entry
    return None


def check_frozen_before_write(
    project_root: Optional[Path],
    data: Dict[str, Any],
    content_path: Path,
    template_path: Path,
    target_paths: Sequence[Path],
    allow_overwrite: bool = False,
) -> List[str]:
    """Refuse to modify frozen sources or overwrite frozen deliverables.

    Returns warning strings when --allow-overwrite explicitly bypasses a guard.
    """
    if project_root is None:
        return []
    root = Path(project_root).resolve()
    manifest = load_frozen_manifest(root)
    if not manifest["frozen"]:
        return []
    version = version_of(data)
    language = language_of(data)
    entry = get_frozen_entry(manifest, version, language)
    warnings: List[str] = []

    if entry is not None:
        for source_key, current_path in (
            ("content", Path(content_path)),
            ("template", Path(template_path)),
        ):
            recorded = entry[source_key]
            actual = sha256_file(current_path)
            if actual != recorded["sha256"]:
                message = (
                    "版本 {}（{}）已冻结，但当前 {} 与冻结记录不一致：\n"
                    "  当前文件：{}\n"
                    "  冻结记录：{}\n"
                    "已冻结版本不应再修改。请用 new-version 复制出新版本后再改；"
                    "只有明确要修复冻结文件时才使用 --allow-overwrite。".format(
                        version,
                        language,
                        source_key,
                        current_path,
                        root / recorded["path"],
                    )
                )
                if not allow_overwrite:
                    fail(message)
                warnings.append(
                    "已按 --allow-overwrite 忽略冻结源文件变更（{}）。".format(source_key)
                )

    def relative_for_message(path: Path) -> str:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return str(path)

    targets = {Path(path).resolve() for path in target_paths}
    deliverables_root = (root / "deliverables").resolve()
    inside_deliverables = sorted(
        path
        for path in targets
        if path == deliverables_root or deliverables_root in path.parents
    )
    frozen_targets: List[Tuple[Dict[str, Any], str]] = []
    for candidate in manifest["frozen"]:
        for deliverable in candidate.get("deliverables", []):
            frozen_path = (root / deliverable["path"]).resolve()
            if frozen_path in targets:
                frozen_targets.append((candidate, deliverable["path"]))
    if entry is not None and inside_deliverables:
        target_list = "\n".join(
            "  - {}".format(relative_for_message(path)) for path in inside_deliverables
        )
        message = (
            "版本 {}（{}）已冻结，拒绝向 deliverables/ 写入：\n{}\n"
            "已冻结版本应保持不变。验证复现请用 --output-dir 指向其他目录；"
            "需要修改请用 new-version 新建版本。\n"
            "如确需修复冻结文件，可显式加 --allow-overwrite"
            "（会破坏冻结校验值，慎用）。".format(version, language, target_list)
        )
        if not allow_overwrite:
            fail(message)
        warnings.append(
            "已按 --allow-overwrite 向 deliverables/ 写入：{}。".format(
                "、".join(relative_for_message(path) for path in inside_deliverables)
            )
        )
    elif frozen_targets:
        target_list = "\n".join(
            "  - {}（冻结自 {} / {}）".format(path, item["version"], item["language"])
            for item, path in frozen_targets
        )
        message = (
            "拒绝覆盖已冻结的交付物：\n{}\n"
            "已冻结版本应保持不变。验证复现请用 --output-dir 指向临时目录；"
            "需要修改请用 new-version 新建版本。\n"
            "如确需修复冻结文件，可显式加 --allow-overwrite"
            "（会破坏冻结校验值，慎用）。".format(target_list)
        )
        if not allow_overwrite:
            fail(message)
        warnings.append(
            "已按 --allow-overwrite 覆盖冻结交付物：{}。".format(
                "、".join(path for _item, path in frozen_targets)
            )
        )
    return warnings


def render_frozen_md(manifest: Dict[str, Any]) -> str:
    lines = [
        "# 冻结版本清单",
        "",
        "> 本文件由 `render_resume.py freeze` 根据 `FROZEN.json` 生成，仅作人类可读摘要；",
        "> 机器校验与构建保护以 `FROZEN.json` 为准。请勿手工编辑本文件。",
        "> 已冻结版本不可覆盖或修改；内容变更请先 `new-version` 复制出新版本。",
        "",
    ]
    entries = manifest.get("frozen", [])
    if not entries:
        lines.extend(
            [
                "当前没有已冻结版本。",
                "",
                "完成并验证一个版本后，运行 `render_resume.py freeze` 登记冻结校验值。",
                "",
            ]
        )
        return "\n".join(lines)
    for entry in entries:
        lines.append("## {}（{}）".format(entry["version"], entry["language"]))
        lines.append("")
        lines.append("- 冻结日期：{}".format(entry.get("frozen_at", "未记录")))
        lines.append("- 源文件：")
        for key, label in (("content", "内容源"), ("template", "版式模板")):
            source = entry[key]
            lines.append("  - {}：`{}`".format(label, source["path"]))
            lines.append("    - SHA-256：`{}`".format(source["sha256"]))
        lines.append("- 交付物：")
        if not entry.get("deliverables"):
            lines.append("  - （无）")
        for deliverable in entry.get("deliverables", []):
            lines.append("  - `{}`".format(deliverable["path"]))
            lines.append("    - SHA-256：`{}`".format(deliverable["sha256"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_frozen_manifest(project_root: Path, manifest: Dict[str, Any]) -> None:
    root = Path(project_root)
    entries = sorted(
        manifest.get("frozen", []),
        key=lambda entry: (entry.get("version", ""), entry.get("language", "")),
    )
    payload = {"schema": MANIFEST_SCHEMA, "frozen": entries}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    write_text_atomic(root / FROZEN_MANIFEST_NAME, text)
    write_text_atomic(root / FROZEN_VIEW_NAME, render_frozen_md(payload))


# ---------------------------------------------------------------------------
# Standalone HTML CLI
# ---------------------------------------------------------------------------


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _read_template(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        fail("无法读取模板 {}：{}".format(path, exc))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把简历 YAML 校验后渲染为 HTML（不生成 PDF）。",
        epilog=(
        "示例（在工作区根目录执行）：\n"
            "  python cv/tools/build_resume_html.py \\\n"
            "    --content cv/content/resume_zh_v0.1.yaml \\\n"
            "    --template cv/templates/resume_zh_v0.1.html.tpl \\\n"
        "    --output <临时目录>/resume_preview.html --strict\n"
            "冻结与 PDF 构建请优先使用同目录的 render_resume.py；完整说明见 cv/README.md。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--content", required=True, type=Path, help="YAML 内容源路径")
    parser.add_argument("--template", required=True, type=Path, help="HTML 模板路径（.html.tpl）")
    parser.add_argument("--output", required=True, type=Path, help="输出 HTML 路径")
    parser.add_argument("--expected-version", help="要求 YAML 的 resume_version 必须等于此值")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="含 FROZEN.json 的项目根；省略时从内容/模板/输出路径向上自动查找",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="显式允许覆盖冻结交付物或修改冻结源（会破坏冻结校验值，慎用）",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="发现 [待填写：…] 占位符时报错退出，不写 HTML",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if yaml is None:
        sys.stderr.write("错误：{}\n".format(YAML_MISSING_MESSAGE))
        return 2
    try:
        data = load_content(args.content)
        version = version_of(data)
        if args.expected_version and version != args.expected_version:
            fail(
                "YAML 中 resume_version={!r} 与 --expected-version={!r} 不一致".format(
                    version, args.expected_version
                )
            )
        if args.output.suffix.lower() not in (".html", ".htm"):
            fail("--output 应使用 .html 或 .htm 后缀（当前：{}）".format(args.output))
        template_text = _read_template(args.template)
        rendered = render_html(data, template_text)
        placeholders = len(PLACEHOLDER_RE.findall(rendered))
        if placeholders:
            message = "检测到 {} 处 [待填写：…] 占位符".format(placeholders)
            if args.strict:
                fail(message + "；--strict 要求先替换全部占位内容再构建。")
            print("警告：" + message + "；投递前请全部替换（可用 --strict 强制检查）。")
        root = args.project_root
        if root is None:
            root = find_project_root([args.content, args.template, args.output])
        if root is not None:
            warnings = check_frozen_before_write(
                root,
                data,
                args.content,
                args.template,
                [args.output],
                allow_overwrite=args.allow_overwrite,
            )
            for warning in warnings:
                print("警告：" + warning)
        write_text_atomic(args.output, rendered)
        print("已生成 HTML：{}（{} 字节）".format(args.output, len(rendered.encode("utf-8"))))
        return 0
    except ResumeError as exc:
        sys.stderr.write("错误：{}\n".format(exc))
        return 1
    except OSError as exc:
        sys.stderr.write("错误：写入或读取文件失败：{}\n".format(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
