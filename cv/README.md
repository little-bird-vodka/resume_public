# 简历构建器（cv）：YAML → HTML → A4 PDF

本目录是可复用的通用简历工程：**YAML 是唯一文案源**，HTML/CSS 模板只管版式，构建器负责
校验、渲染、生成 PDF、页数/文本检查与版本冻结。它面向通用社招技术候选人，不写死学术履历；
你可以自由增删“工作经历 / 项目经历 / 技能 / 教育 / 分享 / 论文 / 获奖”等版块。

## 它与其他目录的关系

| 目录/入口 | 作用 |
|---|---|
| [`../profile/MASTER_FACTS.md`](../profile/MASTER_FACTS.md) | 唯一事实主档：所有经历、数字、边界先在这里确认 |
| [`../profile/EVIDENCE_LEDGER.md`](../profile/EVIDENCE_LEDGER.md) | 主张卡与 `A/B/C/TBD` 证据分级；简历上的每个数字都应能回溯 |
| [`../profile/STYLE_GUIDE.md`](../profile/STYLE_GUIDE.md) | 你定制的版式、语言、强调与版本规则 |
| [`content/README.md`](content/README.md) | 字段说明、写法约束、新建版本与常见错误 |
| [`../examples/demo/README.md`](../examples/demo/README.md) | **明确虚构**的完整两页示例（含 YAML/HTML/PDF 与冻结清单） |
| [`../skills/resume-engineering/SKILL.md`](../skills/resume-engineering/SKILL.md) | 简历方法与证据纪律（工作区技能入口） |
| [`../skills/evidence-ledger/SKILL.md`](../skills/evidence-ledger/SKILL.md) | 证据台账与主张审计（工作区技能入口） |
| [`../knowledge/README.md`](../knowledge/README.md) | 面试知识与事实边界，供筛“哪些经历值得写” |
| [`../maintenance/README.md`](../maintenance/README.md) | 工作区维护、索引与收尾约定 |

## 目录结构

| 路径 | 用途 |
|---|---|
| [`content/resume_zh_v0.1.yaml`](content/resume_zh_v0.1.yaml) | **占位模板**（可构建，但含 `[待填写：…]`，不可投递） |
| [`templates/resume_zh_v0.1.html.tpl`](templates/resume_zh_v0.1.html.tpl) | 与内容分离的 A4 版式模板（内嵌 CSS） |
| [`tools/build_resume_html.py`](tools/build_resume_html.py) | schema 校验 + 富文本 + HTML 渲染 + 冻结保护；可独立把 YAML 渲染成 HTML |
| [`tools/render_resume.py`](tools/render_resume.py) | 主命令：`build` / `new-version` / `freeze` / `check-frozen` / `check-pdf` |
| [`deliverables/README.md`](deliverables/README.md) | 输出命名、检查与冻结规则 |
| [`FROZEN.json`](FROZEN.json) | **机器可读、权威**的冻结清单（当前为空：v0.1 是占位模板，故意不冻结） |
| [`FROZEN.md`](FROZEN.md) | 由 `freeze` 生成的摘要；不要手改 |

## 环境与依赖

- **必需**：Python 3.9+、PyYAML（当前环境已验证 3.9.5 + PyYAML 6.0.2）。样式与校验不需要浏览器。
- **生成 PDF**：本机有 Chromium 系浏览器（Chrome / Edge / Chromium）即可，无需 Python 包。
  查找顺序：`--browser` → 环境变量 `CHROME_BIN` → `PATH` 常见命令名 → 各平台常见安装位置
  （Windows 的 Program Files / LocalAppData，macOS 的 `/Applications`，Linux 的 `/usr/bin` 等）。
- **可选文本检查**：`pypdf`（或系统有 `pdftotext`）。没有 `pypdf` 时，页数与 A4 仍由内置
  PDF 结构解析校验；`--require-text` 会明确报错而不是假装通过。
- 不安装系统依赖；浏览器临时 profile/缓存始终放在临时目录并在结束时删除。

## 最短工作流

在工作区根目录执行：

```bash
# 1) 从占位模板复制出你自己的新版本（同时复制 YAML 与版本模板，不覆盖旧文件）
python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2

# 2) 编辑 cv/content/resume_zh_v0.2.yaml；字段见 content/README.md
#    可参考 examples/demo/ 的虚构示例

# 3) 构建并检查（已知目标为 2 页时带上 --expect-pages）
#    注意：未填写内容的占位模板本身只有 1 页；先填入内容、确定篇幅后再加 --expect-pages。
python cv/tools/render_resume.py build --version v0.2 --expect-pages 2

# 4) 逐页目检最终 PDF 后冻结
python cv/tools/render_resume.py freeze --version v0.2

# 5) 随时复核冻结状态的哈希与 HTML 可复现性
python cv/tools/render_resume.py check-frozen
```

`new-version` 会把 `resume_version` 改为 `v0.2`（`--lang en` 时还会把 `language` 改为 `en`），
并把模板复制为同名版本模板 `resume_zh_v0.2.html.tpl`。**每次实质修改都先新建版本**；已冻结版本
不再回写。只改几个词也走同样流程，历史版本才可复现、可回退。

若要直接从示例开始：示例在 `examples/demo/`，**全部内容虚构**；把其 YAML/模板复制成
`cv/` 下的新版本并把虚构内容替换为真实内容即可（详见示例 README）。

## 命令速查

所有命令都在 `cv/` 所在的工作区根目录执行。`--project-root` 默认是本目录 `cv/`；
操作示例时加 `--project-root examples/demo`。

### `build` — 校验、生成 HTML 与 PDF、做检查

```bash
python cv/tools/render_resume.py build --version v0.2 [--lang zh|en] \
  [--expect-pages 2] [--require-text "你的姓名"] [--strict] \
  [--output-dir <目录>] [--stem <文件名主干>] \
  [--browser <浏览器路径>] [--temp-dir <临时父目录>] [--html-only] [--allow-overwrite]
```

- 先做完整 schema、重复键、格式短语校验；有占位符 `[待填写：…]` 时**警告**，`--strict` 时直接报错且不写文件。
- 总是生成 HTML；随后查找浏览器生成 PDF。PDF 先写临时文件，通过页数 / A4（/ 文本）检查后才写入交付目录。
- **找不到浏览器**：HTML 已生成，明确提示如何设 `CHROME_BIN`、`--browser` 或手动打印；以**退出码 3**
  结束（仅当显式 `--html-only` 时为 0）。手动打印：用浏览器打开 HTML → 打印 → 目标“另存为 PDF” →
  纸张 A4、默认边距、关闭页眉页脚、开启“背景图形”。
- `--html-only`：只需要 HTML 时使用，不查找浏览器，退出码 0。
- `--expect-pages N`：PDF 页数不等于 N 即失败，且不把不合格 PDF 写入交付目录。
- `--require-text TEXT`：要求 PDF 可抽取文本包含该字符串（可重复；忽略空白差异）。需要当前
  Python 同时有 PyYAML 与 `pypdf`（或系统 `pdftotext`）；否则明确报错。若你的 PyYAML 与
  pypdf 不在同一解释器，请用 `build` 生成，再用装有 pypdf 的解释器执行 `check-pdf`。
- `--temp-dir`：把浏览器 profile/cache 放在指定父目录下的临时子目录；子目录构建结束自动删除。
- 退出码：`0` 全部完成；`1` 校验/渲染/检查失败；`2` 参数用法错误；`3` 仅生成 HTML（找不到浏览器）。

### `new-version` — 新建版本

```bash
python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2 \
  [--from-lang zh] [--lang en] [--project-root <目录>]
```

复制 YAML 与模板，改写新 YAML 的 `resume_version`（及可选 `language`），校验新 YAML；目标文件
已存在、目标版本已在冻结清单中都会拒绝。新版本**未冻结**，可反复构建。

### `freeze` — 冻结版本

```bash
python cv/tools/render_resume.py freeze --version v0.2 [--lang zh] [--project-root <目录>]
```

冻结前会校验：没有 `[待填写：…]`；现有 HTML 与当前 YAML/模板重建结果**逐字节一致**；PDF 可解析且
是 A4。然后把 YAML、模板、HTML、PDF 的 SHA-256 写入 [`FROZEN.json`](FROZEN.json)，并生成
[`FROZEN.md`](FROZEN.md)。已冻结且校验值一致时是幂等的；若不一致则拒绝，除非显式
`--allow-overwrite`（只用于修复记录）。

### `check-frozen` — 校验冻结状态

```bash
python cv/tools/render_resume.py check-frozen [--project-root examples/demo]
```

校验每个冻结版本的源文件与交付物哈希，并**在内存中重建 HTML** 与交付 HTML 逐字节比较。
不需要浏览器或 pypdf（需要 PyYAML）。失败项列出并返回 1。

> 可复现的边界：HTML 由 YAML + 模板确定性生成，可逐字节重建；PDF 由 Chrome 生成并带有
> 生成时间等元数据，重新构建的 PDF 哈希不保证与冻结 PDF 相同。`FROZEN.json` 冻结的是当次交付
> 文件；`check-frozen` 校验该文件未被改动，并验证 HTML 可逐字节重建。

### `check-pdf` — 检查已有 PDF

```bash
python cv/tools/render_resume.py check-pdf --pdf <pdf> [--expect-pages N] [--require-text TEXT ...]
```

检查页数、A4 纵向（595.28 × 841.89 pt，容差 ±2 pt）与可抽取文本。`check-pdf` **不导入 PyYAML**：
默认 Python 没 pypdf 时，可用任意装有 pypdf 的解释器运行它做文本检查（本仓库在 Windows +
Chrome + 装有 pypdf 的 Python 上完成了这项检查）。

### 独立 HTML 构建

```bash
python cv/tools/build_resume_html.py \
  --content cv/content/resume_zh_v0.2.yaml \
  --template cv/templates/resume_zh_v0.2.html.tpl \
  --output <临时目录>/preview.html --expected-version v0.2 [--project-root cv] [--strict]
```

只负责校验 + 渲染 HTML；同样执行冻结保护（不会覆盖冻结交付物）。日常请优先用 `render_resume.py`。

## 冻结机制（防覆盖设计）

`FROZEN.json` 是唯一权威，结构固定：

```json
{
  "schema": 1,
  "frozen": [
    {
      "version": "v0.1-demo",
      "language": "zh",
      "frozen_at": "2026-12-22",
      "content": {"path": "content/resume_zh_v0.1-demo.yaml", "sha256": "..."},
      "template": {"path": "templates/resume_zh_v0.1-demo.html.tpl", "sha256": "..."},
      "deliverables": [
        {"path": "deliverables/resume_zh_v0.1-demo.html", "sha256": "..."},
        {"path": "deliverables/resume_zh_v0.1-demo.pdf", "sha256": "..."}
      ]
    }
  ]
}
```

路径相对**各自的项目根**（`cv/` 或 `examples/demo/`）。构建时默认：

1. 若版本已冻结而 **YAML 或模板哈希变了** → 报错，提示用 `new-version` 新建版本。
2. 若版本已冻结且目标写入 `deliverables/`（覆盖或新文件名） → 报错；复现请用 `--output-dir`
   指向其他目录（只要源哈希匹配，冻结版本允许重建到别处）。
3. 若目标路径是任何冻结交付物 → 拒绝覆盖。
4. 以上任一可由**显式 `--allow-overwrite`** 绕过，并打印警告：这会破坏冻结校验值，只应用于修复；
   之后应恢复文件或谨慎重新 `freeze --allow-overwrite`。

当前状态：`cv/FROZEN.json` 为空（`v0.1` 是占位模板，不应冻结）；完整示例
`examples/demo/FROZEN.json` 冻结了 `v0.1-demo`（2 页）。**不要**运行 `freeze` 冻结尚未定稿的占位模板。

## 版式与可检索性

- A4 纵向、自然分页；页边距 14mm（左右/上）与 18mm（下）；单栏信息流，最多两页为佳。
- 标题、正文、标签、高亮、粗体层级由模板 CSS 控制；`highlight` 显示为蓝色强调，`bold` 为粗体，
  `lead` 为浅蓝胶囊标签。粗体/高亮每条 1–2 处即可。
- 页脚与页码由 `@page` 页边距框生成（已在 Windows + Chrome 实测；较早 Chromium 可能忽略页边距框，
  仅缺页脚/页码，正文不受影响——请以实际浏览器打印预览为准）。
- **ATS/复制友好**：正文容器与列表刻意不使用 `position`、flex 或 grid 做跨页主布局；否则
  Chromium 可能把标题/列表内容画到内容流末尾，导致 `pypdf` 抽取顺序错乱。已用 `pypdf` 默认
  抽取验证示例 PDF：第 1 页 → 第 2 页、标题 → 摘要 → bullets → 技能 → 教育 → 分享，顺序正常。
- 字体顺序为 `Noto Sans CJK SC` → `Source Han Sans SC` → `Microsoft YaHei` → `PingFang SC` →
  `Noto Sans SC` → Latin 字体。Windows 实测优先命中 Microsoft YaHei；此机若用 `Noto Sans SC`
  可变字体会导致部分汉字被抽成康熙部首（如“示”→“⽰”），所以不要把它排在最前。
- 不要手改生成的 HTML/PDF；改版式请复制版本模板后改 CSS（`content/README.md` 有说明）。

## 英文支持

`language: en` 已支持：`labels` 默认值切为 `Resume`、`" | "`、`Page {current} of {total}`，
`<html lang="en">`；模板与 CSS 语言中立。`new-version --lang en` 会把模板复制为
`resume_en_<version>.html.tpl`。可选的 `labels` 覆盖键只有 `resume`、`separator`、`page_format`
（`page_format` 必须同时包含 `{current}` 与 `{total}`）。本交付未附英文实文示例，已用临时英文副本
验证标签/页码输出；英文内容请自行按目标岗位写作并同样执行 `--strict`、`--expect-pages` 与目检。

## 常见问题

- **`--require-text` 报“当前 Python 没有 pypdf”**：不是 PDF 坏了；用装有 pypdf 的解释器运行
  `check-pdf --pdf ... --require-text ...` 即可。
- **PDF 页数不对**：先减少/调整内容；不要靠缩小字号硬塞。`--expect-pages` 失败时不合格 PDF
  不会写入交付目录，HTML 保留供查看。调整后重跑。
- **想改配色/间距/字号**：先 `new-version`，只改新版本的 `templates/resume_<lang>_<version>.html.tpl`；
  然后重跑 `build` 与目检。不要修改已冻结版本的模板。
- **误改冻结文件**：用 `check-frozen` 定位；从版本控制/备份恢复，或新建版本。`--allow-overwrite`
  不是常规流程。
- **浏览器渲染偶发失败**：脚本会自动重试旧 `--headless` 模式并输出浏览器 stderr 摘要；也可
  `--html-only` 后手动打印，或用 `--browser` 指定另一浏览器路径。

字段、写法与校验规则详见 [`content/README.md`](content/README.md)；冻结与输出细节见
[`deliverables/README.md`](deliverables/README.md)；风格与隐私规则见
[`../profile/STYLE_GUIDE.md`](../profile/STYLE_GUIDE.md)。
