# 编辑简历内容：YAML schema 与写法

`content/resume_<lang>_<version>.yaml` 是每个版本的**唯一文案源**；HTML/PDF 都是自动生成物。
本文说明字段、校验与新建版本流程。模板占位文件是
[`resume_zh_v0.1.yaml`](resume_zh_v0.1.yaml)；完整虚构示例在
[`../../examples/demo/content/resume_zh_v0.1-demo.yaml`](../../examples/demo/content/resume_zh_v0.1-demo.yaml)。

## 先记住三件事

1. **不要直接投递占位模板。** 模板里的 `[待填写：…]` 都必须替换；构建会警告，`--strict` 会拒绝，
   `freeze` 也会拒绝含占位符的版本。
2. **每次实质修改都先新建版本。** 同时复制 YAML 与版本模板，改新 YAML 的 `resume_version`；
   已冻结版本永不回写。命令：`python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2`。
3. **每个数字/强主张都要能回到证据。** 先看 [`../../profile/EVIDENCE_LEDGER.md`](../../profile/EVIDENCE_LEDGER.md)；
   `C 推断` 与 `TBD 未确认` 不得写成简历事实。写法与风格见
   [`../../profile/STYLE_GUIDE.md`](../../profile/STYLE_GUIDE.md)。

## 文件命名

对 `lang`（`zh` / `en`）与 `version`（如 `v0.2`、`v0.1-demo`）：

| 角色 | 路径 |
|---|---|
| 内容源 | `content/resume_<lang>_<version>.yaml` |
| 版本模板 | `templates/resume_<lang>_<version>.html.tpl` |
| HTML | `deliverables/resume_<lang>_<version>.html` |
| PDF | `deliverables/resume_<lang>_<version>.pdf` |
| 冻结记录 | `FROZEN.json`（权威）、`FROZEN.md`（生成摘要） |

版本号：1–40 位字母/数字/点/下划线/连字符，以字母或数字开头；建议 `v0.2` 这类递增形式。
默认文件名不含姓名，避免在公开环境泄露；需要自定义用 `--stem`。

## 最短编辑流程

```bash
python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2
# 编辑 cv/content/resume_zh_v0.2.yaml
python cv/tools/render_resume.py build --version v0.2 --expect-pages 2
# 打开最终 PDF 逐页检查；需要文本检查时见下文
python cv/tools/render_resume.py freeze --version v0.2
python cv/tools/render_resume.py check-frozen
```

## 根字段（schema_version 1）

| 字段 | 必填 | 说明 |
|---|---|---|
| `schema_version` | 是 | 整数 `1`。本模板只接受该版本。 |
| `resume_version` | 是 | 版本号，必须与 `--version` 一致；`new-version` 会自动改写。 |
| `language` | 是 | `zh` 或 `en`；决定 `<html lang>` 与默认 `labels`。 |
| `meta` | 否 | 浏览器标题、顶部提示条、页脚备注。 |
| `profile` | 是 | 姓名、定位与联系方式。 |
| `sections` | 是 | 非空列表；**顺序即版块顺序**，可自由增删。 |
| `labels` | 否 | 覆盖内置文案（`resume` / `separator` / `page_format`）。 |

未知的顶层字段、未知的 section 字段、YAML 重复键都会**直接报错**（不会静默忽略）；错误信息带
字段路径（如 `sections[0].items[1].bullets[0].highlights`）。

### `meta`

| 字段 | 说明 |
|---|---|
| `title` | 浏览器标题；省略时为 `姓名 + separator + 简历/Resume`。 |
| `disclaimer` | 可选；渲染为页首醒目提示条（示例用它声明“全部虚构”；占位模板用它提醒替换）。完成后删除。 |
| `footer_note` | 可选；页脚左侧文字。省略时为 `姓名 + separator + 简历/Resume`。 |

### `profile`

```yaml
profile:
  name: 示例候选人
  headline: 高级软件工程师 · 分布式系统与平台工程
  contacts:
    - label: 邮箱
      value: candidate@example.com
      href: mailto:candidate@example.com
    - label: 电话
      value: 000-0000-0000（虚构）
    - label: 城市
      value: 示例城市（虚构）
    - label: GitHub
      value: github.com/example-candidate
      href: https://github.com/example-candidate
```

- `name`、`headline` 必填；`contacts` 必须是非空列表。
- 每个 contact：`value` 必填；`label` 可选（显示为浅灰小标签）；`href` 可选，仅允许
  `mailto:`、`tel:`、`http://`、`https://`，不能含空白或控制字符。`value` 是显示文字，`href` 是点击目标；
  没有可靠链接时省略 `href`，不要填占位 URL。
- 联系方式保持短小（页眉右侧两列，`white-space: nowrap`）；长链接放到正文或省略。

### `sections` 通用字段

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 否 | 字母开头，仅字母/数字/下划线/连字符，最长 40；全文件唯一；用于 HTML 锚点。省略时自动 `section-N`。显式 id 与自动 id 冲突会报错，请显式改名。 |
| `title` | 是 | 版块标题（任意文字；“工作经历”“Projects”均可）。 |
| `kind` | 是 | `text`、`entries`、`skills` 之一。 |
| `compact` | 否 | `true`/`false`；收紧该版块间距（教育、分享等短条目常用）。 |
| `text` / `bold` / `highlights` / `emphasis` | 仅 `text` | 段落正文与格式短语，**不要**用于 entries/skills。 |
| `items` | `entries`/`skills` | 条目列表，至少 1 项。 |

## 三种版块

### 1) `text`：一个段落

用于“个人简介”“求职意向”等，一段一个版块；需要多段就建多个 text 版块。

```yaml
- id: summary
  title: 个人简介
  kind: text
  text: >-
    用 2–3 句话说明经验年限、技术方向、代表性成果与目标岗位。先给读者定位，
    再用一两个能支撑定位的事实；不要写空泛的自我评价。
  highlights: ["2–3 句话"]
  bold: ["目标岗位"]
  emphasis: []
```

`bold` → `<strong>`（深色粗体）；`highlights` → `.metric`（蓝色强调，适合关键数字/结论）；
`emphasis` → `<em>`（斜体，慎用）。**每条正文通常 1–2 处格式短语**，避免整段加粗。

### 2) `entries`：带标题的结构化条目

用于工作经历、项目、教育、论文/专利、演讲、开源、获奖等任何“有标题的经历”。
不要求学术履历；没有论文不必写。每个条目：

| 字段 | 必填 | 说明 |
|---|---|---|
| `heading` | 是 | 组织 / 项目 / 学校 / 论文等名称，显示为深蓝粗体。 |
| `subheading` | 否 | 职位 / 角色 / 学位与专业等，显示为蓝色，与标题以“·”分隔。 |
| `meta` | 否 | 时间、地点、所属组织等；右对齐、不换行。建议格式：`2022.03 – 至今 · 示例城市（虚构）`。 |
| `summary` | 否 | 1 句背景/职责概述（普通文本，无格式短语）。 |
| `details` | 否 | 一行补充（教育方向、分享简介等；普通文本）。 |
| `bullets` | 否 | 非空列表；每个 bullet 可以是字符串，或 `{lead, text, bold, highlights, emphasis}` 映射。 |
| `tags` | 否 | 非空字符串列表；渲染为浅色小标签（技术栈/关键词）；不要放数字成就。 |

`heading` 之外，至少要有 `bullets`、`summary` 或 `details` 之一，否则报错。

```yaml
- id: experience
  title: 工作经历
  kind: entries
  items:
    - heading: 示例科技（虚构）
      subheading: 高级软件工程师
      meta: 2022.03 – 至今 · 示例城市（虚构）
      summary: 负责……（一行职责范围与业务背景）。
      bullets:
        - lead: 订单链路重构
          text: >-
            主导……；结果是……（数字必须可回溯到证据台账）。
          highlights: ["关键结果（含口径/期间）"]
          bold: ["关键方案或动作"]
        - 也可以直接写一条纯字符串要点，不需要标签或格式。
      tags: [Go, MySQL, Kafka]
```

`lead` 是浅蓝胶囊标签（名词短语，**不要自带冒号**；构建器会在后面留间距）。不写 `lead` 时正文
直接从项目符号起排。`bullets` 列表里的字符串等价于只有 `text` 的映射。

### 3) `skills`：分组技能

```yaml
- id: skills
  title: 专业技能
  kind: skills
  items:
    - label: 语言
      text: Go（主力）、Java、Python、SQL
    - label: 稳定性与平台
      text: Kubernetes、Docker、Prometheus、限流 / 熔断 / 降级
```

每项必须有非空 `label` 与 `text`（普通文本，不支持 `bold`/`highlights`）；按目标岗位相关度降序写，
只写面试可验证的内容。

## 格式短语（`bold` / `highlights` / `emphasis`）规则

- 每个短语必须**出现在所属 `text` 中**（`text` 归一化后比较）；缺失会报错并列字段路径。
- 归一化：合并空白，去掉中文字符/中文标点之间的 YAML 折行空格（例如 `>-` 折行后产生的空格），
  但保留英文单词间空格以及 ` · ` 分隔符两侧的空格。因此短语与正文的空白差异不影响匹配。
- 同一短语不能重复声明（同一列表或跨 `bold`/`highlights`/`emphasis`），否则报错。
- 不同短语的匹配区间**不能重叠或嵌套**（例如 `bold: ["状态机"]` 与 `highlights: ["状态机 + 幂等事件"]`
  会冲突）；请拆成互不重叠的短语。构建器会明确报错而不是只应用一部分。
- 所有内容都会 HTML 转义；不支持内嵌 HTML/脚本。`href` 只允许上述安全协议。
- 格式短语不要整段/整句滥用；优先“可独立扫读的方案/结论/关键数字”，每条 1–2 处。

## `labels`（界面文案，可选）

`language: zh` 默认：`resume: 简历`、`separator: ｜`、`page_format: 第 {current} / {total} 页`。
`language: en` 默认：`Resume`、`" | "`、`Page {current} of {total}`。可用 `labels` 覆盖：

```yaml
labels:
  resume: Resume
  separator: " | "
  page_format: "Page {current} of {total}"
```

- 仅允许这三个键；值必须是非空单行字符串。
- `page_format` **必须**同时包含 `{current}` 与 `{total}`；渲染为 `counter(page)` / `counter(pages)`。
- `footer_note`（`meta`）存在时覆盖页脚左侧文字；否则使用 `name + separator + resume`。
- 版块标题由你自己的 `title` 决定，不走 `labels`。

## 常用检查与报错语义

- YAML 语法错误、重复键、未知字段、类型不对、必填为空、条目没有正文（bullets/summary/details）：
  直接失败，不写输出。
- 占位符 `[待填写：…]`：默认警告（允许先看骨架）；`--strict` 报错且不写输出；`freeze` 必须为零占位。
- 版本：YAML 的 `resume_version` 必须等于 `--version`；`--expected-version` 可额外断言。
- `--expect-pages N`：PDF 页数必须等于 N（A4 固定；不要用缩字号硬塞页）。
- `--require-text TEXT`：PDF 可抽取文本必须包含（忽略空白差异）；需要 PyYAML + pypdf 的同环境，
  或改用装有 pypdf 的解释器执行 `check-pdf`。
- 冻结保护：已冻结版本改 YAML/模板、或向 `deliverables/` 写入，默认报错；详见
  [`../README.md`](../README.md#冻结机制防覆盖设计)。

## 版式怎么改（少改、复制后再改）

- 本模板的 CSS 在 [`../templates/resume_zh_v0.1.html.tpl`](../templates/resume_zh_v0.1.html.tpl)，
  与内容分离。小幅改文案通常不用动模板；改配色/字号/间距/页面结构时先 `new-version`，只改新版本的模板。
- 模板必须恰好包含一次五类占位符：`LANG`、`DOCUMENT_TITLE`、`RESUME_BODY`、`FOOTER_LEFT_CSS`、
  `PAGE_COUNTER_CSS`（写法为双花括号包住名字；模板文件顶部有说明）。未知占位符、缺失或重复会报错。
- 页脚与页码由 `@page` 的 `@bottom-left` / `@bottom-right` 页边距框生成（Chrome/Edge 159 实测）。
  旧 Chromium 可能忽略页边距框，仅缺页脚/页码；正文仍完整。
- **不要给 `.section-title`、`.bullets li` 等跨页主内容加 `position: relative` / flex / grid**：已实测
  会导致 Chromium 的 PDF 内容流顺序错乱（文本抽取时标题、bullet 跑到页尾）。改版后请用 `pypdf`
  默认抽取与目检确认阅读顺序。
- 字体列表已按平台排列（Windows 命中 Microsoft YaHei；Linux 命中 Noto Sans CJK；macOS 命中 PingFang）。
  不要把 `Noto Sans SC` 可变字体放到 Windows 最前：实测会把部分汉字抽成康熙部首，影响搜索/ATS。
- 分页是自然流式；不要写死页数。分页位置由内容长度与模板间距共同决定；每次改内容都重新
  `build --expect-pages N` 并逐页看最终 PDF。

## 完整示例与证据

完整两页示例（全部虚构）：[`../../examples/demo/README.md`](../../examples/demo/README.md)。
示例展示：非学术版块顺序、`lead` 标签、粗体/高亮、每项数字标注 `（虚构数据）`、可选“技术分享与开源”
版块、两页页脚与页首虚构声明、以及 `pypdf` 顺序正常的文本。

真实内容请先补齐 [`../../profile/MASTER_FACTS.md`](../../profile/MASTER_FACTS.md) 与
[`../../profile/EVIDENCE_LEDGER.md`](../../profile/EVIDENCE_LEDGER.md) 的 `A/B/C/TBD` 主张卡，
再写进 YAML；不要把未核实数字、客户隐私、内部项目代号或真实敏感信息放进公开模板仓库。
简历方法与工作区约定见 [`../../skills/resume-engineering/SKILL.md`](../../skills/resume-engineering/SKILL.md)
与 [`../../skills/evidence-ledger/SKILL.md`](../../skills/evidence-ledger/SKILL.md)。
