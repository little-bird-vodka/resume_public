# 虚构示例：一份通用技术候选人的两页简历

> **全部虚构**：本目录中的候选人、公司、学校、项目、指标与所有数字均为虚构，仅用于
> 演示写法与版式，不代表任何真实个人或组织。`示例候选人`、`candidate@example.com`、
> `示例科技（虚构）`、`示例大学（虚构）`、`000-0000-0000` 都是占位式虚构信息。
> 请勿把示例内容当作事实，也不要直接投递这份示例。

## 这套示例用来展示什么

- 面向**通用社招技术候选人**（高级软件工程师，分布式系统与平台工程），不是学术履历：
  没有论文、引用量或奖项版块，也没有写死的“必交出版物”。
- 版块顺序由 YAML 的 `sections` 决定：个人简介 → 工作经历 → 项目经历 → 专业技能 →
  教育经历 → 技术分享与开源。最后一项说明同一套 `entries` 结构也能承载分享、开源、
  获奖或证书等可选内容（[cv/content/README.md](../../cv/content/README.md)）。
- 好 bullet 的写法：**问题/目标 + 关键动作 + 方法或取舍 + 可度量结果 + 边界**；
  每条通常 1–2 处粗体/高亮，结果数字给出期数与指标名；不堆术语，不写空泛自我评价。
- 证据与夸张边界：示例里每个数字都显眼标注 `（虚构数据）` 或 `（虚构）`；页首有
  虚构声明，每页页脚重复“虚构示例”。真实使用时，数字必须能对应到
  [`profile/EVIDENCE_LEDGER.md`](../../profile/EVIDENCE_LEDGER.md) 中的主张卡，
  `C 推断` 与 `TBD 未确认` 不得写进简历。
- 版式：A4 纵向、自然分页、两页；第一页承载简介 + 两段工作 + 第一个项目，第二页从
  第二个项目开始，顺序正常。文本可检索、可复制，且用 `pypdf` 的默认抽取顺序也是
  页面 1 → 页面 2 的逻辑阅读顺序。

## 文件

| 文件 | 说明 |
|---|---|
| [`content/resume_zh_v0.1-demo.yaml`](content/resume_zh_v0.1-demo.yaml) | 示例内容源（唯一文案源） |
| [`templates/resume_zh_v0.1-demo.html.tpl`](templates/resume_zh_v0.1-demo.html.tpl) | 示例版式（与 `cv/templates/resume_zh_v0.1.html.tpl` 同源复制，示例独立可复现） |
| [`deliverables/resume_zh_v0.1-demo.html`](deliverables/resume_zh_v0.1-demo.html) | 构建器生成的 HTML |
| [`deliverables/resume_zh_v0.1-demo.pdf`](deliverables/resume_zh_v0.1-demo.pdf) | 构建器生成的 A4 PDF（2 页） |
| [`FROZEN.json`](FROZEN.json) / [`FROZEN.md`](FROZEN.md) | 示例版本的冻结清单与人类可读摘要 |

## 查看与复现

在工作区根目录执行：

```bash
# 校验冻结清单：来源、模板、HTML/PDF 哈希与 HTML 可逐字节重建
python cv/tools/render_resume.py check-frozen --project-root examples/demo

# 检查 PDF：2 页、A4；文本检查需要装有 pypdf 的解释器
python cv/tools/render_resume.py check-pdf \
  --pdf examples/demo/deliverables/resume_zh_v0.1-demo.pdf --expect-pages 2

# 复现构建（示例已冻结，必须输出到临时目录，默认路径会被拒绝覆盖）
python cv/tools/render_resume.py build --project-root examples/demo \
  --version v0.1-demo --output-dir <临时目录> --expect-pages 2
```

HTML 可直接用浏览器打开；PDF 请用 PDF 阅读器逐页查看。示例默认路径的交付物已冻结，
`build` 会拒绝覆盖或向 `examples/demo/deliverables/` 写入；这是预期保护，不是构建失败。
若只是要改自己的简历，请用 `new-version` 在 `cv/` 中新建版本，不要改示例。

> **复现的边界**：HTML 由 YAML + 模板确定性生成，重建结果与冻结 HTML 逐字节一致；重新构建的 PDF
> 会带有新的生成时间元数据，哈希不保证与冻结 PDF 相同。`check-frozen` 校验冻结 PDF 未被改动，
> 并验证 HTML 可逐字节重建；不要拿两次构建的 PDF 哈希是否相等来判断复现成功。

## 如何把它当作起点（安全做法）

1. 复制示例 YAML 与模板到 `cv/content/`、`cv/templates/`，改成一个新版本号
   （例如 `resume_zh_v0.2.yaml` / `resume_zh_v0.2.html.tpl`），并修改 YAML 中的
   `resume_version: v0.2`。更稳妥的做法是在 `cv/` 里运行
   `python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2`，
   再参考示例重写内容。
2. **替换掉所有示例内容与虚构标记**：姓名、联系方式、公司/学校、项目、指标、
   免责声明 `meta.disclaimer`、页脚 `meta.footer_note` 都应删除或改成你的真实内容。
3. 按 [`profile/MASTER_FACTS.md`](../../profile/MASTER_FACTS.md) →
   [`profile/EVIDENCE_LEDGER.md`](../../profile/EVIDENCE_LEDGER.md) 核对每个数字；
   不确定的内容留在 TBD，不要照抄示例数字。
4. `build --expect-pages N`、`check-frozen` 与逐页目检通过后，再 `freeze`。

## 延伸阅读

- 构建器、冻结与浏览器依赖：[`../../cv/README.md`](../../cv/README.md)
- 字段说明与新建版本：[`../../cv/content/README.md`](../../cv/content/README.md)
- 个人事实主档与证据台账：[`../../profile/README.md`](../../profile/README.md)
- 风格与版式：[`../../profile/STYLE_GUIDE.md`](../../profile/STYLE_GUIDE.md)
- 简历方法与证据纪律：[`../../skills/resume-engineering/SKILL.md`](../../skills/resume-engineering/SKILL.md)、
  [`../../skills/evidence-ledger/SKILL.md`](../../skills/evidence-ledger/SKILL.md)
- 面试知识与维护说明：[`../../knowledge/README.md`](../../knowledge/README.md)、
  [`../../maintenance/README.md`](../../maintenance/README.md)
