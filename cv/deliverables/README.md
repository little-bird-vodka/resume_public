# 交付物目录

本目录保存由 [`../tools/render_resume.py`](../tools/render_resume.py) 从 YAML + 模板生成的
HTML 与 PDF。**不要手工编辑这里的 HTML 或 PDF**：下次构建会覆盖，且手工修改会使
[`FROZEN.json`](../FROZEN.json) 的校验值失效。

## 命名约定

| 项目 | 约定 |
|---|---|
| 默认文件名 | `resume_<lang>_<version>.html`、`resume_<lang>_<version>.pdf` |
| 示例 | 虚构示例在 [`../../examples/demo/deliverables/`](../../examples/demo/README.md) |
| 自定义文件名 | `render_resume.py build --stem <name>`（只影响 HTML/PDF 文件名，不改版本号） |
| 自定义目录 | `render_resume.py build --output-dir <dir>`（验证冻结版本复现时用临时目录） |

## 两个文件各做什么

- **HTML**：可编辑内容的可浏览版本，也可作为手动打印为 PDF 的来源。页脚与页码由
  `@page` 页边距框生成；在屏幕预览里看不到页脚是正常的，PDF 中会显示。
- **PDF**：投递与归档用的 A4 成品。由 headless Chrome / Edge / Chromium 打印；
  只有通过页数与 A4 校验后才会写入本目录。

## 构建与检查

在工作区根目录执行：

```bash
# 只构建 HTML（不需要浏览器）
python cv/tools/render_resume.py build --version v0.2 --html-only

# 构建 HTML + PDF，并要求恰好 2 页
python cv/tools/render_resume.py build --version v0.2 --expect-pages 2

# 只检查已有 PDF 的页数、A4 尺寸与可抽取文本
python cv/tools/render_resume.py check-pdf \
  --pdf cv/deliverables/resume_zh_v0.2.pdf --expect-pages 2
```

若当前 Python 没有 `pypdf`，`check-pdf` 仍可检查页数与页面尺寸；文本检查请改用装有
`pypdf` 的解释器运行（`check-pdf` 不需要 PyYAML）。若浏览器不可用，`build` 仍会写出
HTML，但以退出码 3 结束并提示如何手动打印；详见 [`../README.md`](../README.md)。

## 冻结与覆盖保护

- 完成并检查某一版后运行 `freeze`，把 YAML、模板、HTML、PDF 的 SHA-256 写入
  [`../FROZEN.json`](../FROZEN.json)（`FROZEN.md` 是自动生成的人类可读摘要）。
- 冻结后，默认 `build` 会拒绝修改源文件或向 `deliverables/` 写入（防止覆盖成品）。
  复现验证请加 `--output-dir <临时目录>`；需要修改请用 `new-version` 新建版本。
- `--allow-overwrite` 是明确的逃生口，会破坏冻结校验值并打印警告，只应用于修复。
- 本模板目录的 `v0.1` 是占位模板，尚未冻结；已冻结的完整示例在
  [`../../examples/demo/`](../../examples/demo/README.md)。

## 交付前自查

1. `check-frozen` 或重建后的 `check-pdf` 通过；页数为预期值、页面为 A4 纵向。
2. 打开最终 PDF 逐页目检（不是旧文件、不是只看了 HTML）。
3. 搜索是否有 `[待填写：…]`、示例残留、真实敏感信息或跟踪参数。
4. 文件命名清晰，不含真实姓名等敏感信息（模板默认用 `resume_zh_<version>`）。

更完整的流程与冻结规则见 [`../README.md`](../README.md)，字段与写法见
[`../content/README.md`](../content/README.md) 与
[`../../profile/STYLE_GUIDE.md`](../../profile/STYLE_GUIDE.md)。
