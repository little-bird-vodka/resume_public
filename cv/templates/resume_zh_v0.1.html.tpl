<!doctype html>
<!--
  resume_zh_v0.1.html.tpl — 与内容分离的 A4 简历版式模板。

  * 改内容：编辑 content/*.yaml，然后重新构建；不要手改生成的 HTML。
  * 改版式：先 new-version 复制出新的 YAML 与模板，再改新模板；已冻结版本不回写。
  * 本模板由构建器注入五类占位符（LANG、DOCUMENT_TITLE、RESUME_BODY、
    FOOTER_LEFT_CSS、PAGE_COUNTER_CSS）；每个必须恰好出现一次。
  * 本文件只负责样式与骨架，具体字段含义见 ../content/README.md。
-->
<html lang="{{LANG}}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{DOCUMENT_TITLE}}</title>
  <style>
    :root {
      --ink: #18232e;
      --muted: #5f6e7c;
      --navy: #123a57;
      --accent: #0b678f;
      --rule: #2f7aa8;
      --line: #d8e3eb;
      --soft: #edf5fa;
      --soft-border: #cbdde9;
      --screen-bg: #e9eef3;
      /* 中文字体优先用系统常见且 ToUnicode 映射正常的字体；Windows 先命中
         Microsoft YaHei，Linux 先命中 Noto Sans CJK SC，macOS 先命中 PingFang SC。 */
      --font-sans: "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
        "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", "Segoe UI",
        "Helvetica Neue", Arial, sans-serif;
    }

    /* A4 纵向；页脚/页码由 @page 页边距框生成（新版本 Chromium 支持）。 */
    @page {
      size: A4;
      margin: 14mm 14mm 18mm 14mm;
      @bottom-left {
        content: {{FOOTER_LEFT_CSS}};
        font-family: "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
          "PingFang SC", "Segoe UI", sans-serif;
        font-size: 7.6pt;
        color: #6c7a88;
      }
      @bottom-right {
        content: {{PAGE_COUNTER_CSS}};
        font-family: "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
          "PingFang SC", "Segoe UI", sans-serif;
        font-size: 7.6pt;
        color: #6c7a88;
      }
    }

    * { box-sizing: border-box; }
    html {
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
      -webkit-text-size-adjust: 100%;
    }
    body {
      margin: 0;
      color: var(--ink);
      background: #fff;
      font-family: var(--font-sans);
      font-size: 9.35pt;
      line-height: 1.56;
      font-weight: 400;
      text-rendering: optimizeLegibility;
    }
    a { color: inherit; text-decoration: none; }
    p { margin: 0; }

    /* 屏幕预览：模拟 A4 纸张；打印时在 @page 中处理页边距，不需要 .sheet 内边距。 */
    @media screen {
      body { background: var(--screen-bg); padding: 24px 12px; }
      .sheet {
        width: 210mm;
        min-height: 297mm;
        margin: 0 auto;
        padding: 14mm 14mm 18mm;
        background: #fff;
        box-shadow: 0 3mm 10mm rgba(20, 40, 60, 0.14);
      }
    }
    @media screen and (max-width: 860px) {
      body { padding: 0; }
      .sheet { width: auto; min-height: 0; padding: 22px 18px 26px; box-shadow: none; }
    }

    .sheet { width: auto; }
    .hero {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 8mm;
      padding-top: 3.2mm;
      border-top: 1.1mm solid var(--navy);
    }
    .hero-main { min-width: 0; }
    h1 {
      margin: 0;
      color: var(--navy);
      font-size: 23pt;
      font-weight: 700;
      line-height: 1.1;
      letter-spacing: 0.09em;
    }
    .headline {
      margin-top: 1.9mm;
      color: var(--accent);
      font-size: 10.3pt;
      font-weight: 600;
      line-height: 1.45;
      letter-spacing: 0.035em;
    }
    .contact-list {
      display: grid;
      grid-template-columns: repeat(2, max-content);
      justify-content: end;
      align-content: end;
      column-gap: 5.2mm;
      row-gap: 0.95mm;
      margin: 0;
      padding: 0;
      list-style: none;
      color: var(--ink);
      font-size: 8.55pt;
      line-height: 1.42;
    }
    .contact-list li {
      display: flex;
      align-items: baseline;
      gap: 1.15mm;
      white-space: nowrap;
    }
    .contact-label {
      color: var(--muted);
      font-size: 7.8pt;
      font-weight: 600;
      letter-spacing: 0.03em;
    }
    .contact-list a {
      color: var(--ink);
      border-bottom: 0.2mm dotted #a9bfce;
      padding-bottom: 0.12mm;
    }

    .disclaimer {
      display: flex;
      align-items: flex-start;
      gap: 2mm;
      margin: 0 0 3.6mm;
      padding: 2.1mm 2.8mm;
      border: 0.3mm solid #e6c48f;
      border-left: 1.15mm solid #c97a12;
      border-radius: 1mm;
      background: #fff8ec;
      color: #7b4a0c;
      font-size: 8.3pt;
      line-height: 1.5;
    }
    .disclaimer-mark {
      flex: 0 0 auto;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 3.3mm;
      height: 3.3mm;
      margin-top: 0.25mm;
      border-radius: 50%;
      background: #c97a12;
      color: #fff;
      font-size: 7.3pt;
      font-weight: 700;
      line-height: 1;
    }

    .section { margin-top: 4.9mm; }
    .section-title {
      margin: 0 0 2.2mm;
      padding: 0 0 1.25mm;
      border-bottom: 0.35mm solid var(--line);
      color: var(--navy);
      font-size: 11.6pt;
      font-weight: 700;
      line-height: 1.25;
      letter-spacing: 0.08em;
    }
    .section-title::before {
      content: "";
      display: inline-block;
      width: 1.1mm;
      height: 3.9mm;
      margin-right: 2.2mm;
      vertical-align: -0.35mm;
      border-radius: 0.6mm;
      background: var(--rule);
    }
    .section.compact { margin-top: 3.9mm; }
    .section.compact .section-title { margin-bottom: 1.7mm; }

    .prose {
      color: #1d2934;
      font-size: 9.4pt;
      line-height: 1.68;
    }

    /* 主要流式容器刻意使用普通块级布局：flex 跨页时会让 Chromium 的
       PDF 内容流与阅读顺序不一致，影响复制/ATS 文本抽取。 */
    .entry + .entry { margin-top: 3.8mm; }
    .entry-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 4mm;
      margin-bottom: 1.05mm;
    }
    .entry-ident {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      column-gap: 2mm;
      row-gap: 0.3mm;
      min-width: 0;
    }
    .entry-heading {
      margin: 0;
      color: var(--navy);
      font-size: 10.15pt;
      font-weight: 700;
      line-height: 1.4;
      letter-spacing: 0.01em;
    }
    .entry-subheading {
      color: var(--accent);
      font-size: 9.3pt;
      font-weight: 600;
      line-height: 1.4;
    }
    .entry-subheading::before {
      content: "·";
      margin-right: 1.6mm;
      color: #93a8b8;
      font-weight: 400;
    }
    .entry-meta {
      flex: 0 0 auto;
      color: var(--muted);
      font-size: 8.55pt;
      line-height: 1.5;
      white-space: nowrap;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    .entry-summary {
      margin: 0 0 1.05mm;
      color: #2a3743;
      font-size: 9.3pt;
      line-height: 1.56;
    }
    .entry-details {
      margin: 0;
      color: var(--muted);
      font-size: 8.9pt;
      line-height: 1.55;
    }
    .entry-details + .bullets { margin-top: 1.2mm; }

    .bullets {
      margin: 1mm 0 0;
      padding: 0;
      list-style: none;
    }
    .bullets li + li { margin-top: 1.2mm; }
    .bullets li {
      margin: 0;
      padding-left: 4.1mm;
      color: #1b2732;
      font-size: 9.2pt;
      line-height: 1.58;
    }
    .bullets li::before {
      content: "";
      display: inline-block;
      width: 1.25mm;
      height: 1.25mm;
      margin-left: -4.1mm;
      margin-right: 2.85mm;
      vertical-align: 0.16em;
      border-radius: 50%;
      background: var(--rule);
    }
    .lead {
      display: inline-block;
      margin: 0 0.9mm 0.1mm 0;
      padding: 0.12mm 1.15mm 0.28mm;
      border-radius: 0.75mm;
      background: var(--soft);
      color: #0b557e;
      font-size: 8.3pt;
      font-weight: 700;
      line-height: 1.38;
      letter-spacing: 0.015em;
    }
    .metric { color: #075f8b; font-weight: 700; }
    strong { color: #0a1a27; font-weight: 700; }
    em { font-style: italic; }

    .tags {
      display: flex;
      flex-wrap: wrap;
      gap: 1.1mm;
      margin-top: 1.25mm;
    }
    .tag {
      display: inline-block;
      padding: 0.2mm 1.15mm 0.28mm;
      border: 0.18mm solid #d5e2ec;
      border-radius: 0.9mm;
      background: #f7fafc;
      color: #4d6172;
      font-size: 7.85pt;
      line-height: 1.45;
    }

    .skills {
      margin: 0;
    }
    .skill-row + .skill-row { margin-top: 1.25mm; }
    .skill-row {
      display: grid;
      grid-template-columns: 27mm 1fr;
      align-items: baseline;
      column-gap: 2.4mm;
    }
    .skill-row dt {
      color: var(--navy);
      font-size: 9.05pt;
      font-weight: 700;
      line-height: 1.55;
    }
    .skill-row dd {
      margin: 0;
      color: #253340;
      font-size: 9.1pt;
      line-height: 1.55;
    }

    @media print {
      .section-title,
      .entry-head,
      .entry-summary,
      .entry-details { break-after: avoid; }
      .entry-head,
      .entry-summary,
      .bullets li,
      .skill-row,
      .tag,
      .disclaimer { break-inside: avoid; }
      .entry, .section { break-inside: auto; }
      p, li { orphans: 2; widows: 2; }
    }
  </style>
</head>
<body>
  <main class="sheet">
{{RESUME_BODY}}
  </main>
</body>
</html>
