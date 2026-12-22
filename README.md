# resume_public

> 把简历与面试准备做成一个可长期维护、能被 AI 接手的工程。

`resume_public` 是一套公开、脱敏的求职准备工作区：它不只给你一份简历模板或一份题库，而是把**如何盘点经历、沉淀证据、迭代简历、准备岗位、做模拟面试、复盘和维护项目**整理成可执行的工作流。

这个仓库既是**公开套件**（技能、模板、知识库、示例、工具），也是一份**可直接复制的工作区模板**。推荐用初始化器在仓库外创建私有副本，把你的真实材料写在那里：

```bash
git clone https://github.com/little-bird-vodka/resume_public.git
cd resume_public
python tools/init_workspace.py ../my-job-search
```

初始化后的 `my-job-search/` 就是你的私人工作区：可以直接用 AI 工具打开，也可以自己 `git init`、推到自己的私有远端。不要把真实简历、联系方式、雇主内部资料或面试原文写回这个公开仓库。

> 依赖：Python 3.9+、Git。初始化与审计只用标准库；构建/新建/冻结版本以及 `check-frozen` 需要 [PyYAML](https://pypi.org/project/PyYAML/)；生成 PDF 还需要 Chrome / Edge / Chromium 之一；PDF 文本检查可选 `pypdf`（可与 PyYAML 分属不同 Python 环境）。macOS / Linux 上若没有 `python`，改用 `python3`。

## 三分钟开始

1. 按上面的命令创建私有工作区，或直接用 GitHub 的 **Use this template** 生成自己的副本（**必须设为私有**；公开副本里不要填写真实材料）。
2. 用支持读取项目文件的 AI 工具打开 `my-job-search/`。
3. 粘贴下面这段：

   ```text
   请先阅读 AGENTS.md、README.md、CURRENT.md 和 ROADMAP.md，
   再按 skills/job-search-workspace/SKILL.md 的流程工作。

   我是：[当前岗位 / 年限 / 教育背景]
   目标：[目标岗位、城市、时间安排]
   已有材料：[简历、项目文档、业绩记录等所在位置或直接粘贴]
   约束：[页数、语言、是否保留学术成果等]

   请先盘点材料，建立事实与证据台账；不知道的写进 TBD，不要编造。
   然后给我一份精简的下一步计划和需要我确认的问题。
   ```

4. 之后通常沿着这条路径推进：

   - `evidence-ledger`：盘点真实经历，沉淀主张、证据、贡献边界和待确认项。
   - `resume-engineering`：从主档生成一版可投递简历，构建并检查 PDF。
   - `interview-prep`：针对目标岗位建题、练习、模拟面试、复盘。
   - `workspace-maintenance`：阶段收尾、文档同步、版本归档、隐私检查、冷启动验证。

## 为什么不只是“套个模板”

求职材料最容易坏在四个地方：

- **事实失真**：为了显得更强而改数字、放大职责，面试一追问就站不住。
- **版本失控**：直接在 PDF 上改字、覆盖旧稿，投出去之后说不清哪版是什么。
- **重复劳动**：换一个岗位就把简历重新写一遍，项目故事和知识笔记也不断重写。
- **无法交接**：过两周换个 agent、换台机器，就不知道做到哪了、哪些结论还没核实。

这套工作区用很朴素的工程办法处理它们：**单一事实源、证据分级、版本冻结、任务分层、自动检查、状态交接、隐私边界**。目标不是把求职变成文档工程，而是让你少在重复劳动和事实混乱上消耗注意力，把时间留给真正重要的定位、表达和面试练习。

## 这里有什么

| 路径 | 作用 |
|---|---|
| [`AGENTS.md`](./AGENTS.md) | AI 在这个工作区的行为规则、技能路由与红线 |
| [`CURRENT.md`](./CURRENT.md) / [`ROADMAP.md`](./ROADMAP.md) | 当前进度与本轮目标、优先级、取舍 |
| [`profile/`](./profile/README.md) | 个人事实主档、证据台账、风格指南、TBD |
| [`cv/`](./cv/README.md) | YAML 文案 → HTML/CSS 模板 → PDF、冻结清单、构建器与校验 |
| [`roles/`](./roles/README.md) | 每个目标岗位一个目录：调研、来源、轮次、准备计划、题单 |
| [`projects/`](./projects/README.md) | 项目事实卡：我做了什么、证据、边界、追问 |
| [`interviews/`](./interviews/README.md) | 练习记录、个人题库、模拟面试与真实面试复盘 |
| [`sources/`](./sources/README.md) | 原始材料与来源；敏感原件不纳入 Git |
| [`tasks/`](./tasks/README.md) / [`archive/`](./archive/README.md) | 可选：阶段性任务简报与历史周期归档 |
| [`maintenance/`](./maintenance/README.md) | 审计、文件索引、交接、冷启动与备份 |
| [`skills/`](./skills/README.md) | 5 个可复用的 Agent Skills |
| [`docs/`](./docs/workspace-model.md) | 方法手册：工作区模型、生命周期、简历方法、AI 协作、隐私与分享 |
| [`knowledge/`](./knowledge/README.md) | 通用 ML / LLM / coding / system design 学习与面试材料 |
| [`examples/demo/`](./examples/demo/README.md) | 明确标注为虚构的完整简历示例（YAML/HTML/PDF） |
| [`tools/`](./tools/init_workspace.py) | 初始化私有工作区、校验公开套件、校验工作区 |

## 5 个技能

技能采用通用的 Agent Skills 目录格式（`skills/<name>/SKILL.md`），不绑定某一家 AI 产品。支持自动发现技能的客户端可以按自己的方式安装；即使不安装，`AGENTS.md` 也会告诉 AI 按任务读取相应技能。

| 技能 | 什么时候用 | 核心产出 |
|---|---|---|
| [`job-search-workspace`](./skills/job-search-workspace/SKILL.md) | 开始/重启一轮求职、刚初始化、不知道下一步、周复盘 | 本轮目标、工作顺序、状态更新、下一步 |
| [`evidence-ledger`](./skills/evidence-ledger/SKILL.md) | 盘点履历、把散落材料变成事实、改写任何 bullet 或回答之前 | 主张卡、证据等级、贡献边界、TBD |
| [`resume-engineering`](./skills/resume-engineering/SKILL.md) | 建主简历、按岗位定制、改版、构建、验收、冻结 | 新版本 YAML、模板、HTML/PDF、验收记录 |
| [`interview-prep`](./skills/interview-prep/SKILL.md) | 岗位调研、安排复习、设计追问、模拟面试、复盘 | 岗位准备地图、题单、评分、弱项与后续动作 |
| [`workspace-maintenance`](./skills/workspace-maintenance/SKILL.md) | 阶段收尾、换机器/换 agent、周维护、公开分享前 | 同步后的状态文档、验证结果、提交记录、发布检查 |

推荐组合：`job-search-workspace` 定方向和边界；写任何事实性材料前过 `evidence-ledger`；简历由 `resume-engineering` 负责；面试由 `interview-prep` 负责；每次交付或阶段结束交给 `workspace-maintenance` 收口。

## 方法手册

- [`docs/workspace-model.md`](./docs/workspace-model.md)：为什么这样分层；个人事实、通用知识、岗位专项与来源各自放在哪里；角色和版本的生命周期。
- [`docs/lifecycle-playbook.md`](./docs/lifecycle-playbook.md)：从开启新一轮到归档复用的完整流程，以及日常/每周维护怎么做。
- [`docs/resume-playbook.md`](./docs/resume-playbook.md)：定位、证据、bullet 写法、版式、版本冻结、构建与验收。
- [`docs/agent-collaboration.md`](./docs/agent-collaboration.md)：怎样用人话给 AI 下任务、如何防它编造和跑偏、如何验收。
- [`docs/privacy-and-sharing.md`](./docs/privacy-and-sharing.md)：哪些东西永远不公开、如何脱敏、公开仓库与 Git 历史卫生。

## 简历模板与构建器

- 通用 YAML schema：`sections` 可自由组合段落、经历/项目/教育条目、技能等，不写死论文或学术结构。说明见 [`cv/content/README.md`](./cv/content/README.md)。
- 可复现的 A4 PDF 流水线：`new-version` → 编辑 YAML → `build` → 目检 PDF → `freeze`；冻结清单 `cv/FROZEN.json` 是机器可读权威，默认拒绝覆盖冻结源或产物。说明见 [`cv/README.md`](./cv/README.md)。
- 完整示例：[`examples/demo/`](./examples/demo/README.md)。示例中的人物、机构、项目、指标全部为虚构，仅展示写法与版式；**不要当成真实经历**。

## 通用知识包

`knowledge/` 是从一轮真实社招准备中沉淀、重写并脱敏的通用材料，适合做复习底稿、出题来源和 AI 的知识底座：

| 文件 | 内容 |
|---|---|
| [`knowledge/llm-fundamentals.md`](./knowledge/llm-fundamentals.md) | Transformer、attention、位置编码、MoE、推理与多模态基础 |
| [`knowledge/posttraining-rl.md`](./knowledge/posttraining-rl.md) | SFT、RLHF、PPO / DPO / GRPO / DAPO / GSPO / OPD、训练工程与诊断 |
| [`knowledge/system-design.md`](./knowledge/system-design.md) | 答题框架、SLO、容量、状态与一致性、降级、观测；附实时语音 agent 样题 |
| [`knowledge/interview-qa.md`](./knowledge/interview-qa.md) | 跨主题高频题库：考察点、答题骨架、追问与常见坑 |
| [`knowledge/speech-and-audio.md`](./knowledge/speech-and-audio.md) | 语音与音频面试速查 |
| [`knowledge/coding/`](./knowledge/coding/README.md) | 45 分钟手写训练法、12 道模型/loss 题、5 道可运行的数据 coding 题 |

这些内容只代表**通用知识整理**，不等于你的个人经历，也不能替代目标岗位的 JD 与最新公开资料。技术事实和外部信息有保质期：面试前请核对论文、官方文档或岗位页面，并在岗位目录记录访问日期。Coding 包中的 PyTorch 参考实现未在无 PyTorch 的构建环境执行，验证边界见 [`knowledge/coding/reference/TEST_OUTPUT.txt`](./knowledge/coding/reference/TEST_OUTPUT.txt) 与各文档说明。

## 维护与验证

在公开套件或初始化后的工作区根目录运行：

```bash
python tools/validate_kit.py                 # 公开套件：结构、链接、示例语法、冷启动烟雾测试
python tools/init_workspace.py ../my-job-search

# 初始化后的工作区里：
python tools/audit_workspace.py --write-index
python tools/audit_workspace.py
python cv/tools/render_resume.py check-frozen
```

- 公开套件校验：当前结构、技能 frontmatter、Markdown 相对链接、JSON/YAML 语法（YAML 语法需要 PyYAML；未安装时只做结构检查）、敏感模式、模板/示例冻结哈希，以及一次临时冷启动初始化与工作区审计。
- 工作区审计：必需入口、相对链接、明显凭据模式、冻结哈希、文件索引；占位符只作提醒，不阻止你逐步填写。
- 本仓库的简历示例在 Windows + Chrome 上完成过构建、冻结、页面渲染与文本抽取检查；不同平台/浏览器上的字体与分页可能略有差异，请始终以你实际生成的 PDF 为准。更详细的方法与限制见 `cv/README.md` 和 `examples/demo/README.md`。
- 临时目录：浏览器 profile 默认在系统临时目录创建并自动清理；可用 `cv/tools/render_resume.py build --temp-dir <目录>` 或公开套件校验时设 `RESUME_PUBLIC_TMP=<目录>` 将临时文件定向到工作区。

## 使用边界

- **公开仓库只放通用内容。** 请不要把真实简历、联系方式、雇主内部资料、面试原文、客户数据或未公开成果提交到本仓库；初始化器会创建仓库外的新目录。
- **示例是虚构的。** `examples/demo/` 中的人名、公司、学校、数字、成果都只用于演示版式与写法，不对应任何真实个人或机构。
- **工具不替代判断。** 自动校验只能发现结构、链接、页数和格式问题，不能证明每条经历真实、每个技术结论最新。事实由你确认，外部信息以原始来源为准。
- **不是 offer 保证。** 这套方法旨在提高准备效率和表达质量，不承诺任何面试或录用结果。
- **贡献与反馈。** 欢迎提交 issue 或 PR 改进模板、题库和工具；请保持通用、脱敏，并在提交前运行 `python tools/validate_kit.py`。公开 issue 中不要贴真实个人材料。

## License

原创代码与文档采用 [MIT License](./LICENSE)。引用的论文、官方文档和其他第三方材料仍归原作者所有；本仓库只提供链接与转述，不重新分发原始论文或受限内容。
