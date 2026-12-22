# Skills

这里放 5 个可复用的 Agent Skills。每个技能是一个目录，核心入口为 `SKILL.md`，需要时才读 `references/` 里的清单或协议。格式遵循通用的 Agent Skills 约定（YAML frontmatter + Markdown 正文），不绑定特定 AI 产品。

## 五个技能

| 技能 | 触发场景 | 核心交付 |
|---|---|---|
| [`job-search-workspace`](./job-search-workspace/SKILL.md) | 开始/重启求职、初始化、路线不清、周复盘 | 目标、顺序、状态与下一步 |
| [`evidence-ledger`](./evidence-ledger/SKILL.md) | 盘点经历、核实事实、写/审任何事实性表述 | 主张卡、证据等级、边界、TBD |
| [`resume-engineering`](./resume-engineering/SKILL.md) | 主简历、岗位定制、改版、构建、验收、冻结 | 新版本文件、构建结果、检查记录 |
| [`interview-prep`](./interview-prep/SKILL.md) | 岗位调研、复习计划、题单、模拟面试、复盘 | 准备地图、练习记录、评分与弱项 |
| [`workspace-maintenance`](./workspace-maintenance/SKILL.md) | 收尾、交接、周维护、公开分享前 | 同步状态、验证结果、提交与检查记录 |

## 怎么让 AI 用起来

**方式 A：直接告诉它读文件（所有 AI 工具都适用）**

```text
请先读 AGENTS.md 和 skills/interview-prep/SKILL.md，然后按其中的流程帮我做一次模拟面试。
```

工作区的 `AGENTS.md` 里有技能路由表；即使客户端不会自动发现技能，AI 也能按需读取。

**方式 B：安装到支持自动发现技能的工具**

把 `skills/<name>/` 整个目录复制到你的 AI 工具约定的技能目录（不同产品的目录位置不同，以其文档为准；例如 DSH 读取 `$DSH_AGENTS_HOME/skills/`）。保留目录名与 `SKILL.md` 文件名。不要只复制 `SKILL.md` 而丢掉旁边的 `references/`。

**方式 C：按需复制**

只把某个技能和它引用的 `docs/`、`knowledge/` 带到别的项目；保持相对路径或自行改成可访问的路径。

## 组合方式

```text
job-search-workspace（定方向和下一步）
   ├── evidence-ledger（事实与边界）──→ resume-engineering（写、构建、冻结）
   ├── interview-prep（准备、模拟、复盘）
   └── workspace-maintenance（同步、验证、交接、发布）
```

- 写任何会出现在简历、面试回答或公开材料里的事实性表述前，先过 `evidence-ledger`。
- 简历的版本、构建、冻结和排版由 `resume-engineering` 负责，不要把大段流程塞进调度技能。
- 模拟面试前先有岗位准备地图和少量事实卡，不要在零素材的情况下让 AI 凭空出题。
- 每次“大功告成”的错觉出现时，用 `workspace-maintenance` 做一次收口。

## 自定义技能

- 项目特定的经验可以新增技能或补到已有 `references/`；不要把真实姓名、公司内部资料、面试原文、联系方式写进技能。
- 技能描述（frontmatter 的 `description`）决定AI 何时会主动读取它：写清“什么时候用”比堆关键词有效。
- 在公开套件里改完运行 `python tools/validate_kit.py`；在私有工作区里改完运行 `python tools/audit_workspace.py`。如果改了技能路径，记得同步 `AGENTS.md` 与根 `README.md`。
- 技能里的相对链接都相对于仓库/工作区根目录：`../../docs/`、`../../knowledge/`、`../../profile/`、`../../cv/`、`../../roles/` 等；公开套件与初始化后的私有工作区使用同一套目录结构。单独搬走某个技能时，请一并带上它引用的文件，或修改链接。
