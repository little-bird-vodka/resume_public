# 我的求职工作区

> 这个目录由 [resume_public](https://github.com/little-bird-vodka/resume_public) 初始化。它是你的**私人工作区**：可以写真实经历，但请把它放在**私有** Git 仓库或仅本地保存，不要提交到公开套件仓库。

## 从这里开始

第一次使用，按顺序读：

1. [`AGENTS.md`](./AGENTS.md)：AI 在这个工作区的行为规则、技能路由与禁止事项。
2. [`CURRENT.md`](./CURRENT.md)：现在处于什么阶段、唯一下一步是什么。
3. [`ROADMAP.md`](./ROADMAP.md)：本轮目标、取舍与里程碑。
4. [`profile/README.md`](./profile/README.md)：先填个人事实主档，再写简历。

然后打开 AI 工具，把这个目录作为工作区，粘贴：

```text
请先阅读 AGENTS.md、README.md、CURRENT.md 和 ROADMAP.md，
再按 skills/job-search-workspace/SKILL.md 的流程工作。
先帮我盘点材料、建立事实与证据台账；不知道的写进 TBD，不要编造。
```

一个更完整的第一轮指令见 [`docs/agent-collaboration.md`](./docs/agent-collaboration.md)。

## 目录地图

| 路径 | 放什么 | 谁维护 |
|---|---|---|
| [`profile/`](./profile/README.md) | **唯一事实主档**、证据台账、个人风格指南、TBD | 事实以用户确认为准，AI 协助整理 |
| [`cv/`](./cv/README.md) | 简历 YAML 文案、版本模板、构建工具、HTML/PDF、冻结清单 | `resume-engineering` 技能 |
| [`roles/`](./roles/README.md) | 每个目标岗位一个目录：调研、轮次、来源、题单、状态 | `interview-prep` 技能 |
| [`projects/`](./projects/README.md) | 自己的项目/论文细节、贡献边界、追问准备 | 用户 + `evidence-ledger` |
| [`interviews/`](./interviews/README.md) | 练习记录、模拟面试复盘、岗位题库 | `interview-prep` 技能 |
| [`sources/`](./sources/README.md) | 原始材料及其出处；敏感原件不纳入 Git | 用户管理 |
| [`tasks/`](./tasks/README.md) | 可选：保存用户给过的阶段性任务简报（不自动重跑） | 用户 / AI |
| [`archive/`](./archive/README.md) | 可选：旧周期的交接、路线图与历史 | `workspace-maintenance` 技能 |
| [`maintenance/`](./maintenance/README.md) | 审计/索引命令、交接和冷启动说明 | `workspace-maintenance` 技能 |
| [`skills/`](./skills/README.md) | 随工作区复制的 5 个 AI 技能 | 上游套件，可按需定制 |
| [`docs/`](./docs/workspace-model.md) | 方法手册：组织方式、生命周期、简历、AI 协作、隐私 | 上游套件 |
| [`knowledge/`](./knowledge/README.md) | 通用 ML / LLM / coding / system design 知识包 | 上游套件，可自行补充 |
| [`examples/`](./examples/demo/README.md) | 上游的虚构示例，仅作写法与版式参考 | 参考，不要当真实经历 |

`CURRENT.md` 是实时状态入口；各目录的 README 是局部入口；`ROADMAP.md` 管本轮目标和取舍。旧聊天、旧摘要只作导航，不能覆盖当前文件和用户的新决定。

## 常用命令

在**工作区根目录**运行：

```bash
# 校验必需文件、相对链接、明显敏感模式、冻结版本；--write-index 顺便更新文件索引
python tools/audit_workspace.py --write-index
python tools/audit_workspace.py

# 简历：先看命令帮助与 cv/README.md
python cv/tools/render_resume.py --help
python cv/tools/render_resume.py new-version --from-version v0.1 --to-version v0.2
# 编辑 cv/content/resume_zh_v0.2.yaml（占位模板默认 1 页）；内容定稿后再按目标页数检查：
python cv/tools/render_resume.py build --version v0.2 --expect-pages 2
python cv/tools/render_resume.py check-frozen
```

依赖：Python 3.9+，审计只用标准库；构建简历需要 PyYAML 与 Chrome / Edge / Chromium（详见 [`cv/README.md`](./cv/README.md)）。PDF 的页数与文本检查在安装 `pypdf` 时会更完整，但不强制。

## 建议的工作节奏

- **第一天**：填 `profile/MASTER_FACTS.md` 和 `EVIDENCE_LEDGER.md`；确定 `ROADMAP.md` 的目标和时间窗；不要急着排版。
- **每次写简历**：先过 `evidence-ledger`，再通过 `resume-engineering` 新建版本；不要直接改旧 PDF。
- **每个岗位**：在 `roles/<slug>/` 留下面试调研、来源、准备地图和复盘；结束的岗位标 `closed`，不删除。
- **每次面试/模拟后**：24 小时内写复盘；只留 1–3 个下一轮动作。
- **每周或阶段结束**：运行 `workspace-maintenance` 的收尾清单：同步 `CURRENT.md` / `ROADMAP.md`、验证、提交、写清唯一下一步。
- **持续积累**：把可复用原理写进 `knowledge/`（或上游知识包），把个人事实放 `profile/` / `projects/`，不要把二者混在一起。

## 隐私与公开

- 这个工作区可能包含真实姓名、联系方式、雇主和面试信息。**默认按私有材料处理**：使用私有仓库、磁盘加密或你信任的备份方式，不要把敏感原文发到公开 issue、公开仓库或公开分享里。
- `sources/private/` 已在 `.gitignore` 中；更敏感的原件（证件、合同、内部邮件、录音、客户资料）建议根本不要放进本工作区，或另行加密保存。
- 如果你要参考本套件制作公开材料，请读 [`docs/privacy-and-sharing.md`](./docs/privacy-and-sharing.md)，按 `skills/workspace-maintenance/references/release-checklist.md` 另行创建干净、脱敏的公开内容；不要把整个私人工作区改成公开。
- 上游套件与参考文档均为通用材料，不构成录用保证；`examples/` 中所有个人与数字均为虚构演示。

## 更新上游套件

上游的 `docs/`、`skills/`、`knowledge/` 可以独立更新。需要同步时，把上游对应目录复制覆盖到本工作区前，先用 Git 保留本地改动并检查 diff；不要用上游空白模板覆盖你自己的 `profile/`、`cv/`、`roles/`、`projects/`、`interviews/`。
