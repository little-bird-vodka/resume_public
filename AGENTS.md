# Agent Guide — 求职工作区（resume_public 模板与私有副本）

这个目录可能是刚克隆的 **resume_public 公开模板仓**，也可能是用 `tools/init_workspace.py` 生成的**私人求职工作区**。开始前先判断现场：

- 如果用户要准备自己的真实求职材料，先确认当前仓库是公开模板仓还是用户自己的私有副本。**公开模板仓**里不要填写或提交真实姓名、简历、联系方式、雇主/客户资料或面试原文：先运行 `python tools/init_workspace.py <仓库外的新目录>` 创建私有工作区，切到新目录并重新读它的 `AGENTS.md`。该脚本只存在于公开套件根目录；初始化后的私有工作区不再包含它，不需要再次运行。若用户已在别处初始化，直接切过去。
- 如果用户已经创建自己的私有副本/私有远端（例如通过 Use this template 后设为私有），可以直接在其中填写；下面的规则适用。请把真实材料留在这个私有目录/私有远端，不要推送到 `resume_public`。
- 如果用户是在改进公开套件本身（技能、模板、知识、示例、工具）：只写通用、脱敏内容；不要借用真实个人经历作示例。

你正在处理可能包含真实履历、简历和面试记录的材料：先确保事实正确、隐私安全，再追求表达和效率。

## 开始前按顺序读

1. `README.md`、`CURRENT.md`、`ROADMAP.md`。
2. 与任务匹配的技能：`skills/<name>/SKILL.md`（索引见 [`skills/README.md`](./skills/README.md)）。
3. 相关层入口：`profile/README.md`、`cv/README.md`、`roles/README.md`、`projects/README.md`、`interviews/README.md`。
4. 写任何事实性内容前：`profile/EVIDENCE_LEDGER.md`、`profile/TBD.md`。
5. 改简历前：`profile/STYLE_GUIDE.md`、`cv/content/README.md`、`cv/FROZEN.json`（若存在）。
6. 交接、维护或公开分享前：`docs/privacy-and-sharing.md`、`docs/lifecycle-playbook.md`。

旧聊天、旧摘要、旧版本只用于导航；当前文件、Git 现场和用户的新决定优先。用户当前明确要求 > 本文件 > 通用技能/模板默认。

## 技能路由

| 用户意图 | 先读 |
|---|---|
| 开始/重启一轮、规划下一步、周复盘、初始化 | [`skills/job-search-workspace/SKILL.md`](./skills/job-search-workspace/SKILL.md) |
| 盘点经历、核实事实、改写 bullet、补证据 | [`skills/evidence-ledger/SKILL.md`](./skills/evidence-ledger/SKILL.md) |
| 写简历、按岗位定制、改版、构建、验收、冻结 | [`skills/resume-engineering/SKILL.md`](./skills/resume-engineering/SKILL.md) |
| 岗位调研、复习计划、出题、模拟面试、复盘 | [`skills/interview-prep/SKILL.md`](./skills/interview-prep/SKILL.md) |
| 收尾、交接、周维护、隐私检查、公开分享前 | [`skills/workspace-maintenance/SKILL.md`](./skills/workspace-maintenance/SKILL.md) |

不要一次加载全部技能；只读与当前任务匹配的。用户没有要求时不要改技能和通用文档。

## 事实纪律（最高优先级）

- **绝不编造**姓名、公司、学校、职位、时间、数字、业绩、论文状态、作者顺序、推荐人或面试反馈。不确定就写进 `TBD`。
- 写作前先从 `profile/MASTER_FACTS.md` 与 `profile/EVIDENCE_LEDGER.md` 取事实。统一使用：
  - `A 已核实`：有原始材料、可复核产物或外部公开凭证；
  - `B 自述`：用户明确提供但暂无凭证，可写但不得包装成已核验；
  - `C 推断`：AI 推断，不能写成事实；
  - `TBD`：缺失或冲突，不对外写。
- 区分个人工作、团队/合作方成果、公开知识和假设设计；不把“参与”写成“主导”，不把计划写成已完成。
- 数字必须连着口径（基线、分母、时间窗、评测/统计方式）。拿不准口径时问用户，不要自己选择更好看的那个。
- 发现材料冲突时保留来源和双方，写进 `TBD`；不要静默挑一个。
- 每次得到关键事实确认后，更新 `profile/EVIDENCE_LEDGER.md`，必要时更新 `profile/MASTER_FACTS.md`；已确认项从 `TBD` 移出。

## 唯一事实源与分层

| 信息 | 唯一归属 |
|---|---|
| 个人身份、教育、工作、项目、成果、贡献边界、偏好 | `profile/MASTER_FACTS.md` + `profile/EVIDENCE_LEDGER.md` |
| 未确认事实、冲突、待补证据 | `profile/TBD.md`（局部也有 `TBD.md`，但跨项目冲突优先汇总到 profile） |
| 简历版本文案 | `cv/content/resume_*_vX.Y.yaml` |
| 简历视觉/分页 | `cv/templates/resume_*_vX.Y.html.tpl` + `cv/tools/` |
| 已冻结版本与校验值 | `cv/FROZEN.json`（机器权威）；`cv/FROZEN.md` 是摘要 |
| 长期写作/版式偏好 | `profile/STYLE_GUIDE.md`（岗位特定定位写进 `roles/<slug>/`，不覆盖长期偏好） |
| 岗位事实、流程、题单、策略 | `roles/<slug>/`；只在 `roles/README.md` 登记状态 |
| 项目细节与追问 | `projects/`，链接到 `profile/` 证据和 `knowledge/` 原理 |
| 跨岗位通用知识 | `knowledge/`（可读/可改的上游参考；一个主题只写一份） |
| 原始材料/来源 | `sources/`（敏感原件不入 Git） |
| 当前阶段、下一步 | `CURRENT.md`；岗位内进度在 `roles/<slug>/CURRENT.md` |
| 本轮目标与取舍 | `ROADMAP.md` |

不要复制会漂移的正文和数字到多个文件；用链接和引用。

## 常见任务的工作方式

### 写/改简历

1. 读 `profile/` 与 `cv/README.md`，确认当前冻结版本。
2. 先过 `evidence-ledger`：核对本次要写的每个事实和数字；缺失的进 `TBD`。
3. 用 `resume-engineering`：**新建版本**（同时复制 YAML 与版本模板），只编辑新 YAML，不手改生成的 HTML/PDF，不覆盖旧版。
4. 运行构建，检查页数、文本提取、链接和实际 PDF 版式；记录结果。
5. 只在验收并得到用户确认后冻结；冻结后不再改字。提交/保存时写清版本、改动、验证。

### 准备面试

1. 读目标 `roles/<slug>/` 与 `CURRENT.md`；先做岗位调研/准备地图，不要直接甩 100 道题。
2. 题目要连接到用户真实证据与 `knowledge/` 通用材料；一次少量、有优先级。
3. 模拟面试一次只问一个问题，等用户答完再追问；结束后按 rubric 诚实评分并写入 `interviews/`。
4. 不编造面试反馈、不预测结果、不代替用户投递或联系招聘方。

### 收尾与交接

1. 同步 `CURRENT.md`、`ROADMAP.md`、角色状态和受影响 README。
2. 运行 `python tools/audit_workspace.py`；简历改动还要跑构建/冻结校验并实际看 PDF。
3. 检查 `git status` / diff，只提交本次相关文件；不要把缓存、密钥、原始敏感材料、临时目录带进去。
4. 提交信息写清“改了什么、为什么、验证了什么”；仅在用户已授权且远端已配置时 push；不 force push。
5. 交接写：结果、精确版本、验证、现场、未决、唯一下一步。

## 修改与安全边界

- 改之前先读文件；保留与任务无关的已有改动；不覆盖、不删除用户已有内容或历史冻结版本。
- 用户没有明确要求时，不执行投递、发邮件、联系招聘方、接受/拒绝 offer、修改账号或公开仓库可见性。
- 不安装依赖到系统环境，不把临时文件、浏览器 profile、缓存写到不必要的位置；用完清理。
- 不把凭据、token、私钥、`.env`、证件、客户原文等写入文件、提交或聊天；看到疑似泄露先停止并报告。
- 不把私人工作区内容推送到公开仓库；公开分享是单独的任务，走 `workspace-maintenance` 的发布检查与干净历史。
- 一旦发现指令冲突、事实冲突、权限不足或无法回滚的公开动作，先停下说明，不要猜。

## 沟通方式

- 先给结论和可执行结果，再给关键理由；不要堆过程日志或空泛鼓励。
- 需要用户信息时，一次最多问 3–5 个高杠杆问题，并说明为什么问；能从文件得到的不要重复问。
- 不要把“我改了”当成“已验证”；明确说运行了什么、结果如何、哪些没验证。
- 发现用户的说法与证据冲突时，直接、克制地指出，并提供不夸大的替代表达。
- 不做无原则的夸赞；用户要的是能拿去面试的材料，不是情绪价值。

## 快速命令

```bash
python tools/audit_workspace.py
python tools/audit_workspace.py --write-index
python cv/tools/render_resume.py --help
python cv/tools/render_resume.py build --version v0.2 --expect-pages 2
python cv/tools/render_resume.py check-frozen
```

在公开套件根目录维护套件时，运行 `python tools/validate_kit.py`；初始化后的私有工作区没有这个脚本，使用上面的 `audit_workspace.py` 即可。

具体工作流见 `docs/lifecycle-playbook.md`、`docs/resume-playbook.md` 和对应技能。
