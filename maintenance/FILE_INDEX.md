# 逐文件目录

由 `python tools/audit_workspace.py --write-index` 自动生成；不要手工编辑。
每个纳入工作区的文件都有一行用途说明；依赖缓存、凭据与本地导出不在其中。

## 根目录

| 文件 | 用途 |
|---|---|
| [.gitattributes](<../.gitattributes>) | 仓库忽略与字节保护配置 |
| [.gitignore](<../.gitignore>) | 仓库忽略与字节保护配置 |
| [AGENTS.md](<../AGENTS.md>) | AI 启动顺序、事实纪律、技能路由与写入/验证规则 |
| [CURRENT.md](<../CURRENT.md>) | 当前状态、最近验证、阻塞与唯一下一步（实时交接入口） |
| [LICENSE](<../LICENSE>) | 文件 · LICENSE |
| [README.md](<../README.md>) | 工作区入口：导航、最短上手路径与常用命令 |
| [ROADMAP.md](<../ROADMAP.md>) | 本轮目标、阶段、优先级与已确认取舍 |

## archive

| 文件 | 用途 |
|---|---|
| [archive/README.md](<../archive/README.md>) | 旧周期与旧入口的归档规则 |

## cv

| 文件 | 用途 |
|---|---|
| [cv/FROZEN.json](<../cv/FROZEN.json>) | 冻结版本的机器可读校验清单 |
| [cv/FROZEN.md](<../cv/FROZEN.md>) | 冻结版本的人类可读摘要 |
| [cv/README.md](<../cv/README.md>) | 简历版本、构建与冻结入口 |
| [cv/content/README.md](<../cv/content/README.md>) | 简历 YAML schema 与编辑说明 |
| [cv/content/resume_zh_v0.1.yaml](<../cv/content/resume_zh_v0.1.yaml>) | 简历内容源 · resume_zh_v0.1.yaml |
| [cv/deliverables/README.md](<../cv/deliverables/README.md>) | 简历工程文件 · README.md |
| [cv/templates/resume_zh_v0.1.html.tpl](<../cv/templates/resume_zh_v0.1.html.tpl>) | 简历 HTML/CSS 版本模板 · resume_zh_v0.1.html.tpl |
| [cv/tools/build_resume_html.py](<../cv/tools/build_resume_html.py>) | 简历构建/校验工具 · build_resume_html.py |
| [cv/tools/render_resume.py](<../cv/tools/render_resume.py>) | 简历构建/校验工具 · render_resume.py |

## docs

| 文件 | 用途 |
|---|---|
| [docs/agent-collaboration.md](<../docs/agent-collaboration.md>) | 如何驱动 AI、验证结果与防止跑偏 |
| [docs/lifecycle-playbook.md](<../docs/lifecycle-playbook.md>) | 从启动到归档的完整工作流与维护节奏 |
| [docs/privacy-and-sharing.md](<../docs/privacy-and-sharing.md>) | 隐私、脱敏与公开发布边界 |
| [docs/resume-playbook.md](<../docs/resume-playbook.md>) | 简历写作、版式、版本与验收方法 |
| [docs/workspace-model.md](<../docs/workspace-model.md>) | 工作区模型：分层、唯一事实源与生命周期 |

## examples

| 文件 | 用途 |
|---|---|
| [examples/demo/FROZEN.json](<../examples/demo/FROZEN.json>) | 虚构示例 · FROZEN.json |
| [examples/demo/FROZEN.md](<../examples/demo/FROZEN.md>) | 虚构示例 · 冻结版本清单 |
| [examples/demo/README.md](<../examples/demo/README.md>) | 虚构示例 · 虚构示例：一份通用技术候选人的两页简历 |
| [examples/demo/content/resume_zh_v0.1-demo.yaml](<../examples/demo/content/resume_zh_v0.1-demo.yaml>) | 虚构示例 · 虚构示例（DEMO）· resume_zh_v0.1-demo.yaml |
| [examples/demo/deliverables/resume_zh_v0.1-demo.html](<../examples/demo/deliverables/resume_zh_v0.1-demo.html>) | 虚构示例 · resume_zh_v0.1-demo.html |
| [examples/demo/deliverables/resume_zh_v0.1-demo.pdf](<../examples/demo/deliverables/resume_zh_v0.1-demo.pdf>) | 虚构示例 · H��S���y�+�ys�V�����Zs儻����d�<���z��ԫj�Q�g�����\����^޻�8����)���� |
| [examples/demo/templates/resume_zh_v0.1-demo.html.tpl](<../examples/demo/templates/resume_zh_v0.1-demo.html.tpl>) | 虚构示例 · resume_zh_v0.1-demo.html.tpl |

## interviews

| 文件 | 用途 |
|---|---|
| [interviews/MOCK_REVIEW.md](<../interviews/MOCK_REVIEW.md>) | 练习与复盘 · 模拟面试 / 真实面试复盘 |
| [interviews/PRACTICE_LOG.md](<../interviews/PRACTICE_LOG.md>) | 练习与复盘 · 练习记录 |
| [interviews/QUESTION_BANK.md](<../interviews/QUESTION_BANK.md>) | 练习与复盘 · 个人题库（跨岗位） |
| [interviews/README.md](<../interviews/README.md>) | 练习、题库与复盘的使用说明 |

## knowledge

| 文件 | 用途 |
|---|---|
| [knowledge/README.md](<../knowledge/README.md>) | 通用知识包地图与使用方式 |
| [knowledge/coding/CORE_DRILLS.md](<../knowledge/coding/CORE_DRILLS.md>) | 通用知识包 · 12 道核心手写题：题面、思路与参考实现 |
| [knowledge/coding/DATA_TASKS.md](<../knowledge/coding/DATA_TASKS.md>) | 通用知识包 · 5 道数据与评测题：纯标准库实现与自测 |
| [knowledge/coding/README.md](<../knowledge/coding/README.md>) | 通用知识包 · 手写 Coding 练习包：模型层 · 损失函数 · 数据与评测 |
| [knowledge/coding/reference/README.md](<../knowledge/coding/reference/README.md>) | 通用知识包 · reference/：可运行参考实现与测试 |
| [knowledge/coding/reference/TEST_OUTPUT.txt](<../knowledge/coding/reference/TEST_OUTPUT.txt>) | 通用知识包 · TEST_OUTPUT |
| [knowledge/coding/reference/check_static.py](<../knowledge/coding/reference/check_static.py>) | 通用知识包 · Links from the pack root to ../README.md point at the assembled |
| [knowledge/coding/reference/data_tasks.py](<../knowledge/coding/reference/data_tasks.py>) | 通用知识包 · D1. Streaming JSONL cleaning and per-request aggregation |
| [knowledge/coding/reference/test_data_tasks.py](<../knowledge/coding/reference/test_data_tasks.py>) | 通用知识包 · Padded positions must not leak into the mean even when they are huge. |
| [knowledge/coding/reference/test_torch_drills.py](<../knowledge/coding/reference/test_torch_drills.py>) | 通用知识包 · Asymmetric 3-class example: with only 2 classes, swapping p and q gives |
| [knowledge/coding/reference/torch_drills.py](<../knowledge/coding/reference/torch_drills.py>) | 通用知识包 · 01. Stable softmax and masked softmax |
| [knowledge/interview-qa.md](<../knowledge/interview-qa.md>) | 通用知识包 · 跨主题高频题库：50 题 |
| [knowledge/llm-fundamentals.md](<../knowledge/llm-fundamentals.md>) | 通用知识包 · LLM 基础：Transformer、注意力、位置编码、MoE 与推理 |
| [knowledge/posttraining-rl.md](<../knowledge/posttraining-rl.md>) | 通用知识包 · 后训练与 RL：从 SFT 到 PPO、DPO、GRPO、DAPO、GSPO 与 OPD |
| [knowledge/speech-and-audio.md](<../knowledge/speech-and-audio.md>) | 通用知识包 · 语音与音频基础：从波形到实时语音 Agent |
| [knowledge/system-design.md](<../knowledge/system-design.md>) | 通用知识包 · 系统设计：从需求到 SLO、架构、容量与降级（附实时语音 Agent 样题） |

## maintenance

| 文件 | 用途 |
|---|---|
| [maintenance/FILE_INDEX.md](<../maintenance/FILE_INDEX.md>) | 逐文件用途索引（自动生成） |
| [maintenance/README.md](<../maintenance/README.md>) | 验证、索引、交接、冷启动与备份说明 |

## profile

| 文件 | 用途 |
|---|---|
| [profile/EVIDENCE_LEDGER.md](<../profile/EVIDENCE_LEDGER.md>) | 主张 → 证据 → 贡献边界 → 状态 的台账 |
| [profile/MASTER_FACTS.md](<../profile/MASTER_FACTS.md>) | 个人基础事实的唯一权威主档 |
| [profile/README.md](<../profile/README.md>) | 个人事实层的填写顺序与规则 |
| [profile/STYLE_GUIDE.md](<../profile/STYLE_GUIDE.md>) | 个人写作、版式、语言与版本冻结偏好 |
| [profile/TBD.md](<../profile/TBD.md>) | 尚未确认、冲突或需要补充的事实 |

## projects

| 文件 | 用途 |
|---|---|
| [projects/README.md](<../projects/README.md>) | 项目事实卡的写法与边界 |
| [projects/_TEMPLATE/README.md](<../projects/_TEMPLATE/README.md>) | 项目事实卡 · 项目事实卡：[项目名] |
| [projects/_TEMPLATE/TBD.md](<../projects/_TEMPLATE/TBD.md>) | 项目事实卡 · 项目待确认 |

## roles

| 文件 | 用途 |
|---|---|
| [roles/README.md](<../roles/README.md>) | 岗位索引、状态表与新增岗位流程 |
| [roles/_TEMPLATE/CURRENT.md](<../roles/_TEMPLATE/CURRENT.md>) | 岗位材料 · 岗位当前进度 |
| [roles/_TEMPLATE/PREP_PLAN.md](<../roles/_TEMPLATE/PREP_PLAN.md>) | 岗位材料 · 准备地图与计划 |
| [roles/_TEMPLATE/QUESTIONS.md](<../roles/_TEMPLATE/QUESTIONS.md>) | 岗位材料 · 岗位题库与练习记录 |
| [roles/_TEMPLATE/README.md](<../roles/_TEMPLATE/README.md>) | 岗位材料 · 岗位简报：[公司] · [岗位] |
| [roles/_TEMPLATE/SOURCES.md](<../roles/_TEMPLATE/SOURCES.md>) | 岗位材料 · 来源与访问记录 |
| [roles/_TEMPLATE/TBD.md](<../roles/_TEMPLATE/TBD.md>) | 岗位材料 · 岗位待确认 |

## skills

| 文件 | 用途 |
|---|---|
| [skills/README.md](<../skills/README.md>) | 技能总览、调用方式与自定义规则 |
| [skills/evidence-ledger/SKILL.md](<../skills/evidence-ledger/SKILL.md>) | AI 技能 · 证据台账 |
| [skills/evidence-ledger/references/claim-card.md](<../skills/evidence-ledger/references/claim-card.md>) | AI 技能 · 主张卡模板与示例 |
| [skills/interview-prep/SKILL.md](<../skills/interview-prep/SKILL.md>) | AI 技能 · 面试准备 |
| [skills/interview-prep/references/mock-interview-protocol.md](<../skills/interview-prep/references/mock-interview-protocol.md>) | AI 技能 · 模拟面试协议 |
| [skills/interview-prep/references/scoring-rubric.md](<../skills/interview-prep/references/scoring-rubric.md>) | AI 技能 · 面试评分 Rubric（0–3） |
| [skills/job-search-workspace/SKILL.md](<../skills/job-search-workspace/SKILL.md>) | AI 技能 · 求职工作区调度 |
| [skills/job-search-workspace/references/intake.md](<../skills/job-search-workspace/references/intake.md>) | AI 技能 · 启动访谈与第一周安排 |
| [skills/resume-engineering/SKILL.md](<../skills/resume-engineering/SKILL.md>) | AI 技能 · 简历工程 |
| [skills/resume-engineering/references/resume-review-checklist.md](<../skills/resume-engineering/references/resume-review-checklist.md>) | AI 技能 · 简历交付检查清单 |
| [skills/workspace-maintenance/SKILL.md](<../skills/workspace-maintenance/SKILL.md>) | AI 技能 · 工作区维护与交接 |
| [skills/workspace-maintenance/references/release-checklist.md](<../skills/workspace-maintenance/references/release-checklist.md>) | AI 技能 · 公开分享发布检查清单 |

## sources

| 文件 | 用途 |
|---|---|
| [sources/README.md](<../sources/README.md>) | 原始材料、来源记录与隐私边界 |

## tasks

| 文件 | 用途 |
|---|---|
| [tasks/README.md](<../tasks/README.md>) | 历史任务简报的保存规则 |

## tools

| 文件 | 用途 |
|---|---|
| [tools/audit_workspace.py](<../tools/audit_workspace.py>) | 工作区校验脚本（必需文件、链接、敏感模式、冻结哈希、索引） |
| [tools/init_workspace.py](<../tools/init_workspace.py>) | Python 工具 · init_workspace.py |
| [tools/templates/workspace-README.md.tpl](<../tools/templates/workspace-README.md.tpl>) | 文件 · workspace-README.md.tpl |
| [tools/validate_kit.py](<../tools/validate_kit.py>) | Python 工具 · validate_kit.py |
