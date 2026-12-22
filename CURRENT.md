# 当前交接

> 这是本工作区的实时入口。每次实质任务结束后更新；保持 1–2 屏可读完。模板中的占位内容在第一次会话后应被真实状态替换。

更新时间：YYYY-MM-DD

## 当前阶段

- 阶段：`初始化 / 材料盘点`（可选：材料盘点、主简历、岗位准备、面试进行中、归档）
- 本轮目标：`[填写目标岗位、时间窗]`
- 最近一次已验证的改动：`尚未开始`
- 唯一下一步：`填写 profile/MASTER_FACTS.md，然后运行 evidence-ledger 做第一轮盘点`

## 活跃岗位

| 岗位 | 状态 | 截止 / 下一轮 | 下一步 | 入口 |
|---|---|---|---|---|
| `[暂无 / 添加 roles/<slug>]` | — | — | — | — |

状态约定：`active`（准备或面试中）、`closed`（本轮结束，等待结果或已有结果）、`cold`（长期暂缓）、`retired`（不再维护但保留历史）。

## 最近产物与验证

| 产物 | 位置 | 验证结果 / 限制 |
|---|---|---|
| 工作区初始化 | 根目录 | 初始化器已运行并通过审计；首次编辑内容后请重跑 `python tools/audit_workspace.py` |
| — | — | — |

## 阻塞与待确认

- `TBD`：见 [`profile/TBD.md`](./profile/TBD.md)。第一次盘点后在这里只保留最影响下一步的 1–3 条。
- 待用户决定：`[暂无]`

## 未来从哪里接

| 要做的事 | 首先读 |
|---|---|
| 继续盘点经历、核实事实 | [`profile/README.md`](./profile/README.md) → [`skills/evidence-ledger/SKILL.md`](./skills/evidence-ledger/SKILL.md) |
| 写主简历 / 按岗位定制 | [`cv/README.md`](./cv/README.md) → [`skills/resume-engineering/SKILL.md`](./skills/resume-engineering/SKILL.md) |
| 开始准备某个岗位 | [`roles/README.md`](./roles/README.md) → [`skills/interview-prep/SKILL.md`](./skills/interview-prep/SKILL.md) |
| 练习与面试复盘 | [`interviews/README.md`](./interviews/README.md) |
| 换机器 / 收尾 / 公开分享 | [`maintenance/README.md`](./maintenance/README.md) → [`skills/workspace-maintenance/SKILL.md`](./skills/workspace-maintenance/SKILL.md) |
