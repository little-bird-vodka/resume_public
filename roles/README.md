# 岗位专项

这一层放**具体公司与岗位**的准备材料：岗位画像、面试流程、来源、差距、准备计划和复盘。通用原理放在 [`knowledge/`](../knowledge/README.md)，不要在这里抄教材；个人事实放在 [`profile/`](../profile/README.md) 和 [`projects/`](../projects/README.md)，这里引用它们。

## 岗位索引

> 每个岗位只在下表登记一次状态。状态变化时更新本表与目录内的 `CURRENT.md`。

| 目录 | 公司 / 岗位 | 状态 | 截止或下一轮 | 下一步 | 入口 |
|---|---|---|---|---|---|
| `[company-role]` | `[填写]` | `[active / closed / cold / retired]` | `[日期或 —]` | `[一句话]` | `[roles/company-role/README.md]` |

## 状态约定

| 状态 | 含义 | 要做什么 |
|---|---|---|
| `active` | 正在准备、面试中或明确等待下一轮 | README 顶部写日期和下一步；保持 `CURRENT.md` 可用 |
| `closed` | 本轮流程已结束（无论结果） | 停止排新计划；只记录已确认结果；保留资料供同类岗位复用 |
| `cold` | 暂时不投，但可能再用 | 入口标注“仅供回看”；不删除；不再刷新时效性信息 |
| `retired` | 明确不再维护 | 保留目录与旧链接；不改 slug；不迁移内容 |

> `closed` 不等于失败或录用。结果未知就写未知，不要推断。

## 新增一个岗位

1. 复制 [`_TEMPLATE/`](./_TEMPLATE/) 为 `roles/<company>-<role>/`；slug 用小写短横线，例如 `acme-ml-platform`。
2. 填写 `README.md`（岗位画像与策略）、`SOURCES.md`（来源与访问日期）、`TBD.md`、`CURRENT.md`；按需添加 `PREP_PLAN.md`、`QUESTIONS.md`。
3. 在 `roles/README.md` 的状态表登记一行。
4. 只写该岗位特有的信息；通用原理链接到 `knowledge/`，个人证据链接到 `profile/`、`projects/`。
5. 如果岗位有硬截止或面试日期，把它写进 `CURRENT.md` 与 `ROADMAP.md`。

## 维护规则

- 一个岗位一个目录；不要把岗位文件平铺到根目录。
- 同时 `active` 的岗位不宜过多；超过 2–3 个通常需要重新排序和取舍。
- 重新激活旧岗位时，先刷新岗位、流程、模型和时间等会过期的事实，再沿用旧材料；旧时间表不自动生效。
- 结束后保留目录与历史；归档在岗位目录内标注，不要删除旧入口。
- 不记录面试官私人信息，不传播未公开的公司内部资料；公开面经只作低置信度参考。

流程与方法见 [`skills/interview-prep/SKILL.md`](../skills/interview-prep/SKILL.md) 与 [`docs/lifecycle-playbook.md`](../docs/lifecycle-playbook.md)。
