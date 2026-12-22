# 个人事实与求职定位（profile 模板）

这里保存“你这个人”的事实、证据边界、偏好与待确认问题。它**不是简历文案**：简历是对这些事实的
定向表达，而事实只在这里维护一份。真实信息请复制到你的**私有工作区**后填写；本公开模板中只保留
中性占位符，不要把真实姓名、公司内部信息、客户资料或联系方式写进公开仓库。

## 文件分工

| 文件 | 唯一职责 | 不负责 |
|---|---|---|
| [`MASTER_FACTS.md`](MASTER_FACTS.md) | **唯一事实主档**：经历、项目、技能、教育、求职约束与边界 | 不加修辞、不写简历句子、不替用户猜 |
| [`EVIDENCE_LEDGER.md`](EVIDENCE_LEDGER.md) | 主张卡：每个“能写进简历的说法”对应哪条事实、什么证据、能写到什么程度、等级 | 不存原始隐私材料本体，只存可复核指针 |
| [`STYLE_GUIDE.md`](STYLE_GUIDE.md) | 你定制的定位、语言、强调、版式、版本与隐私规则 | 不写事实；不复制别人的个人偏好原文 |
| [`TBD.md`](TBD.md) | 未确认/冲突的问题与下一步 | 不把猜测写成事实；不进入简历 |
| `README.md`（本文件） | 入口、证据分级、最小工作流与隐私边界 | 不替代以上文件 |

## 四级证据标记（全目录统一）

| 等级 | 含义 | 能不能写进简历 | 写法要求 |
|---|---|---|---|
| **A 已核实** | 有原始材料、外部凭证或可复核产物（作品链接、公开页面、测试/发布记录、证书、可复现代码等） | 可以 | 写清范围、口径、时间与证据指针；仍要守保密边界 |
| **B 自述** | 用户明确提供，但暂时没有可核验凭证 | 可以，但要保留边界 | 用保守措辞，不包装成第三方验证；投递前尽量补证据；可写“据…/内部口径”但要能解释 |
| **C 推断** | AI/他人推断、从常识补全、未经验证的因果 | **不可以**当事实 | 只可作待验证线索；验证前留在 TBD 或删除 |
| **TBD 未确认** | 缺失、冲突或等待用户/证据确认 | **不可以** | 写进 [`TBD.md`](TBD.md)，确认后先改事实与台账，再进简历 |

> 任何“提升 X%”“主导/负责”“从 0 到 1”“首个/唯一”等强主张，都必须有对应主张卡，且等级为 A 或 B；
> C/TBD 不得进入 YAML。证据级别是对**该条主张**的判断，不是对人的评价。

## 最小工作流（每轮求职/每次改简历）

1. **盘点**：把新经历、数字、角色边界写入 [`MASTER_FACTS.md`](MASTER_FACTS.md)，标 `A/B/C/TBD`，数字写清口径与期间。
2. **建卡**：在 [`EVIDENCE_LEDGER.md`](EVIDENCE_LEDGER.md) 给拟写入简历的主张建卡，填证据指针、可写范围、不能写。
3. **清 TBD**：未确认的进 [`TBD.md`](TBD.md)；不要先写进简历再“回头找证据”。
4. **定风格**：按目标岗位更新 [`STYLE_GUIDE.md`](STYLE_GUIDE.md) 的定位、顺序与强调规则。
5. **写简历**：在 `cv/content/resume_<lang>_<version>.yaml` 中选事实、写 bullet；每个数字/强主张对回主张卡。
6. **构建与检查**：`build --expect-pages N` → 逐页目检 → `freeze` → `check-frozen`；命令见 [`../cv/README.md`](../cv/README.md) 与 [`../cv/content/README.md`](../cv/content/README.md)。
7. **改版**：先改事实/台账/TBD，再 `new-version` 复制 YAML 与模板；已冻结版本不回写。版本规则见 [`STYLE_GUIDE.md`](STYLE_GUIDE.md)。

## 隐私与发布边界

- **真实信息只放私有工作区**；公开模板、示例、技能文档只使用中性占位或明确虚构内容。
- 不把真实姓名/学校/公司/论文/项目/指标/联系方式/内部路径/旧仓库名/客户数据复制进公开文件。
- 公开示例中的“示例科技（虚构）”“示例大学（虚构）”“（虚构数据）”字样不得删掉后当成真实经历。
- 需要公开分享模板或示例时，按 [`../skills/workspace-maintenance/references/release-checklist.md`](../skills/workspace-maintenance/references/release-checklist.md)
  与 [`../docs/privacy-and-sharing.md`](../docs/privacy-and-sharing.md) 做发布前扫描；证据指针可以写“私有路径/文件 ID”，但公开版本中不要复制原始证据。
- 简历成品文件名默认用 `resume_<lang>_<version>`，不含真实姓名，减少误发泄露面。

## 常用入口

- 构建器、冻结与命令：[`../cv/README.md`](../cv/README.md)；schema 与写作约束：[`../cv/content/README.md`](../cv/content/README.md)
- 完整虚构示例：[`../examples/demo/README.md`](../examples/demo/README.md)
- 简历方法与证据纪律：[`../skills/resume-engineering/SKILL.md`](../skills/resume-engineering/SKILL.md)、
  [`../skills/evidence-ledger/SKILL.md`](../skills/evidence-ledger/SKILL.md)
- 面试验证与事实边界：[`../knowledge/README.md`](../knowledge/README.md)；工作区维护：[`../maintenance/README.md`](../maintenance/README.md)

> 本目录是模板：所有 `[待填写：…]` 与空表格行需在私有副本中替换。可参考 `examples/demo/` 的字段用法，
> 但不要把示例数字当成自己的事实。
