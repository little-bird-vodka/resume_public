# 维护、验证与恢复

这个目录是工作区的运维入口。实时状态以 [`../CURRENT.md`](../CURRENT.md) 为准；AI 的行为规则在 [`../AGENTS.md`](../AGENTS.md)；完整方法见 [`../docs/lifecycle-playbook.md`](../docs/lifecycle-playbook.md)。

## 文件

| 路径 | 用途 |
|---|---|
| [`FILE_INDEX.md`](./FILE_INDEX.md) | 当前版本管理文件的路径与用途索引；由 `tools/audit_workspace.py --write-index` 生成 |
| `../tools/audit_workspace.py` | 检查必需入口、相对链接、敏感模式、冻结清单与索引是否过期 |
| `../cv/FROZEN.json` | 冻结简历的权威校验清单（若已冻结）；`FROZEN.md` 是人类摘要 |

## 每次收尾的最小检查

在**工作区根目录**运行：

```bash
python tools/audit_workspace.py
git diff --check          # 若已初始化 Git
```

涉及简历时，按 [`../cv/README.md`](../cv/README.md) 构建/校验，并实际查看生成的 PDF（页数、文本、分页、页脚、无截断）。

更新了文件或路径后：

```bash
python tools/audit_workspace.py --write-index
python tools/audit_workspace.py
```

审计只能发现结构、链接、明显模式和哈希问题；它不能证明事实真实、外部信息最新或版式好看。人工/视觉检查与原始来源核对不可省。

## 提交与交接

```bash
git status --short --branch
git diff --stat
git add <只加本次相关文件>
git commit -m "<改了什么 / 为什么 / 验证了什么>"
```

- 一个连贯改动一个 commit；不要提交缓存、临时文件、`.env`、私钥、原始敏感原件。
- 用户已授权且远端配置正确时才 push；绝不 force push 或改写共享历史。
- 每次阶段结束填写 `CURRENT.md`：结果、精确版本、验证、现场、未决、唯一下一步。
- 换机器或换 agent 的完整步骤见 [`../docs/lifecycle-playbook.md`](../docs/lifecycle-playbook.md)。

## 冷启动验收

在全新的临时目录执行：

```bash
git clone <你的私有仓库地址> my-job-search-check
cd my-job-search-check
python tools/audit_workspace.py
python cv/tools/render_resume.py check-frozen
# 再按 cv/README.md 构建一个临时版本，或直接读当前冻结 PDF
```

确认：不需要聊天上下文和本机私有文件就能读懂入口、定位当前版本、运行检查；如果不行，补文档而不是在聊天里解释。完成后删除临时目录。

## 备份建议

- 首选：私人 Git 远端（私有仓库）＋ 本机或另一块盘的定期 `git bundle` 镜像。
- 敏感原件单独加密备份，不跟随 Git；不要把凭据写进仓库。
- 备份后随机抽取一个 commit 做恢复验证，别只看“推送成功”。
- 本工作区不包含自动导出/上传脚本；需要时用 `git bundle create <path> --all`，恢复用 `git clone <bundle> <dir>`，再设置远端并核对。

## 更新上游套件

`skills/`、`docs/`、`knowledge/`、`examples/` 来自 [resume_public](https://github.com/little-bird-vodka/resume_public)。同步更新时，先提交本地改动，再把上游相应目录复制过来并检查 diff；不要覆盖 `profile/`、`cv/`、`roles/`、`projects/`、`interviews/` 中的个人内容。
