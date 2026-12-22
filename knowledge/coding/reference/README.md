# reference/：可运行参考实现与测试

对应 [../CORE_DRILLS.md](../CORE_DRILLS.md) 与 [../DATA_TASKS.md](../DATA_TASKS.md)。模型代码与数据代码分开放；**数据题与全部静态检查可在当前环境运行，模型题需 PyTorch 环境，未在当前环境执行**。

## 文件

| 文件 | 内容 | 运行依赖 |
|---|---|---|
| [torch_drills.py](torch_drills.py) | 12 道模型题（01–12）：softmax、CE、KL、MHA/mask、cross-attention、GQA、KV cache、PPO、DPO、GRPO、LayerNorm + MLP | PyTorch |
| [test_torch_drills.py](test_torch_drills.py) | 模型题断言（unittest）；不依赖 pytest | PyTorch |
| [data_tasks.py](data_tasks.py) | 5 道数据与评测题实现（D1–D5） | Python 3.9+ 标准库 |
| [test_data_tasks.py](test_data_tasks.py) | 数据题 40 个 unittest 断言 | Python 3.9+ 标准库 |
| [check_static.py](check_static.py) | 静态检查：Python 语法、文档代码块、定义同步、标题数、链接、脱敏扫描、验证声明 | Python 3.9+ 标准库 |
| [TEST_OUTPUT.txt](TEST_OUTPUT.txt) | 环境、实际命令与输出的原始记录（数据题 40 tests OK、静态检查、PyTorch 未执行说明） | 纯文本 |

## 运行

在 **coding 目录**（本目录的上一级）执行：

```bash
# 1) 数据题：当前环境可运行（Python 3.9.5 实跑通过，40 tests）
python reference/test_data_tasks.py -v

# 2) 静态一致性 / 链接 / 脱敏扫描：当前环境可运行
python reference/check_static.py

# 3) 模型题：需要 PyTorch（当前环境未安装，未执行）
python reference/test_torch_drills.py -v
```

也可以直接运行数据题实现文件，或在 coding 目录下的 Python 中这样导入（`reference` 是命名空间包）：

```python
from reference.data_tasks import latency_summary

print(latency_summary([0, 10, 20, 30]))
```

## 验证状态（如实说明）

| 项目 | 状态 |
|---|---|
| `data_tasks.py` + `test_data_tasks.py` | **实际运行通过**：Python 3.9.5，40 tests OK；`DATA_TASKS.md` 内 5 段最小自测也已实际执行通过 |
| `torch_drills.py` + `test_torch_drills.py` | **需 PyTorch 环境，未在当前环境执行**。已做 `py_compile` / AST 解析（含测试文件）；关键公式、期望值与梯度另用 NumPy 有限差分独立核对，但这**不等于** PyTorch 代码已运行通过 |
| 文档代码块同步 | `check_static.py` 逐个比较 `CORE_DRILLS.md` / `DATA_TASKS.md` 中的定义与对应 reference 模块的 AST（应完全一致） |
| 文档内示例 | `DATA_TASKS.md` 的 5 段最小自测在整理阶段已执行通过；`CORE_DRILLS.md` 的代码块只做语法检查（依赖 PyTorch） |

当前环境没有安装 PyTorch；本次整理也没有安装任何包。若你在有 PyTorch 的环境运行测试失败，请以实际运行结果为准，并检查 PyTorch 版本、`assert_close` 容差和题目约定是否一致。

## 约定速查

- **布尔 mask：`True = allowed`**（不是“True = 屏蔽”）。
- **logits 是未归一化分数**；CE / KL / DPO / GRPO 接受 logits 或 log-prob，接口名与 docstring 会区分。
- **reduction**：`"none"` 逐项返回；`"sum"` 求和；`"mean"` 只在有效项上平均；全无效时 `mean` 为 0（分母 `clamp_min(1)`）。
- **share helper**：`attention_core` 被 05–08 复用；`causal_allowed_mask` 被 08 复用；`sequence_logprob` 被 `dpo_loss` 复用；`stable_softmax` / `masked_softmax` 被 attention 系列复用。
- **全屏蔽 query 行**：`attention_core` 输出 0；但带 bias 的 `out_proj` 会让模块级输出剩下 bias（见 `CORE_DRILLS.md` §04 / §05）。
- **数据题**：不改输入；坏行/坏值按约定计数或拒绝；随机性只用局部 `random.Random(seed)`；示例全部虚构。
- 文档代码块省略了公共 import；完整文件可直接运行。

## 维护提示

- `CORE_DRILLS.md` / `DATA_TASKS.md` 里的参考代码块是从本目录实现注入的；`check_static.py` 通过 AST 比较保证两者一致。修改实现时，请同步文档代码块与测试，并重跑 `test_data_tasks.py`、`check_static.py`，把新输出写入 [TEST_OUTPUT.txt](TEST_OUTPUT.txt)；`check_static.py` 会指出不同步的符号。
- 文档中的本地链接按最终知识包结构书写：本目录文档用 `../README.md`（coding 包总览）、`../CORE_DRILLS.md` 等；coding 根目录的 `README.md` 用 `../README.md` 指向知识包总览。
- 新增/修改数据题语义时，先补 `test_data_tasks.py` 的最小反例，再改实现，再改 `DATA_TASKS.md` 的口径描述；三者要一致。
- PyTorch 测试的验证命令、当前环境的验证边界见 [../README.md](../README.md) §2 / §4 与 [TEST_OUTPUT.txt](TEST_OUTPUT.txt)。
