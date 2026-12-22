# 手写 Coding 练习包：模型层 · 损失函数 · 数据与评测

这套材料面向“关掉 AI、在 45 分钟内手写出可运行、可解释、可自测的代码”这一目标。它不依赖任何原项目，也不预设具体公司、岗位或面试轮次；题目是对公开高频题型与标准教材主题的重新整理，示例数据全部虚构。

- **12 道核心模型题**：数值稳定 softmax、cross-entropy、KL、MHA、causal/padding mask、cross-attention、GQA、KV cache、PPO、DPO、GRPO、手写 LayerNorm + MLP residual block。每道题都有题意、接口约束、思路、参考实现、shape/梯度要点、常见错与追问，见 [CORE_DRILLS.md](CORE_DRILLS.md)。
- **5 道数据与评测题**：流式 JSONL 清洗聚合、分层采样、延迟分位数、padding/unpadding、带 ignore 的多分类指标。实现与断言只依赖 Python 标准库，已在当前环境实跑，见 [DATA_TASKS.md](DATA_TASKS.md)。
- **可运行代码与测试**：[reference/](reference/README.md)。数据题测试可在当前 Python 3.9 环境运行；**PyTorch 题需 PyTorch 环境，未在当前环境执行**，只做了语法/AST 静态检查与独立数学核对。
- **验证记录**：环境、实际命令与输出见 [reference/TEST_OUTPUT.txt](reference/TEST_OUTPUT.txt)。知识包总览见 [../README.md](../README.md)。

> 本包不包含真实姓名、雇主/学校信息、面试反馈、内部项目或私有链接；不要把它当作对任何具体岗位题面的预测。题目与解释用于练习“接口、数据流、边界与验证”，面试时遇到不同约定，先确认再适配。

## 1. 文件地图

| 路径 | 内容 | 什么时候看 |
|---|---|---|
| [README.md](README.md) | 训练法、45 分钟流程、自测与错题本、与项目追问结合 | 开始前、每次模拟前 |
| [CORE_DRILLS.md](CORE_DRILLS.md) | 12 道模型题：题面 → 思路 → 参考实现 → shape/梯度/常见错/追问 | 主线练习 |
| [DATA_TASKS.md](DATA_TASKS.md) | 5 道数据/评测题：标准库实现 + 最小自测 + 追问 | 数据轮、限时 30 分钟/题 |
| [reference/torch_drills.py](reference/torch_drills.py) | 12 道模型题的完整可运行实现 | 对照、对拍、读实现 |
| [reference/test_torch_drills.py](reference/test_torch_drills.py) | 模型题断言（需 PyTorch） | 有 PyTorch 环境时运行 |
| [reference/data_tasks.py](reference/data_tasks.py) | 5 道数据题的完整实现（纯标准库） | 对照、复用 |
| [reference/test_data_tasks.py](reference/test_data_tasks.py) | 数据题 40 个 unittest 断言 | 修改后回归 |
| [reference/check_static.py](reference/check_static.py) | 静态一致性 / 链接 / 脱敏扫描 | 改文档或代码后 |
| [reference/TEST_OUTPUT.txt](reference/TEST_OUTPUT.txt) | 环境与实际运行输出（数据题 40 tests OK、静态检查） | 想知道验证证据时 |

## 2. 环境与验证状态

| 范围 | 依赖 | 状态 |
|---|---|---|
| 5 道数据题 + 测试 | Python 3.9+ 标准库 | **已在 Python 3.9.5 实跑：40 个测试全部通过**；文档内 5 段最小自测也已执行 |
| 12 道模型题 + 测试 | PyTorch（CPU 即可） | **需 PyTorch 环境，未在当前环境执行**；已通过 `py_compile` / AST 解析，并用独立 NumPy 有限差分核对了关键公式与梯度 |
| 静态一致性检查 | Python 3.9+ 标准库 | 已运行：代码/文档同步、标题数量、本地链接、脱敏扫描、验证声明 |

在 coding 目录（本包根目录）下运行：

```bash
python reference/test_data_tasks.py -v
python reference/check_static.py
```

在装有 PyTorch 的环境里再运行：

```bash
python reference/test_torch_drills.py -v
```

当前环境没有 PyTorch，因此本包任何地方都不会声称模型题“已运行通过”。完整命令输出见 [reference/TEST_OUTPUT.txt](reference/TEST_OUTPUT.txt)。

## 3. 训练法：从“看懂”到“能写”

### 3.1 先 shape，后实现

写代码前先在草稿上写 **shape contract**：每个轴的语义、dtype、mask 语义、训练还是推理。每写一行，都可以回答下面四个问题：

1. 这行之前、这行之后，shape 分别是什么？
2. 这行改变的是数值、轴的顺序，还是只是视图 / 广播方式？
3. 删掉这行，是数学结果错、shape 错、梯度错，还是数值稳定性变差？
4. 这一行对应的最小反例是什么（例如 `L≠S`、全 mask、`Dv≠D`、`Hq≠Hkv`、`ignore_index` 全命中）？

可以把接口写成这样的注释模板，再开始写函数体：

```python
def attention_core(
    q,   # [B, H, L, D]
    k,   # [B, H, S, D]
    v,   # [B, H, S, Dv]
    mask=None,  # bool, broadcastable to [B, H, L, S]; True = allowed
):
    # returns [B, H, L, Dv]
    ...
```

面试里先确认四件事再动手：**接口与 shape / mask 语义 / 训练还是推理 / 允许的复杂度与是否能向量化**。不确认就写，往往不是错在公式，而是错在“题的约定和你脑子里的约定不同”。

### 3.2 一道题的 45 分钟流程

| 时间 | 做什么 | 留下的检查点 |
|---|---|---|
| 0–3 分钟 | 复述题目；确认输入输出 shape、dtype/device、mask 语义、是否 causal、训练/推理、能否用库函数 | 写下 3–4 条假设，问清歧义 |
| 3–7 分钟 | 写 shape contract、数学公式、复杂度的大致量级 | 一张从输入到输出的 shape 演算 |
| 7–20 分钟 | 写最小正确实现；先不优化、不写花活 | 能运行的前向 |
| 20–27 分钟 | 写小例子断言：合法输入、关键边界、mask、错误输入 | 至少一个会失败的测试 → 修正 |
| 27–37 分钟 | 做题目指定的 follow-up：把 MHA 改 GQA、加 padding、加 cache、换 `L≠S`、加 `ignore_index` | 不破坏主路径的最小改动 + 新测试 |
| 37–43 分钟 | 讲复杂度、显存 / 带宽、数值稳定、生产化路径（SDPA、Flash、paged cache 等） | 能画出“哪个维度最贵” |
| 43–45 分钟 | 收尾：总结假设、已测边界、未实现部分；说明下一步 | 一段 30 秒的口头总结 |

时间不够时，优先保住三件事：**主路径正确 → 关键边界/测试 → 能口述复杂度与一个风险**。优化与花哨变体排在最后。

### 3.3 四遍练习法

1. **抄写遍**：对照参考实现逐行输入（不要复制粘贴）；每行先口述前后 shape，再运行。目标是理解“为什么有这一行”。
2. **挖空遍**：只保留题面、函数签名和测试，把函数体删掉，从失败断言开始补回。
3. **默写遍**：只看题面，在空文件里 45 分钟内独立写完；不允许查参考实现，完成后才 diff。
4. **变形遍**：只改一个约束并补一个断言——`L != S`、`Dv != D`、`Hq != Hkv`、全 mask、`ignore_index` 只出现一次、空桶、乱序事件、chunked decode。再隔 1 天 / 3 天 / 7 天各重做一次。

“能跟着解释读懂”不算掌握。**能在空文件、无补全、45 分钟内写对并通过自己的断言，才算过第一关。**

### 3.4 自测清单：每个 bug 对应一个最小断言

不要只测 happy path。写完至少检查下面几类：

| 类别 | 例子（模型题） | 例子（数据题） |
|---|---|---|
| 最小合法输入 | `B=2, T=5, d_model=16` 能跑通，输出 shape 正确 | 5 条事件聚合出 1 个请求 |
| 边界 / 反例 | `L≠S`、`Dv≠D`、`Hq≠Hkv`、全 mask、`past_length>0`、`L=1` 与 chunk decode、`ignore_index` 全命中 | 空输入、空桶、桶不足、重复 id、空序列、全 ignore、分母为 0 |
| mask / 语义 | 改变被 mask 的 token 不应改变有效 query 的输出 | 改变 padding 值不应改变 pooling；被忽略样本不进分母 |
| 梯度 | `.backward()` 后参数 `.grad` 非 None 且 finite；masked 位置梯度为 0；与内置实现或有限差分对拍 | 无梯度，但可用暴力循环 / 独立实现做“对拍” |
| 错误路径 | 错误 shape / dtype / 维度不整除时抛 `ValueError` / `TypeError`，不是静默广播 | 非法配额、负延迟、NaN、越界长度、预测含 ignore |
| 数值 | 大 logits、fp16/bf16、全屏蔽行、极小概率；用合理容差比较 | 大数、Inf/NaN、极小样本、分位数边界 |
| 确定性 | 固定 seed；同一输入两次结果一致；full 与 decode 在容差内一致 | 同一 seed 输出一致；不污染全局 RNG |

几条经验：

- **优先和笨参考对拍**：`torch.softmax`、`F.cross_entropy`、显式 `softmax(QKᵀ/√D) @ V`、一个手写双重循环；full forward vs 逐 token decode。手写公式容易错，内置实现先帮你校准。
- 测试里把 **shape**、**关键数值**、**语义行为** 分开断言；不要只写 `assert output.shape == x.shape`。
- 梯度测试至少覆盖“有没有”和“有限性”；对 softmax / CE / KL 值得再写一遍梯度公式对拍（CORE_DRILLS 的 01–03 有）。
- 比较浮点结果用 `torch.testing.assert_close` / `math.isclose` 并写明容差；不要要求逐 bit 相等。
- 一个 bug 修完后，把能复现它的最小输入留在测试里；这比“多写十个随机测试”更有价值。

### 3.5 复杂度：至少能说清量级与瓶颈

| 组件 | 时间 | 额外空间 / 备注 |
|---|---|---|
| softmax `[..., S]` | `O(N·S)` | `O(N·S)` |
| CE `[B, C]` | `O(B·C)` | `O(B·C)` |
| KL `[B, T, C]` | `O(B·T·C)` | `O(B·T·C)` |
| `attention_core` | `O(B·Hq·L·S·(D+Dv))` | 显式 scores/weights `O(B·Hq·L·S)`；输出 `O(B·Hq·L·Dv)` |
| GQA | dense core 仍按 `Hq` 个 query head 计算；K/V 参数与 cache 按 `Hkv` 缩小 | 每层 cache ≈ `2·B·Hkv·S·D`（K+V） |
| KV cache | prefill `O(B·H·L²·D)`（每层）；decode 每步 `O(B·H·S·D)` | cache 每层 ≈ `2·B·H·S·D`；S ≈ past+1 |
| MLP residual block | `O(B·T·D·H)` 量级 | 中间激活 `O(B·T·H)` |
| 数据题 | 见 [DATA_TASKS.md](DATA_TASKS.md) 每题末尾 | 注意流式读取与全量物化的区别 |

复杂度要**按实现算**：window / block-sparse 的 dense-mask 版本仍会算全量 `[L,S]`，不能说成 `O(T·w)`；GQA 的教学版 `repeat_interleave` 也会物化 `[B,Hq,S,D]`。同时区分“计算量、激活显存、KV cache、内存带宽”四个不同的瓶颈。

### 3.6 错题本：只记录会再犯的错

一张卡只记一个根因；必须带**能复现的最小输入**；写“修复后的断言”，不要只写“懂了”。建议模板：

```markdown
### 错题卡：<一句话标题>
- 题号 / 题目：
- 触发条件：shape / mask / dtype / 输入数据
- 当时写错的关键一行：
- 症状或报错：
- 最小反例：
- 根因分类：shape / 轴 / mask / 数值 / 边界 / 口径
- 一句话规则：
- 修复后的断言：
- 下次重做：+1 天 ☐  +3 天 ☐  +7 天 ☐
```

示例（一般化的常见错，不是个人记录）：

```text
错题卡：全屏蔽行出现均匀概率而不是 0
触发条件：masked softmax，causal & key-padding 后某些 query 行全 False
根因：只做了一次 mask；floor-floor=0 → exp(0)=1
规则：softmax 前用有限 floor 阻止竞争，exp 后再清零，分母 clamp_min(tiny)
断言：全屏蔽行的输出与权重之和均为 0，且不出现 NaN
```

维护规则：

- 只记“下次还可能犯”的错；一次笔误不记。
- 每周挑 3 张旧卡，遮住答案重写；连续两次写对就归档。
- 同一类错误出现两次，就升级成固定检查清单（例如“mask 语义、广播轴、全屏蔽行、分母”）。
- 错题本不是收藏夹：不重做的卡没有价值。模拟前花 5 分钟翻一遍“一句话规则”。

### 3.7 把练习和项目追问接起来

面试官看到你写了 `KV cache`、`DPO` 或 `分层采样`，下一步通常是问“你项目里怎么做的、为什么、怎么验证”。练习不是让你把题说成项目；它是帮你**提前准备能讲清楚的经验切口**。

| 练习题 | 可以引出的项目追问 | 回答时至少说清 |
|---|---|---|
| softmax / CE / KL | 训练稳定性、masked loss、类别不平衡、蒸馏 / 参考模型 | 哪部分 loss、哪些 token 计入、怎么防溢出、怎么监控 |
| MHA / mask | 变长 batch、padding、causal、长序列 | mask 的轴与语义、query/key 哪边被屏蔽、复杂度 |
| GQA / KV cache | 推理显存、吞吐与首 token 延迟、cache 管理 | 估算公式（层数、Hkv、S、D、dtype）、prefill/decode 区别、瓶颈 |
| PPO / DPO / GRPO | 偏好数据、reward、KL 约束、组大小、评测 | 目标函数、与基线对比、失败模式、超参选择依据 |
| MLP / LayerNorm | 模型结构、归一化位置、参数量 / 显存 | 为什么 pre-norm、残差、激活；不要只说“调参调出来的” |
| 数据清洗 / 分层 / 分位数 | 数据版本、PII、去重、采样偏差、SLO | 口径、分母、缺口、置信区间、如何避免泄露 |

回答项目问题时的推荐骨架：

1. **背景与目标**（一句话）→ 2. **约束**（数据量、时延、显存、多人协作、合规）→ 3. **我的方案与替代方案**（为什么这样选）→ 4. **怎么验证**（离线指标、回归测试、线上监控）→ 5. **失败与权衡**（踩过什么坑、怎么定位）→ 6. **没做 / 不会的部分**。

三条底线：

- **不编造**：记不清具体数字，就说“我只能确定方向和大致量级，精确数字需要回查记录”；不要为了显得厉害而造指标或规模。
- **不抢功**：团队工作说清楚自己负责哪一段、别人做了什么。
- **不把题说成项目**：没在项目里用过的机制，就诚实说“这是我在练习里实现的”；被追问时讲推导与验证计划，同样是有效回答。

最后，把每道题的“追问”当成模拟面：先不看答案，口头回答 30 秒，再对照。卡壳的地方回到错题本，而不是重读整篇。

### 3.8 建议节奏（可按基础调整）

| 天 | 内容 |
|---|---|
| 1 | 01–03 + 12：softmax / CE / KL / LayerNorm + MLP；写一页 shape 笔记 |
| 2 | 04–05：attention core、MHA、causal + padding mask |
| 3 | 06–08：cross-attention、GQA、KV cache；重点测 `L≠S`、`Hkv≠Hq`、prefill/decode 一致 |
| 4 | 09–11：PPO / DPO / GRPO；先把公式与分母写清，再写代码 |
| 5 | D1–D5：每题限时 30 分钟，只跑标准库；对照断言 |
| 6 | 空文件重做 3 道最不稳的题 + 每题一个变形 |
| 7 | 错题本重做 + 45 分钟整卷模拟 + 口述复杂度 |

### 3.9 完成标准与常见反模式

**完成一道题的标准**：空文件 45 分钟内写完；断言通过；能解释每一行的 shape / mask / 梯度；至少能改一个约束；能说出时间、空间与一个失效场景。做不到就回到“挖空遍 / 默写遍”，而不是继续看新题。

**常见反模式**：

- 只看不写，或“看懂参考实现”就翻页。
- 背代码而不是背数据流；题目一换 shape 就全错。
- 只测一个 happy path；不测全 mask / `ignore_index` / 空输入 / 错误 shape。
- 用 `try/except` 或 `assert shape` 掩盖错误；把 NaN 当“看起来还能跑”。
- 不设 seed；结果不可复现，还去比较随机数。
- 题目约定不确认就写（mask 的 True 语义、logits vs 概率、mean 的分母）。
- 把 baseline 当生产实现，却不提它的复杂度 / 内存问题。
- 把练习内容说成项目经历；把某个库的默认行为说成唯一标准。
- 错题本只记答案，不记最小反例与重做时间。

## 4. 边界与说明

- **不是面试题库预测**。题目覆盖公开高频的模型层 / 损失 / 数据主题，不代表任何公司、团队或轮次的真实题面；遇到不同接口或 mask 约定，先对齐，再改动。
- **不是生产代码**。参考实现优先可读、可验证：会显式物化 `[B,H,L,S]`、逐步写出 softmax / mask；没有 fused kernel、并行通信、paged cache、数值特化。生产请用 PyTorch SDPA / FlashAttention / 成熟推理框架，并保留自己的小规模参照测试。
- **不同实现约定不同**。GRPO 等算法在论文与库之间有细节差异；本包在对应题里写清采用哪一种（std 是否 unbiased、KL 估计量、分母、clip 等），不要把某一种说成唯一标准。
- **验证边界**。数据题与静态检查在本机 Python 3.9.5 真跑；模型题在当前环境**没有运行**，只做静态检查与独立数学核对。若你在 PyTorch 环境运行 `reference/test_torch_drills.py` 发现失败，以实际运行结果为准，并检查版本 / 容差 / 约定差异。
- **示例数据虚构**。`example.com` 邮箱、`555-0100` 电话与所有指标数字仅用于演示，不对应任何真实个人、客户或业务。
- **来源与脱敏**。本包是重新编写，不是对私有文档的摘抄；不含真实姓名、雇主/学校、内部项目、面试反馈或私有链接。题目来自公开高频题型与通用教材知识，示例数据全部虚构；验证记录见 §2 与 [reference/TEST_OUTPUT.txt](reference/TEST_OUTPUT.txt)。

## 5. 公开来源与延伸阅读

以下是理解题目背景的公开资料（论文 / 官方文档），不是对本包题面的“官方出处”声明，也没有复制其中正文：

- PyTorch 文档：[`scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)、[`MultiheadAttention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
- Transformer 原始论文：*Attention Is All You Need*（arXiv:1706.03762）
- MQA / GQA：*Fast Transformer Decoding: One Write-Head is All You Need*（arXiv:1911.02150）；*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*（arXiv:2305.13245）
- FlashAttention / FlashAttention-2：arXiv:2205.14135、arXiv:2307.08691
- RoPE：*RoFormer: Enhanced Transformer with Rotary Position Embedding*（arXiv:2104.09864）
- LayerNorm：*Layer Normalization*（arXiv:1607.06450）
- PPO：*Proximal Policy Optimization Algorithms*（arXiv:1707.06347）
- DPO：*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（arXiv:2305.18290）
- GRPO：*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*（arXiv:2402.03300）
- k3 型 KL 估计：Schulman 的“Approximating KL Divergence”笔记（正文只引用其公式形式，未复制原文）。

阅读顺序建议：先看本包的题与实现，再回论文看动机和实验；论文里的公式符号与本包不一致时，以题面声明的约定为准，并记录差异。
