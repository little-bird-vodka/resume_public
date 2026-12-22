# 12 道核心手写题：题面、思路与参考实现

> **运行状态**：本文件的参考实现全部来自 [reference/torch_drills.py](reference/torch_drills.py)，已通过 Python 语法 / AST 静态检查与独立的数学公式核对；**需 PyTorch 环境，未在当前环境执行**。在装有 PyTorch 的环境里运行 `python reference/test_torch_drills.py -v` 即可做完整数值验证。数据题与当前环境可实跑的部分见 [DATA_TASKS.md](DATA_TASKS.md)。

这里把 12 道题按“题意 → 接口约束 → 思路 → 参考实现 → 关键 shape / 梯度 / 边界 → 常见错 → 追问”排好。建议先只看“题意 + 接口约束”，在空白文件里独立写完并自测，再对照参考实现；每题末尾的“常见错”可以当作提交前检查清单。整体训练法、45 分钟流程与错题本见 [README.md](README.md)。

## 0. 公共约定与读法

**依赖与验证状态。** 12 题都使用 PyTorch（CPU 即可），不依赖原项目或第三方库；完整可运行实现集中在 [reference/torch_drills.py](reference/torch_drills.py)，断言在 [reference/test_torch_drills.py](reference/test_torch_drills.py)。本包制作环境没有安装 PyTorch，因此只做了语法 / AST 静态检查与独立数学核对，**需 PyTorch 环境，未在当前环境执行**；不要把它当作“已经跑通”的证明。

**建议顺序。** 01 → 02 → 03 → 12（基础与 block），04 → 05 → 06 → 07 → 08（attention 家族），09 → 10 → 11（后训练 loss）。后续 attention 题会复用前文的 `attention_core` 等共享 helper——这是为了把注意力放在变体差异上；需要单文件版本时，把整份 `reference/torch_drills.py` 拷走即可。

**公共 import（文档代码块省略了这些行）：**

```python
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
```

**记号。** `B` batch；`T` 一般序列长度；`L` query 长度；`S` key/value source 长度；`Hq` / `Hkv` query / key-value head 数；`D` 每个 head 的 Q/K 宽度；`Dv` 每个 head 的 V 宽度；`C` 类别数；`V` 词表大小。`L` 与 `S` 可以不同，`Dv` 与 `D` 可以不同。

**布尔 mask：`True = allowed`。** 这是本包统一约定；调用别的库 API 前先确认它的 bool mask 语义（有的接口用 True 表示屏蔽）。mask 必须能广播到 `[B, H, L, S]`；不支持广播时本包会抛 `ValueError`，而不是静默算错。

**reduction。** `"none"` 返回逐样本 / 逐位置结果；`"sum"` 求和；`"mean"` 只在有效项上取平均（被 ignore / mask 的项既不进分子也不进分母）。全部无效时 mean 返回 0（分母 `clamp_min(1)`），不是 NaN；如果业务上不允许全无效，应在调用层显式检查并报错。

**数值。** softmax 前减每行最大值；mask 用 `torch.finfo(dtype).min`（有限极小值）而不是硬编码 `-1e9`，并在 `exp` 后二次清零；分母用 `finfo(dtype).tiny` 兜底。所有 baseline 都是“可读、可验证”的面试实现，不是 fused kernel；真实训练 / 推理请用 `F.scaled_dot_product_attention` 等优化实现，同时保留自己的正确性参照。

**共享 helper 索引。** `stable_softmax` / `masked_softmax`（01）；`attention_core`（04，被 05–08 复用）；`causal_allowed_mask`（05，被 08 复用）；`sequence_logprob`（10，被 `dpo_loss` 使用）。

---

## 01 · 数值稳定的 Softmax（含 masked 版本）

**题意**：实现 `stable_softmax(x)`，对任意前置轴的最后一维做归一化；再实现 `masked_softmax(scores, allowed)`，只让 `allowed=True` 的 key 参与归一化。约定：**整行都被屏蔽时输出全 0**。

**接口约束**

- `x` / `scores` 是浮点 Tensor，`ndim >= 1`，最后一维非空；形状 `[..., S]`，输出同形。
- `allowed` 是 bool，可广播到 `scores.shape`；`True = 允许`。
- 不调用 `torch.softmax` / `F.softmax`；masked 版必须自己处理全屏蔽行，不能出现 NaN。
- 输出每行非负、和为 1；全屏蔽行是显式约定的例外（全 0）。

**思路**

1. 每一行减去自己的最大值（`amax(dim=-1, keepdim=True)`），再 `exp`、求和、归一。平移不改变比值，但把最大指数压到 `exp(0)=1`，避免 `exp(大数)` 溢出。
2. masked 版先把禁止位置填成 `finfo(dtype).min`（有限极小值，不是 `-inf`），阻止它们赢下 row max；`exp` 之后**再次**把禁止位置置 0；分母用 `tiny` 做下界。
3. 两次 mask 各管一件事：第一次让禁止位置不能参与“最大值竞争”，第二次保证全屏蔽行不会因为 `floor - floor = 0 → exp(0)=1` 得到均匀的假概率。全屏蔽行最终是分子 0、分母 `tiny` → 输出 0，不产生 NaN。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def stable_softmax(x: Tensor) -> Tensor:
    """Softmax over the last dimension of a non-empty floating tensor."""
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("x must have a non-empty last dimension")
    if not x.is_floating_point():
        raise TypeError("x must be a floating point tensor")
    row_max = x.amax(dim=-1, keepdim=True)               # [..., 1]
    exp_x = (x - row_max).exp()                          # [..., S]
    return exp_x / exp_x.sum(dim=-1, keepdim=True)

def masked_softmax(scores: Tensor, allowed: Tensor) -> Tensor:
    """Softmax over allowed=True keys; fully blocked rows become all zeros.

    ``allowed`` is bool and must broadcast to ``scores.shape``. The forbidden
    entries are blocked twice: before the row maximum (so they cannot win it)
    and after ``exp`` (so a fully blocked row is exactly zero). The denominator
    is clamped to the smallest normal float to avoid division by zero.
    """
    if scores.ndim == 0 or scores.shape[-1] == 0:
        raise ValueError("scores must have a non-empty last dimension")
    if not scores.is_floating_point():
        raise TypeError("scores must be a floating point tensor")
    if allowed.dtype != torch.bool:
        raise TypeError("allowed must be bool (True = allowed)")
    try:
        allowed = torch.broadcast_to(allowed.to(device=scores.device), scores.shape)
    except RuntimeError as exc:
        raise ValueError("allowed must broadcast to scores.shape") from exc

    floor = torch.finfo(scores.dtype).min
    blocked = scores.masked_fill(~allowed, floor)                 # [..., S]
    weights = (blocked - blocked.amax(dim=-1, keepdim=True)).exp()  # [..., S]
    weights = weights.masked_fill(~allowed, 0.0)
    denominator = weights.sum(dim=-1, keepdim=True)               # [..., 1]
    denominator = denominator.clamp_min(torch.finfo(scores.dtype).tiny)
    return weights / denominator
```

**关键 shape、梯度与边界**

- `[..., S]` → `amax(..., keepdim=True)` 得 `[..., 1]` → 广播回 `[..., S]`。`keepdim` 不是装饰：少了它，`row_max` 变成 `[...]`，最后一维会按错误的轴广播（或直接报错）。
- Softmax 的 Jacobian 是 `∂s_i/∂x_j = s_i (δ_ij − s_j)`，反向不是逐元素乘一个常数；减最大值只是数值平移，不改变数学梯度。被 mask 的位置输出为 0，其梯度为 0。
- 全屏蔽行的**前向**输出按约定为 0；这一行的反向梯度行为没有在当前环境（无 torch）验证。若训练数据可能出现全屏蔽 query 行，建议在 loss 端屏蔽该行，或在有 PyTorch 的环境里专门测一次 `.backward()` 是否有限。
- `finfo` 要跟着 `scores.dtype` 走（float16 / bfloat16 / float32 的 `min`、`tiny` 不同）；不要硬编码 `-1e9` 或 `1e-9`。
- 如果不用“全屏蔽 → 0”的约定，就必须显式定义别的行为（报错 / NaN / 均匀分布），并让调用方知道；不要静默产生 NaN。

**常见错**

- `dim=-2`：变成不同 query 之间竞争，而不是同一个 query 在 `S` 个 key 上归一化。
- 忘记 `keepdim`，或先 `squeeze` 再广播。
- 没减最大值就 `exp`；或只减一次但用了 `-inf`，全屏蔽行出现 `-inf - (-inf) = NaN`。
- 只 mask 一次（只在 softmax 前 fill，或只在 exp 后清零）。
- 把 `allowed` 的语义写反（`masked_fill(~allowed, ...)` 写成 `masked_fill(allowed, ...)`）。
- 用 `argmax` 代替 softmax；对整数 Tensor 调 softmax；对需要梯度的 scores 用原地 `masked_fill_`。

**追问**

- *为什么减最大值不改变结果？* 分子分母同乘 `exp(-m)`，比值不变。
- *为什么不直接填 `-inf`？* 对普通行没问题，但全屏蔽行会出现 `-inf - (-inf)`；要么显式检测全屏蔽行，要么用本实现的“有限 floor + 二次清零 + tiny 分母”。
- *temperature 加在哪里？* `softmax(scores / τ)`；τ 越小分布越尖，注意数值与梯度尺度。
- *为什么 CE 用 `log_softmax` 而不是 `softmax().log()`？* 概率很小时 `log` 下溢为 `-inf`；log-sum-exp 直接在 logits 上稳定计算。
- *`clamp_min(tiny)` 会不会改变合法行的结果？* 合法行分母至少为 1（最大项 `exp(0)`），不会被 clamp 影响。

---

## 02 · 从 logits 手写 Cross-Entropy

**题意**：实现 `cross_entropy_from_logits(logits, targets, ignore_index=None, reduction="mean")`。输入是未归一化的 `[B, C]` logits 与 `[B]` 类别 id；支持 `none / sum / mean` 与 `ignore_index`。

**接口约束**

- `logits` 浮点 `[B, C]`（`C > 0`）；`targets` 整数 `[B]`，合法 id 在 `[0, C)`；`reduction ∈ {"none", "sum", "mean"}`。
- `targets == ignore_index` 的样本整行排除；被忽略的 target 不参与索引合法性检查（可以安全地传 `-100`）。
- `"mean"` 的分母是有效样本数，不是 `B`；全部被忽略时返回 0（`none` 返回 `[B]` 零向量）。
- 不调用 `F.cross_entropy`；`targets` 的 dtype 不是整数时抛 `TypeError`，越界抛 `ValueError`。

**思路**

1. `valid = targets != ignore_index`；用 `torch.where` 把被忽略的 target 换成安全索引 0，再检查有效 target 是否在 `[0, C)`。
2. 用稳定的 log-sum-exp 求 `log_probs`：`row_max = max(logits)`，`log_z = row_max + log(sum(exp(logits - row_max)))`，`log_probs = logits - log_z`。
3. `gather(-1, safe_targets[:, None]).squeeze(-1)` 取出每行目标类的 log-prob 并取负；`masked_fill(~valid, 0)`；按 reduction 返回。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def cross_entropy_from_logits(
    logits: Tensor,
    targets: Tensor,
    ignore_index: int | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Multi-class cross-entropy from unnormalised ``[B, C]`` logits.

    ``targets`` are integer class ids in ``[0, C)``. Rows whose target equals
    ``ignore_index`` are excluded from both numerator and denominator; if all
    rows are ignored the result is zero, not NaN. ``reduction`` is "none"
    (returns [B]), "sum" or "mean" (mean divides only by valid rows).
    """
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must be [B, C] and targets must be [B]")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if targets.dtype not in (torch.long, torch.int):
        raise TypeError("targets must be an integer tensor")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")
    batch, classes = logits.shape
    if classes == 0:
        raise ValueError("logits must have at least one class")

    targets = targets.to(device=logits.device, dtype=torch.long)
    valid = torch.ones(batch, dtype=torch.bool, device=logits.device)
    if ignore_index is not None:
        valid = targets != ignore_index
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
    if bool(((safe_targets < 0) | (safe_targets >= classes)).any().item()):
        raise ValueError("target class id out of range")

    row_max = logits.amax(dim=-1, keepdim=True)                              # [B, 1]
    log_z = row_max + (logits - row_max).exp().sum(dim=-1, keepdim=True).log()  # [B, 1]
    log_probs = logits - log_z                                               # [B, C]
    nll = -log_probs.gather(-1, safe_targets[:, None]).squeeze(-1)           # [B]
    nll = nll.masked_fill(~valid, 0.0)
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return nll.sum() / valid.sum().clamp_min(1).to(logits.dtype)
```

**关键 shape、梯度与边界**

```text
logits [B,C] → row_max [B,1] → log_z [B,1] → log_probs [B,C]
            → gather(-1, targets[:,None]) → [B,1] → squeeze → [B] → reduction → scalar / [B]
```

- 对有效样本，`∂L/∂logits_i = (softmax(logits_i) − one_hot(target_i)) / N_valid`（`mean`）；`sum` 时没有 `/N`；被忽略的行梯度为 0。`logsumexp` 的梯度就是 softmax。
- 给整行 logits 加同一个常数，CE 不变（shift invariant）；`logits + 100` 应仍得到有限且一致的结果（测试里用 `+100`，float32 下仍有足够精度）。
- `gather` 的 index 必须先 `[:, None]` 变成 `[B,1]`，输出再 `squeeze(-1)` 回到 `[B]`；直接拿一维 target 去 `gather` 会得到错误形状或报错。
- 被忽略的 target 不能直接拿去 gather：先用 `torch.where` 换成 0，再用 `valid` 在 loss 上清零；**不能**只把 loss 清零而仍拿 `-100` 索引。
- `mean` 的 `valid.sum().clamp_min(1)` 处理全 ignore；如果题目要求全 ignore 报错，应在调用层判断。
- `targets` 的 dtype 可能是 `int32` 或 `int64`：本实现接受两者并统一转 `long`；float target 直接拒绝。

**常见错**

- 先 `softmax` 再 `log`：小概率下溢；或把概率直接交给 CE（重复 softmax）。
- 忘记 `keepdim`，`log_z` 形状不对导致广播到错误轴。
- `gather` 的维度和形状写错（`targets` 没扩维、输出没 squeeze）。
- `ignore_index` 用 `-100` 直接索引；或只在分子清零、分母仍用 `B`。
- 用 `masked_fill(~valid, 0)` 之后又对整批求 mean 而不是除以 `valid.sum()`。
- 把 `reduction="mean"` 误实现成“每个 token 的平均”（这里本来就是按样本，每个样本一个类别）；在序列任务里再按 token mask 求平均是另一层封装。
- 对已经 log-softmax 的输入再套 CE；或把 logits 转成概率后才传。

**追问**

- *CE 与 NLL 的关系？* `CE = −log softmax(logits)[target] = NLL(log_softmax(logits), target)`；本实现直接手写 log-softmax + gather。
- *label smoothing / class weight 怎么加？* 把 one-hot 换成平滑分布，或对每类加权后重算期望；要注意均值分母是否还按样本数。
- *InfoNCE 怎么从这里长出来？* 把两组 `[B,D]` embedding 按行 L2 normalize，`logits = z1 @ z2.T / τ` 得 `[B,B]`，`target = arange(B)`；对 `logits` 和 `logits.T` 各做一次 CE 再取平均。第 i 行第 i 列是正样本，其余列是负样本。
- *为什么不用 `log_softmax` 之后再 `exp` 算 loss？* 没必要，且可能损失精度；CE 直接在 log 空间取目标项。
- *`F.cross_entropy` 的 `ignore_index` 语义是什么？* 默认 `-100`，被忽略的位置不进分子也不进分母；本实现与它一致，但全 ignore 时显式返回 0。

---

## 03 · KL(P‖Q) 与 token mask

**题意**：实现 `kl_p_to_q(p_logits, q_logits, valid=None, reduction="mean")`。约定 `P = softmax(p_logits)`、`Q = softmax(q_logits)`，计算 `KL(P‖Q) = Σ_c p_c (log p_c − log q_c)`；最后一维是类别维；`valid` 是可选的位置 mask（例如 `[B,T]` 的 response mask）。

**接口约束**

- `p_logits`、`q_logits` 同形 `[..., C]`，`ndim >= 2`，`C > 0`；返回逐位置 `[...]` 或标量。
- `valid` 为 bool，形状必须等于 `logits.shape[:-1]`（**位置 mask，不是类别 mask**）；`False` 的位置不计入 `sum` / `mean`。
- `"mean"` 的分母是有效位置数；全无效返回 0；`"none"` 返回 masked 后的逐位置值（无效位置为 0）。
- 方向是 `KL(P‖Q)`：`p_logits` 定义 P，`q_logits` 定义 Q；不要把两者交换。

**思路**

1. 对两边分别 `log_softmax(dim=-1)`，避免“先 softmax 再 log”在概率很小时下溢。
2. 每个位置：`per_item = Σ_c exp(log_p_c) * (log_p_c − log_q_c)`。
3. 用 `valid` 把无效位置置 0；`sum` 直接求和，`mean` 除以 `valid.sum()`（clamp 到 1）；`none` 返回逐位置向量。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def kl_p_to_q(
    p_logits: Tensor,
    q_logits: Tensor,
    valid: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """KL(P || Q) with P = softmax(p_logits), Q = softmax(q_logits), dim=-1.

    Inputs share ``[..., C]`` with ndim >= 2 and C > 0; the last axis is the
    class axis. ``valid`` is an optional bool mask shaped like ``logits.shape[:-1]``
    (e.g. [B, T] for token positions); False positions are excluded from
    "sum"/"mean". ``reduction="none"`` returns the per-position values [...].
    """
    if p_logits.shape != q_logits.shape or p_logits.ndim < 2:
        raise ValueError("p_logits and q_logits must share [..., C] with ndim >= 2")
    if p_logits.shape[-1] == 0:
        raise ValueError("last dimension must be non-empty")
    if not p_logits.is_floating_point() or not q_logits.is_floating_point():
        raise TypeError("p_logits and q_logits must be floating point")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")

    log_p = torch.log_softmax(p_logits, dim=-1)              # [..., C]
    log_q = torch.log_softmax(q_logits, dim=-1)              # [..., C]
    per_item = (log_p.exp() * (log_p - log_q)).sum(dim=-1)   # [...]
    if valid is not None:
        if valid.dtype != torch.bool:
            raise TypeError("valid must be bool")
        if valid.shape != per_item.shape:
            raise ValueError("valid must have shape logits.shape[:-1]")
        valid = valid.to(device=per_item.device)
        per_item = per_item.masked_fill(~valid, 0.0)
    if reduction == "none":
        return per_item
    if reduction == "sum":
        return per_item.sum()
    if valid is None:
        return per_item.mean()
    return per_item.sum() / valid.sum().clamp_min(1).to(per_item.dtype)
```

**关键 shape、梯度与边界**

- `[B, T, C]` → `per_item [B, T]`；`valid [B, T]`；`"none"` 输出 `[B, T]`，`"mean"` / `"sum"` 是标量。
- 梯度：把 P 当作固定目标时，`∂KL/∂q_logits = q − p`（逐位置）；若 `p_logits` 也需要梯度（未 detach），`∂KL/∂p_logits = p ⊙ ((log p − log q) − KL)`。取平均时再除以有效位置数；无效位置梯度为 0。教师 / reference 一侧通常 `detach()`，否则会把梯度回传到不该更新的网络。
- `KL(P‖Q) ≥ 0`，`P = Q` 时为 0；它**不对称**：`KL(P‖Q) ≠ KL(Q‖P)`。浮点误差可能让结果略小于 0（`~-1e-8`），报告时可 `clamp_min(0)`。
- `valid` 只决定哪些**位置**计入，不屏蔽类别；如果要忽略某些类别，应在 `p_logits` 一侧置零概率或另写 mask。
- 全部无效时 `mean` 返回 0（与 02 的约定一致），不产生 NaN。
- 使用 `log_softmax` 而不是 `softmax().log()`；`p_logits` 与 `q_logits` 的 shape 必须完全一致。

**关于 `F.kl_div`**：它接收的通常是 `input = log Q`、`target = P`（概率），逐元素算 `P * (log P − log Q)`；`reduction="batchmean"` 才是按 batch 平均。参数方向、是否 `log_target`、reduction 都很容易记反。面试时先声明数学方向，再决定是否用 API；本实现不依赖它。

**常见错**

- 把方向说成 / 写成 `KL(Q‖P)`；教师与学生对调。
- 把 `valid` 当成类别 mask，或 shape 写成 `[B, T, 1]`。
- 用 `softmax` 后 `log`；或在 `F.kl_div` 里把 `input` 和 `target` 的顺序搞反。
- 对 `p_logits` 不 detach，却以为梯度只回传到 Q；或者本意是要更新 P，却 detach 了 P。
- 用整个 batch 的 `mean()` 而不是有效位置数；无效位置仍被计入分母。
- 只看逐位置 KL 的均值，不看 token mask；padding token 的 KL 会稀释 loss。

**追问**

- *KL 与 CE 的关系？* `CE(P,Q) = H(P) + KL(P‖Q)`。若 P 固定，二者对 Q 的梯度相同；KL 为 0 表示分布一致。
- *forward KL 与 reverse KL 的区别？* `KL(P‖Q)`（P 是目标）是 mass-covering，Q 尽量覆盖 P 的支持；`KL(Q‖P)` 是 mode-seeking，更倾向集中到 P 的某个峰。用哪个取决于你把谁当“数据分布 / 目标”。
- *为什么不用 `p * (log p − log q)` 里的 `log p` 用 `p_logits` 直接算？* 那样不对：`log p_c = p_logits_c − logsumexp(p_logits)`；`log_softmax` 已包含归一化项。
- *训练中 `valid` 怎么来？* 通常由 response mask 或 padding mask 得到；prompt 部分不计入蒸馏 / KL，只作为条件。
- *数值上怎样更稳？* 两侧都用 `log_softmax`；fp16 下可先升到 fp32 算 loss；极端 logits 下考虑 clamp，但要记录它改变了什么。

---

## 04 · Scaled Dot-Product Attention 与从 X 开始的 MHA

**题意**：先实现 `attention_core(q, k, v, mask=None)`，再实现 `MultiHeadSelfAttention(d_model, num_heads)`：输入 `x [B,T,d_model]`，经 `q_proj/k_proj/v_proj` 生成 Q/K/V、拆 head、调用 attention core、合并 head、再过 `out_proj`。

**接口约束**

- `q [B,Hq,L,D]`、`k [B,Hq,S,D]`、`v [B,Hq,S,Dv]` → 输出 `[B,Hq,L,Dv]`；`L` 与 `S` 可以不同，`Dv` 可以与 `D` 不同；`K` 与 `V` 的 `S` 必须一致。
- `mask` 为 bool，可广播到 `[B,Hq,L,S]`，`True = allowed`；`None` 表示全允许。
- 缩放使用 `1/sqrt(D)`（Q/K 的 head 宽度），不是 `Dv`，也不是 `L` 或 `S`。
- 不调用 `F.scaled_dot_product_attention`；使用 §01 的 `masked_softmax`；全屏蔽 query 行在 **attention core 的输出**上为 0。
- MHA：`d_model > 0`、`num_heads > 0`、`d_model % num_heads == 0`；`x` 必须是 rank 3 且最后一维为 `d_model`；输出形状与 `x` 相同。

**思路**

1. 三个 `nn.Linear` 各自把 `[B,T,d_model]` 投到 `[B,T,H·D]`（Linear 只作用于最后一维，不改 token 数）。
2. 拆 head：`reshape(B,T,H,D)` 再 `transpose(1,2)` → `[B,H,T,D]`，把 head 放到 batch-like 的前置轴，才能对每个 head 独立做 `[L,D] × [D,S]`。
3. 每个 head：`scores = Q @ Kᵀ / sqrt(D)` → `[B,H,L,S]`；沿最后一维做稳定 softmax（带 mask）→ `weights`；`weights @ V` → `[B,H,L,Dv]`。
4. 合并：`transpose(1,2).reshape(B,L,H·Dv)`，再过 `out_proj` 回到 `[B,L,d_model]`。

**参考实现**（依赖：PyTorch；省略公共 import；复用 §01 的 `stable_softmax` / `masked_softmax`）

```python
def attention_core(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Scaled dot-product attention over head-major tensors.

    q [B, Hq, L, D], k [B, Hq, S, D], v [B, Hq, S, Dv] -> [B, Hq, L, Dv].
    ``mask`` is bool, broadcastable to [B, Hq, L, S], True = allowed. Scores
    are scaled by 1/sqrt(D) (Q/K width, not Dv). A fully blocked query row
    returns a zero vector at the attention-core output. This readable baseline
    materialises the [B, Hq, L, S] score/weight matrix.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be rank 4: [B, H, T, D]")
    batch, heads, _, head_dim = q.shape
    if head_dim == 0:
        raise ValueError("head_dim must be positive")
    if k.shape[:2] != (batch, heads) or v.shape[:2] != (batch, heads):
        raise ValueError("q, k, v must share batch and head dimensions")
    if k.shape[2] != v.shape[2] or k.shape[3] != head_dim:
        raise ValueError("k must be [B,H,S,D] and v must be [B,H,S,Dv]")
    if k.shape[2] == 0:
        raise ValueError("source length S must be positive")

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)  # [B,H,L,S]
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("mask must be bool with True = allowed")
        try:
            mask = torch.broadcast_to(mask.to(device=q.device), scores.shape)
        except RuntimeError as exc:
            raise ValueError("mask must broadcast to [B,H,L,S]") from exc
        weights = masked_softmax(scores, mask)
    else:
        weights = stable_softmax(scores)
    return torch.matmul(weights, v)

class MultiHeadSelfAttention(nn.Module):
    """MHA from hidden states: X [B,T,d_model] -> [B,T,d_model]."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, z: Tensor) -> Tensor:
        """[B, T, H*D] -> [B, H, T, D] (a view reshape, not a transpose)."""
        batch, length, _ = z.shape
        return z.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, y: Tensor) -> Tensor:
        """[B, H, L, D] -> [B, L, H*D]; L is the query/output length."""
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [B, T, d_model]")
        q = self._split_heads(self.q_proj(x))  # [B, H, T, D]
        k = self._split_heads(self.k_proj(x))  # [B, H, T, D]
        v = self._split_heads(self.v_proj(x))  # [B, H, T, D]
        y = attention_core(q, k, v, mask)      # [B, H, T, D]
        return self.out_proj(self._merge_heads(y))
```

**关键 shape、梯度与边界**

| 步骤 | 形状 | 说明 |
|---|---|---|
| `x` | `[B,T,d_model]` | 输入 hidden |
| `q_proj(x)` | `[B,T,H·D]` | Linear 只改最后一维 |
| `reshape(B,T,H,D).transpose(1,2)` | `[B,H,T,D]` | 拆 head；只改轴/视图 |
| `q @ kᵀ / sqrt(D)` | `[B,H,L,S]` | 每个 head 的 query × key |
| softmax over `dim=-1` | `[B,H,L,S]` | 每个 query 对 S 个 key 归一化 |
| `weights @ v` | `[B,H,L,Dv]` | 按权重读 V |
| `transpose(1,2).reshape(B,L,H·Dv)` | `[B,L,H·Dv]` | 合并 head；这里的长度是 L |
| `out_proj` | `[B,L,d_model]` | 回到模型宽度 |

- **梯度**：若 `g = ∂L/∂weights`，则 `∂L/∂scores = weights ⊙ (g − Σ_j g_j weights_j)`（逐行），再乘 `1/sqrt(D)` 回传到 Q/K；masked 位置梯度为 0；Q/K/V 与四个投影都会得到梯度。用 `torch.autograd` 对 `out.square().mean().backward()` 检查所有参数 `.grad` 非 None 且 finite，是最小自测。
- **缩放**：`sqrt(D)` 来自点积方差随 `D` 增大；不缩放时 logits 绝对值过大、softmax 饱和、梯度变小。写代码时用 `q.shape[-1]`，不要从 `v` 或 `d_model` 取。
- **全屏蔽行**：`attention_core` 返回 0。但 `MultiHeadSelfAttention` 的 `out_proj` 带 bias，所以经过模块后该行会得到 `out_proj.bias`（所有全屏蔽 query 相同），不是严格全 0；若业务要求严格零输出，在模块外再乘 query mask，或在 loss 里屏蔽这些行。
- **复杂度**：时间 `O(B·Hq·L·S·(D+Dv))`，显存 `O(B·Hq·L·S + B·Hq·L·Dv)`（本 baseline 会物化完整 scores / weights）；`L≈S≈T` 时是 `O(T²)`。FlashAttention 优化的是 IO/中间矩阵，不改变这里的数学。

**常见错**

- **先 `transpose` 再 `reshape`**：`[B,T,H,D] → transpose → [B,H,T,D]` 才是对的；顺序反了会把 token 与 head 的数值混在一起，而且不一定报错。
- 缩放用了 `d_model`、`Dv` 或 `S`；或根本不缩放。
- 忘记 `k.transpose(-2,-1)`，或转错轴（转成 `[B,D,H,S]` 之类）。
- mask 语义取反、在 softmax 之后才 mask、mask dtype 不是 bool；或 mask 不能广播到 `[B,H,L,S]`。
- 合并时用了 `S` 或 `memory` 长度；`out_proj` 输入宽度写成 `d_model` 而不是 `H·Dv`（当 `Dv ≠ D` 时）。
- 用 `view` 作用在 transpose 后非 contiguous 的张量上；用 `reshape` 前忘了 `transpose(1,2)`。
- 对 padded query 行也期望输出 0：core 只按 key 列 mask，padded query 行仍会产生输出；需要 query-side mask 或 loss mask。
- 把多头说成“每个 head 固定负责一种语法功能”，或把 attention 权重当成因果解释。

**追问**

- *为什么除以 `sqrt(D)`？* 若 q、k 各维独立、均值 0、方差 1，点积方差约为 D；除以 `sqrt(D)` 把尺度拉回，防止 softmax 饱和。
- *为什么要多个 head？* 让不同子空间学习不同的关系模式；不是把 `d_model` 简单切成互不相关的任务。
- *`out_proj` 的作用？* 混合各 head 的信息并回到模型宽度，方便与 residual 相加。
- *self-attention 与 cross-attention 的差别？* self 的 Q/K/V 都来自同一个 `x`；cross 的 Q 来自 query 流，K/V 来自 memory 流（见 06）。
- *为什么 baseline 不直接用 `F.scaled_dot_product_attention`？* 面试要展示数据流、mask、缩放与 shape；生产中再用 fused/SDPA，并保留手写参照做小规模对拍。
- *attention 权重能解释模型吗？* 不能直接等同于解释或因果；它只是内部 soft routing。
- *`L≠S` 什么时候发生？* cross-attention；或者 decode 时 `L=1, S=past+1`（见 08）。

---

## 05 · Causal Mask 与 Key-Padding Mask

**题意**：实现两个 mask 构造函数，并与 §04 的 `MultiHeadSelfAttention` 组合：

- `causal_allowed_mask(query_length, source_length=None, past_length=0, device=None)` → `[1,1,L,S]`；
- `self_attention_allowed_mask(valid, causal=True, past_length=0)` → `[B,1,L,S]`，其中 `valid [B,S]` 的 `True` 表示真实 key。

**接口约束**

- `True = allowed`。query 行 `r` 的绝对位置是 `past_length + r`，key 列 `c` 的绝对位置是 `c`；允许当且仅当 `c <= past_length + r`。
- 默认 `source_length = past_length + query_length`；若 `source_length < past_length + query_length` 抛 `ValueError`；`query_length <= 0` 或 `past_length < 0` 也报错。
- `valid` 必须为 bool `[B,S]`；结果形状 `[B,1,L,S]`（`L = S - past_length`），可广播到 `[B,H,L,S]`。
- 只 mask **key** 列：padded query 行不会在这里被清零；是否把 padded query 的输出从 pooling / loss 里剔除，由下游决定。
- 与 `MultiHeadSelfAttention(x, mask)` 组合时，mask 的最后一维必须对应 `S`，倒数第二维对应 `L`。

**思路**

1. 构造 query 位置 `[L,1]` 和 key 位置 `[1,S]` 的矩阵，比较 `k_pos <= q_pos`；加上 `past_length` 后，同一套规则同时覆盖 prefill（`past=0`）、单 token decode（`L=1, S=past+1`）和多 token chunk decode。
2. padding：`valid[:, None, None, :]` 形状 `[B,1,1,S]`，与 `[1,1,L,S]` 的 causal mask 做逻辑与，自动广播成 `[B,1,L,S]`。
3. 把组合 mask 传给 `attention_core` / MHA；softmax 内部用 §01 的两次 mask 处理全屏蔽行。

**参考实现**（依赖：PyTorch；省略公共 import；复用 §01 的 `masked_softmax` 与 §04 的 `attention_core` / `MultiHeadSelfAttention`）

```python
def causal_allowed_mask(
    query_length: int,
    source_length: int | None = None,
    past_length: int = 0,
    device: torch.device | None = None,
) -> Tensor:
    """Return a bool [1, 1, L, S] causal mask, True = allowed.

    Query row r has absolute position ``past_length + r``; key column c has
    position c. Key c is allowed iff ``c <= past_length + r``. Normally
    ``S == past_length + L``: prefill uses past=0, single-token decode uses
    L=1 and S=past+1. If S is larger, positions beyond past+L count as future
    keys and stay blocked for the last query.
    """
    if query_length <= 0:
        raise ValueError("query_length must be positive")
    if past_length < 0:
        raise ValueError("past_length must be non-negative")
    if source_length is None:
        source_length = past_length + query_length
    if source_length < past_length + query_length:
        raise ValueError("source_length must cover past_length + query_length")
    q_pos = past_length + torch.arange(query_length, device=device)[:, None]  # [L, 1]
    k_pos = torch.arange(source_length, device=device)[None, :]               # [1, S]
    return (k_pos <= q_pos)[None, None]

def self_attention_allowed_mask(
    valid: Tensor,
    causal: bool = True,
    past_length: int = 0,
) -> Tensor:
    """Combine a [B, S] key-validity mask with an optional causal mask.

    ``valid[b, s]`` is True for a real key token. The result is bool
    [B, 1, L, S] with L = S - past_length, broadcastable to [B, H, L, S].
    Only keys are masked: a padded query row is not zeroed here, so decide
    separately whether padded-query outputs enter pooling or the loss.
    """
    if valid.ndim != 2 or valid.dtype != torch.bool:
        raise ValueError("valid must be a bool tensor [B, S]")
    batch, source_length = valid.shape
    query_length = source_length - past_length
    if query_length <= 0:
        raise ValueError("past_length must be smaller than the source length")
    key_mask = valid[:, None, None, :]  # [B, 1, 1, S]
    if causal:
        return key_mask & causal_allowed_mask(
            query_length, source_length, past_length, device=valid.device
        )
    return key_mask.expand(batch, 1, query_length, source_length)
```

用法：

```python
mha = MultiHeadSelfAttention(d_model=8, num_heads=2)
mask = self_attention_allowed_mask(valid)   # valid: bool [B, S]
y = mha(x, mask)
```

**关键 shape、梯度与边界**

| 量 | 形状 | 备注 |
|---|---|---|
| causal mask | `[1,1,L,S]` | 共享给所有 batch / head |
| padding key mask | `[B,1,1,S]` | 只描述 key 是否真实 |
| 组合 mask | `[B,1,L,S]` | 广播到 `[B,H,L,S]` |
| scores / weights | `[B,H,L,S]` | 最后一维是 key/source |

- 例子：`L=S=4, past=0` 得到下三角（含对角线）；`L=1,S=5,past=4` 是全 True；`L=2,S=5,past=3` 的第 0 行是 `[T,T,T,T,F]`、第 1 行全 True。`L=S=1` 是 `[[T]]`。
- **梯度**：被 mask 的 key 对输出没有贡献，其 K/V 梯度为 0；被 mask 的 score 位置梯度也为 0。全屏蔽 query 行在 core 输出为 0（但带 bias 的 `out_proj` 会留下 bias，见 §04）。
- **不要**在 decode 时复用 `tril(L,L)`：`L=1` 时它只允许一个 key，而当前 token 应能读全部 `past+1` 个 key。
- **padding 的 query 侧**：如果 padded query 的行参与 mean pooling 或 loss，必须另行 mask；只做 key-side mask 并不能让 padded query 的输出为 0。
- 数值边界：本实现用 `finfo.min` + 二次清零，因此全屏蔽行不会 NaN；如果把 mask 实现成 `scores + (-1e9)`，dtype 或尺度不同时可能出错。

**常见错**

- 把 `True` 当“屏蔽”；或把 `valid` 的 True/False 语义写反。
- 广播轴错：把 `[B,S]` 直接与 `[1,1,L,S]` 相加/相与，或写成 `[B,1,S]` 导致 query 与 key 轴错位。
- `causal_allowed_mask` 的 `past_length` 少算 1 / 多算 1：decode 时第一个新 query 的绝对位置是 `past_length`，不是 `past_length+1`。
- mask 在 softmax 之后才生效；或只 fill 不二次清零导致全屏蔽行均匀分布。
- 对 padded query 的输出不做下游 mask；或把 padding 加到 query 轴后误以为 attention 会自动处理。
- 用 `torch.tril` 直接处理 `L≠S` 或带 past 的情况；或把 causal mask 和 padding mask 写成两套互不相交的维度。
- 把 `F.scaled_dot_product_attention` 的 `is_causal=True` 与显式 `attn_mask` 同时传入（不同版本可能报错或语义不同）；本 baseline 只用显式 bool mask。

**追问**

- *decode 时 mask 怎么构造？* 当前 query 绝对位置 `past_length + arange(L)`，key 位置 `arange(S)`，`k_pos <= q_pos`；这就是本实现。
- *为什么 padding 只 mask key 侧？* 对有效 query 来说，padding 只是“不可读的 key”；padded query 的行是否需要清零取决于下游是否使用它。
- *为什么 mask 两次？* 第一次阻止非法 key 赢得 row max；第二次防止全屏蔽行因 `floor − floor = 0` 得到均匀概率。详见 §01。
- *sliding window 怎么加？* 在 causal 基础上再与 `(q_pos − k_pos) < window` 相与；dense 实现仍然算全量 `[L,S]`，真正省 FLOPs 需要稀疏 kernel。
- *block-sparse 与 window 的区别？* window 是规则局部邻域；block-sparse 是显式的 block pair 集合，可包含全局 / 跨段连接；两者都可以与 causal 取交集。
- *训练时 `is_causal` 和 padding mask 同时存在怎么办？* 先明确库的 API 约定（`is_causal=True` 通常不允许再传 `attn_mask`），再选择“显式 mask”或“库支持的组合”；不要凭记忆混用。

---

## 06 · Cross-Attention

**题意**：实现 `CrossAttention(query_dim, memory_dim, num_heads, head_dim, value_head_dim=None)`：`forward(query [B,L,query_dim], memory [B,S,memory_dim], mask=None) -> [B,L,query_dim]`。Q 来自 query 流，K/V 来自 memory 流；允许 `L ≠ S` 与 `Dv ≠ D`。

**接口约束**

- 所有维度为正；`q_proj: query_dim → H·D`，`k_proj: memory_dim → H·D`，`v_proj: memory_dim → H·Dv`，`out_proj: H·Dv → query_dim`；`value_head_dim` 缺省等于 `head_dim`。
- `query` / `memory` 都是 rank 3，最后一维分别匹配 `query_dim` / `memory_dim`，batch 相同；输出长度始终是 query 的 `L`，最后一维是 `query_dim`。
- `mask` 为 bool，可广播到 `[B,H,L,S]`（最后一维对应 memory 的 `S`）；`None` 表示全允许。
- `_merge` 使用 `L`（`y.shape[2]`），不是 `S`；`out_proj` 的输入宽度是 `H·Dv`，不是 `H·D` 或 `query_dim`。

**思路**

1. Q 只从 `query` 投影并拆 head；K、V 都从 `memory` 投影并拆 head（K 宽 `H·D`，V 宽 `H·Dv`）。
2. `attention_core(q, k, v, mask)` 得到 `[B,H,L,Dv]`；scores 是 `[B,H,L,S]`。
3. `_merge` 把 `[B,H,L,Dv]` 变 `[B,L,H·Dv]`，再过 `out_proj` 回 `query_dim`，才能与 query stream 做 residual。

**参考实现**（依赖：PyTorch；省略公共 import；复用 §04 的 `attention_core`）

```python
class CrossAttention(nn.Module):
    """Query stream reads a separate memory stream; output keeps length L."""

    def __init__(
        self,
        query_dim: int,
        memory_dim: int,
        num_heads: int,
        head_dim: int,
        value_head_dim: int | None = None,
    ):
        super().__init__()
        value_head_dim = head_dim if value_head_dim is None else value_head_dim
        if min(query_dim, memory_dim, num_heads, head_dim, value_head_dim) <= 0:
            raise ValueError("all dimensions must be positive")
        self.query_dim = query_dim
        self.memory_dim = memory_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.value_head_dim = value_head_dim
        self.qk_width = num_heads * head_dim
        self.value_width = num_heads * value_head_dim
        self.q_proj = nn.Linear(query_dim, self.qk_width)
        self.k_proj = nn.Linear(memory_dim, self.qk_width)
        self.v_proj = nn.Linear(memory_dim, self.value_width)
        self.out_proj = nn.Linear(self.value_width, query_dim)

    def _split(self, z: Tensor, head_dim: int) -> Tensor:
        """[B, T, H*head_dim] -> [B, H, T, head_dim]."""
        batch, length, _ = z.shape
        return z.reshape(batch, length, self.num_heads, head_dim).transpose(1, 2)

    def _merge(self, y: Tensor) -> Tensor:
        """[B, H, L, Dv] -> [B, L, H*Dv]; the length is query L, not memory S."""
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.value_width)

    def forward(
        self,
        query: Tensor,
        memory: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        if query.ndim != 3 or query.shape[-1] != self.query_dim:
            raise ValueError("query must be [B, L, query_dim]")
        if memory.ndim != 3 or memory.shape[-1] != self.memory_dim:
            raise ValueError("memory must be [B, S, memory_dim]")
        if query.shape[0] != memory.shape[0]:
            raise ValueError("query and memory batch sizes must match")
        q = self._split(self.q_proj(query), self.head_dim)            # [B, H, L, D]
        k = self._split(self.k_proj(memory), self.head_dim)           # [B, H, S, D]
        v = self._split(self.v_proj(memory), self.value_head_dim)     # [B, H, S, Dv]
        y = attention_core(q, k, v, mask)                             # [B, H, L, Dv]
        return self.out_proj(self._merge(y))
```

**关键 shape、梯度与边界**

```text
query  [B,L,query_dim]  → q_proj → [B,H,L,D]
memory [B,S,memory_dim] → k_proj → [B,H,S,D]
                        → v_proj → [B,H,S,Dv]
attention_core(q,k,v,mask) → [B,H,L,Dv]
merge → [B,L,H·Dv] → out_proj → [B,L,query_dim]
```

- 输出长度只由 query 决定；`S` 只出现在 scores 的最后一维与 memory 的 K/V 上。
- **梯度**：query 通过 q 分支回传；memory 通过 k 和 v 两个分支回传；masked memory 位置的 K/V 梯度为 0；输出投影把 `H·Dv` 混回 `query_dim`。
- `Dv ≠ D` 时：`v_proj` 宽度、`out_proj` 输入宽度、`_merge` 的 reshape 宽度都要用 `value_head_dim`；`attention_core` 的缩放仍用 `D`（Q/K 宽度），不是 `Dv`。
- `L ≠ S` 时：mask 的倒数第二维是 `L`、最后一维是 `S`；memory padding mask 是 `valid[:, None, None, :]` → `[B,1,1,S]`，自动广播。
- 如果 mask 只有 `[B,S]`（没扩维），`attention_core` 的广播检查会报 `ValueError`；这是有意的 fail-fast。

**常见错**

- 把 K/V 也从 query 投影（变成 self-attention）；或把 Q 从 memory 取。
- `_merge` 里用了 memory 的 `S` 当输出长度；`out_proj` 输入宽度写成 `H·D` 或 `query_dim`（`Dv ≠ D` 或 `query_dim ≠ H·D` 时会错）。
- 忘了 `value_head_dim` 的默认值或传错；`_split` 用错 `head_dim` / `value_head_dim`。
- mask 维度对调（把 `L` 和 `S` 写反）；或忘记给 memory padding 加 `[:, None, None, :]`。
- 期待输出长度等于 `S`；或直接拿 `memory` 的序列长度去 reshape 输出。
- batch 不一致不校验，靠广播得到看似能跑的错结果。
- 把 cross-attention 与“拼接两条序列后做 self-attention”混为一谈；两者 K/V 的来源与 mask 设计不同。

**追问**

- *什么时候用 cross-attention？* 一个流要读取另一个流：encoder-decoder 翻译、文本 query 读图像/音频 patch、扩散模型图像 latent 读文本条件等。
- *Q/K/V 是否来自同一个 latent？* self 是同一个 `x` 的三次投影；cross 的 Q 来自 query latent，K/V 来自 memory latent；拼接后再做 self-attention 是第三种做法。
- *memory 的 K/V 可以缓存吗？* 可以：如果 memory 固定（如 encoder 输出、图像特征），K/V 只需算一次，多个 query chunk 复用；这与 decoder 自回归 self-attention 的 KV cache 不是同一回事。
- *`query_dim` 与 `H·D` 必须相等吗？* 不必；`out_proj` 负责从 `H·Dv` 投回 `query_dim`，以便 residual。
- *memory 侧需要 query mask 吗？* 本实现只接受 key-side mask；如果你还要屏蔽某些 query 的输出，在下游 loss / pooling 里做。
- *自回归 decode 能用 cross-attention 吗？* 可以：query 每次是新 token，K/V 是固定的 memory；这时 Q 长度为 1、S 是 memory 长度。

---

## 07 · Grouped-Query Attention（GQA）

**题意**：实现 `grouped_query_attention(q, k, v, mask=None)`、`expand_kv_heads(k, num_query_heads)` 和 `GroupedQuerySelfAttention(d_model, num_query_heads, num_kv_heads)`。GQA 中 Q 有 `Hq` 个 head，K/V 只有 `Hkv` 个 head，且 `Hq % Hkv == 0`；每 `g = Hq / Hkv` 个 query head 共享一个 KV head。

**接口约束**

- `q [B,Hq,L,D]`、`k [B,Hkv,S,D]`、`v [B,Hkv,S,Dv]` → `[B,Hq,L,Dv]`；`Hkv > 0` 且 `Hq % Hkv == 0`；`K` 与 `V` 的 batch/head/source 必须一致。
- **映射方向**：query head `h` 读取 KV head `h // g`（连续分组：`[0..g-1]` 读 KV 0，`[g..2g-1]` 读 KV 1，……）；不是 `h % Hkv`。
- `mask` 可广播到 `[B,Hq,L,S]`；`Hkv = Hq` 退化为 MHA，`Hkv = 1` 是 MQA。
- 模块：`d_model % Hq == 0`；`head_dim = d_model // Hq`；`q_width = Hq·D`（= `d_model`）；`kv_width = Hkv·D`；`out_proj: Hq·D → d_model`。
- 本实现的 `repeat_interleave` 会把 K/V 物理展开到 `[B,Hq,S,D]`，这是可读教学版；生产 kernel 可以保留 group 映射不复制。

**思路**

1. 投影层本身就不一样：Q 输出 `Hq·D`，K/V 输出 `Hkv·D`；GQA 不是“先算 Hq 份再删”。
2. 拆 head 后得到 `q [B,Hq,T,D]`、`k/v [B,Hkv,T,D]`；沿 **head 轴** `dim=1` 用 `repeat_interleave(g)` 把每个 KV head 复制 g 次 → `[B,Hq,S,D]`，再调用 `attention_core`。
3. 输出合并与 MHA 相同：`[B,Hq,L,D]` → `transpose(1,2).reshape(B,L,d_model)` → `out_proj`。

**参考实现**（依赖：PyTorch；省略公共 import；复用 §04 的 `attention_core`）

```python
def expand_kv_heads(k: Tensor, num_query_heads: int) -> Tensor:
    """[B, Hkv, T, D] -> [B, Hq, T, D]: query head h reads KV head h // group."""
    if k.ndim != 4:
        raise ValueError("k must be [B, Hkv, T, D]")
    hkv = k.shape[1]
    if hkv <= 0 or num_query_heads <= 0 or num_query_heads % hkv != 0:
        raise ValueError("Hq must be positive and divisible by positive Hkv")
    return k.repeat_interleave(num_query_heads // hkv, dim=1)

def grouped_query_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """GQA core: q [B,Hq,L,D], k/v [B,Hkv,S,D(/Dv)] -> [B,Hq,L,Dv].

    The readable version repeats each KV head ``Hq/Hkv`` times along the head
    axis before calling ``attention_core``; a grouped kernel can avoid that
    copy. ``mask`` is broadcastable to [B, Hq, L, S].
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be [B, H, T, D]")
    if k.shape[:3] != v.shape[:3]:
        raise ValueError("k and v must share [B, Hkv, S]")
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must share batch and Q/K head width")
    hq, hkv = q.shape[1], k.shape[1]
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError("Hq must be positive and divisible by positive Hkv")
    k_full = expand_kv_heads(k, hq)
    v_full = expand_kv_heads(v, hq)
    return attention_core(q, k_full, v_full, mask)

class GroupedQuerySelfAttention(nn.Module):
    """GQA layer: Hq query heads, Hkv key/value heads, same head width D."""

    def __init__(self, d_model: int, num_query_heads: int, num_kv_heads: int):
        super().__init__()
        if d_model <= 0 or num_query_heads <= 0 or d_model % num_query_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_query_heads")
        if num_kv_heads <= 0 or num_query_heads % num_kv_heads != 0:
            raise ValueError("num_query_heads must be divisible by num_kv_heads")
        self.d_model = d_model
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_query_heads
        q_width = num_query_heads * self.head_dim
        kv_width = num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, q_width)
        self.k_proj = nn.Linear(d_model, kv_width)
        self.v_proj = nn.Linear(d_model, kv_width)
        self.out_proj = nn.Linear(q_width, d_model)

    def _split(self, z: Tensor, heads: int) -> Tensor:
        batch, length, _ = z.shape
        return z.reshape(batch, length, heads, self.head_dim).transpose(1, 2)

    def _merge(self, y: Tensor) -> Tensor:
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [B, T, d_model]")
        q = self._split(self.q_proj(x), self.num_query_heads)  # [B, Hq, T, D]
        k = self._split(self.k_proj(x), self.num_kv_heads)     # [B, Hkv, T, D]
        v = self._split(self.v_proj(x), self.num_kv_heads)     # [B, Hkv, T, D]
        y = grouped_query_attention(q, k, v, mask)             # [B, Hq, T, D]
        return self.out_proj(self._merge(y))
```

**关键 shape、梯度与边界**

```text
X [B,T,d_model]
  → q_proj → [B,T,Hq·D] → split → [B,Hq,T,D]
  → k_proj → [B,T,Hkv·D] → split → [B,Hkv,T,D]
  → v_proj → [B,T,Hkv·D] → split → [B,Hkv,T,D]
  → expand (dim=1, repeat_interleave g) → [B,Hq,T,D]
  → attention_core → [B,Hq,T,D]
  → merge → [B,T,Hq·D] → out_proj → [B,T,d_model]
```

- **共享的 K/V 如何回传梯度**：`repeat_interleave` 的反向会把同一 KV head 的 g 份梯度**相加**，所以每个 K/V 投影参数收到的是该组 g 个 query head 的梯度之和；Q 投影按各自 head 正常回传。
- KV cache 的形状仍是 `[B,Hkv,past,D]`（K 和 V 各一份）；每层 cache 元素数约 `2·B·Hkv·S·D`，是 MHA 的 `Hkv/Hq`。**GQA 省的是 K/V 参数、cache 与带宽，不是 Q head 数。**
- dense 语义下每个 Q head 仍要对 `S` 个 key 做点积：`attention_core` 的 `[B,Hq,L,S]` 计算量没有因为 GQA 变成 `1/g`。分组 kernel 可省 K/V 的复制、读取带宽与显存，但不减少 $QK^\top$ 或 $PV$ 的乘加；只有稀疏/滑窗/线性 attention 等改变连接图的方法才降低 attention FLOPs。不要把“GQA 省 cache”说成“GQA 把 attention FLOPs 降了 g 倍”。
- `Hq=Hkv` 时与 MHA 数值等价（`repeat_interleave(1)` 是恒等）；这是最好的 sanity test：同一 state_dict 下两种模块输出应一致。
- 边界：`Hkv` 必须整除 `Hq`；`D` 与 `Dv` 可以不同（`v` 的最后一维）；`Hkv=1` 时所有 query head 共享一组 KV。

**常见错**

- **沿错轴 repeat**：沿 token 轴 `dim=2` 复制会改变“谁读谁”的语义，沿 feature 轴会改变 head 维度；必须沿 head 轴 `dim=1`。
- 混淆 `repeat_interleave` 与 `repeat`：`repeat_interleave(g, dim=1)` 是 `[k0,k0,...,k1,k1,...]`；`repeat` 是整块重复。要验证顺序而不是只看形状。
- 用 `Hq` 做 K/V 的 head 数（等于退回 MHA），或把 cache 存成 `Hq` 份（失去 GQA 的收益）。
- 把 `head_dim` 算成 `d_model // Hkv`；应始终是 `d_model // Hq`。
- 以为 `d_model` 必须等于 `Hkv·D`（不是；`q_proj` 才是 `d_model` 宽）。
- 分组方向写成 `h % Hkv`（交错分组）而不是 `h // g`（连续分组）；两者都是可能的约定，但必须与权重布局 / kernel 一致，不能混用。
- 把 GQA 与 MQA 混为一谈（MQA 是 `Hkv=1` 的特例）；或说成“Q/K/V 都分组”。

**追问**

- *GQA 为什么能保质量？* 比 MQA 保留更多 K/V 子空间，又比 MHA 少存很多 K/V；具体收益取决于训练与任务，不要背固定数字。
- *如何不物理复制 K/V？* 让 attention kernel 按 `h // g` 读取 KV；或使用 PyTorch SDPA 的 `enable_gqa=True`（要求 head 数可整除）；或对 Q 按组 reshape 后做 batched matmul。教学版用 `repeat_interleave` 是为了先保证语义正确。
- *KV cache 能省多少？* 每层约 `2·B·Hkv·S·D·bytes`（K 与 V）；对比 MHA 的 `2·B·Hq·S·D·bytes`；再乘层数。实际还要算 allocator 与对齐开销。
- *Hkv 怎么选？* 是质量 / cache / 吞吐的权衡；用消融或公开经验，不要拍脑袋。
- *`Hq % Hkv != 0` 怎么办？* 本实现直接报错；生产可以补齐/复制 head，但要明确语义，不能静默。
- *GQA 的 attention 权重和 MHA 一样吗？* 给定相同参数与输入，`Hkv=Hq` 时等价；一般 GQA 的 K/V 投影更窄，权重自然不同。

---

## 08 · KV Cache 的 Causal Self-Attention

**题意**：实现 `CausalSelfAttentionWithCache(d_model, num_heads)`：`forward(x [B,L,d_model], past_k=None, past_v=None) -> (out [B,L,d_model], k [B,H,P+L,D], v [B,H,P+L,D])`。`past=None` 是 prefill；传入 cache 时把新 K/V 接在历史后面，并让第一个新 query 的绝对位置从 `P` 开始；支持 `L=1` 的单 token decode 与 `L>1` 的 chunk decode。

**接口约束**

- `x` 是 rank 3、最后一维为 `d_model` 的当前 chunk（只包含新 token）；`past_k` / `past_v` 必须同时给或同时为 `None`；形状 `[B,H,P,D]`，batch/head/head_dim 与当前层匹配。
- 返回的 `k` / `v` 是**完整 cache**（past + current），供下一步直接使用；沿 token 轴 `dim=2` 拼接。
- 因果 mask 的 query 绝对位置是 `past_length + [0..L-1]`，key 位置是 `[0..S-1]`（`S = past_length + L`）；`P=0` 时等价于普通 causal self-attention。
- 不改写传入的 cache；不假设 `L=1`（chunk decode 合法）；错误的 cache 形状 / 只给一边 / 错误输入维度要报错。
- 输出长度是当前 `L`，不是总长度 `S`。

**思路**

1. 只对当前 `x` 做 Q/K/V 投影并拆 head；`k_new/v_new` 形状 `[B,H,L,D]`。
2. 若 `past` 非空，先校验形状，再 `torch.cat([past_k, k_new], dim=2)` 得到 `[B,H,P+L,D]`；`past` 为空时 `past_length=0`，直接用新 K/V。
3. 用 §05 的 `causal_allowed_mask(L, S=P+L, past_length=P)` 构造 `[1,1,L,S]`；调用 `attention_core(q, k, v, mask)`；合并 head、过 `out_proj`。
4. 返回 `(output, k, v)`；推理循环把返回的 `k/v` 存起来传给下一步。GQA 版本只需把 cache 存成 `[B,Hkv,P,D]` 并在 attention 前展开。

**参考实现**（依赖：PyTorch；省略公共 import；复用 §01 / §04 / §05）

```python
class CausalSelfAttentionWithCache(nn.Module):
    """Causal MHA with an external KV cache; prefill and decode share one path."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, z: Tensor) -> Tensor:
        batch, length, _ = z.shape
        return z.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, y: Tensor) -> Tensor:
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.d_model)

    def forward(
        self,
        x: Tensor,
        past_k: Tensor | None = None,
        past_v: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(output, k, v)``; k/v are the full cache including current tokens.

        ``x`` is [B, L, d_model] (only the current chunk). Passing no past is
        prefill. With a past cache ``[B, H, P, D]`` the new K/V are appended
        along the token axis (dim=2) and the first current query gets absolute
        position P. The returned k/v hold the concatenated prefix for the next
        call. Chunked decode with L > 1 is supported by the same mask rule.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [B, L, d_model]")
        if (past_k is None) != (past_v is None):
            raise ValueError("pass both past_k and past_v, or neither")

        q = self._split_heads(self.q_proj(x))      # [B, H, L, D]
        k_new = self._split_heads(self.k_proj(x))  # [B, H, L, D]
        v_new = self._split_heads(self.v_proj(x))  # [B, H, L, D]
        batch, _, length, _ = q.shape

        if past_k is None:
            past_length = 0
            k, v = k_new, v_new
        else:
            if past_k.ndim != 4 or past_v.ndim != 4:
                raise ValueError("past_k and past_v must be [B, H, past, D]")
            if past_k.shape != past_v.shape:
                raise ValueError("past_k and past_v must have the same shape")
            if (
                past_k.shape[0] != batch
                or past_k.shape[1] != self.num_heads
                or past_k.shape[3] != self.head_dim
            ):
                raise ValueError("past K/V must be [B, H, past, head_dim] for this layer")
            past_length = past_k.shape[2]
            k = torch.cat([past_k, k_new], dim=2)  # [B, H, P+L, D]
            v = torch.cat([past_v, v_new], dim=2)  # [B, H, P+L, D]

        mask = causal_allowed_mask(length, k.shape[2], past_length, device=x.device)
        y = attention_core(q, k, v, mask)          # [B, H, L, D]
        return self.out_proj(self._merge_heads(y)), k, v
```

**关键 shape、梯度与边界**

| 阶段 | 输入 | cache / 输出 |
|---|---|---|
| prefill | `x [B,L,d_model]` | `k/v [B,H,L,D]`；mask `[1,1,L,L]` |
| 单 token decode | `x [B,1,d_model]`，`past [B,H,P,D]` | `k/v [B,H,P+1,D]`；mask `[1,1,1,P+1]` 全 True |
| chunk decode | `x [B,L,d_model]`，`past [B,H,P,D]` | `k/v [B,H,P+L,D]`；mask `[1,1,L,P+L]` 下三角偏移 P |
| 输出 | — | `out [B,L,d_model]` |

- **正确性不变量**：同一序列一次 prefill 的输出，应与逐 token decode、任意 chunk 切分的输出在浮点容差内一致；最终 cache 也应一致。这是最有力的自测（见 `reference/test_torch_drills.py` 的 `KVCacheTests`）。
- **梯度 / 训练**：cache 是推理优化，不改变因果注意力的数学；训练时通常整段 forward，不建 cache。若确实在带 cache 的图里训练（如截断 BPTT），注意 `past_k/past_v` 是否仍连着计算图、是否该 `detach()`；本实现不自动 detach。
- 只缓存 K/V，不缓存 Q：Q 只被当前 query 使用一次；历史 K/V 会被后续每个 query 重新读取。
- 每步 decode 仍需对历史 `S` 个 key 做点积：时间 `O(B·H·S·D)`（`S≈past+1`），不是 `O(1)`；省掉的是“重算历史 K/V 投影”，不是把 attention 变成常数。
- 复杂度：prefill `O(B·H·L²·D)`（每层）；decode 每步 `O(B·H·S·D)`；每层 cache 元素数约 `2·B·H·S·D`（K+V）。
- `past` 长度可以为 0（空 cache）但必须是合法的 `[B,H,0,D]`；`past_k` 与 `past_v` 不一致、只给一边、head 数不匹配都要报错。

**常见错**

- `torch.cat` 沿 head 轴或 feature 轴；必须沿 token 轴 `dim=2`。
- decode 时仍用 `tril(L,L)` 或 `causal_allowed_mask(L, L)`：`L=1` 时只允许 1 个 key，丢了历史；必须传 `source_length=P+L, past_length=P`。
- 只返回新 K/V，不返回拼接后的完整 cache；或把完整 cache 再和 `past` 拼一次（重复历史）。
- 第一个新 query 的绝对位置写错（用 `P+1` 或 `L`）；正确是 `P`。
- 忘记校验 `past_k.shape` 与 `past_v.shape`；或让 `past_k` 与 `past_v` 来自不同 batch / 长度。
- 把 cache 当训练状态，未 `detach` 导致图越接越长；或推理时忘记 `torch.no_grad()`。
- 以为 decode 必须 `L=1`：本实现支持 chunk decode；但 chunk 的 mask 要按绝对位置构造。
- 要求 prefill 与 decode 的结果逐 bit 相同：不同 matmul 形状与归约顺序会带来 `~1e-6` 级差异，用合理容差比较。
- 给 Q 也建 cache；或 cache 里存的是展开成 `Hq` 份的 K/V（GQA 时白费显存）。

**追问**

- *prefill 与 decode 的区别？* prefill 一次算完 prompt 的 `L` 个 token，把 K/V 写入 cache；decode 每次只算新 token 的 Q/K/V，把新 K/V 追加到 cache 后读取全部历史。
- *为什么 decode 每步还是 O(S)？* 每个新 query 仍要读全部历史 key/value；KV cache 只是避免重复投影历史。若要亚线性，需要稀疏 / 线性 attention 等不同结构。
- *KV cache 显存怎么估？* 每层约 `2·B·Hkv·S·D·bytes`（K 与 V），乘层数；GQA 把 `Hkv` 换小。实际还要算碎片与临时 buffer。
- *GQA 怎么接 cache？* cache 存 `[B,Hkv,P,D]`；attention 前按 `h // g` 展开或交给分组 kernel；不要存 `Hq` 份。
- *prefix cache / paged cache 是什么？* 复用相同前缀的 K/V；把 cache 分页管理以降低碎片、支持共享；是系统层优化，不改变因果语义。
- *推理时为什么要 `no_grad` 和 `eval()`？* 前者不建图、省显存；后者关闭 dropout 等训练行为；二者不能互相替代。

---

## 09 · PPO Clipped Policy Loss

**题意**：实现 `ppo_clipped_policy_loss(new_logp, old_logp, advantage, valid, clip_eps=0.2)`：输入都是 token 级 `[B,T]`，`valid` 是 response mask；返回标量 loss。公式：

```text
ratio = exp(new_logp - old_logp)
surrogate = min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
loss = - sum(surrogate * valid) / max(sum(valid), 1)
```

**接口约束**

- `new_logp / old_logp / advantage / valid` 同形 `[B,T]`；`valid` 为 bool；`0 < clip_eps < 1`。
- `old_logp` 与 `advantage` 视为常数（调用方负责 `detach` / 不回传）；`new_logp` 需要梯度。
- 只实现 policy clipped core，**不包含** value loss、entropy bonus、GAE、ratio 的额外裁剪或 KL 项。
- 平均的分母是有效 token 数；全部无效返回 0；正、负 advantage 使用同一个公式，不写 if/else 分支。

**思路**

1. 先算 `ratio = exp(new_logp - old_logp)`；`exp(logp_new - logp_old)` 等价于 `π_new / π_old`。
2. 构造两项：未裁剪 `ratio * A` 与裁剪 `clamp(ratio, 1-ε, 1+ε) * A`；逐元素取 `min`。
3. `masked_fill(~valid, 0)` 后求和，除以 `valid.sum().clamp_min(1)`，取负号（优化器做最小化）。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def ppo_clipped_policy_loss(
    new_logp: Tensor,
    old_logp: Tensor,
    advantage: Tensor,
    valid: Tensor,
    clip_eps: float = 0.2,
) -> Tensor:
    """PPO clipped policy surrogate, returned as a scalar loss.

    All inputs share [B, T]; ``valid`` is bool (True = response token).
    ratio = exp(new_logp - old_logp); loss = -mean_valid(min(ratio * A,
    clip(ratio, 1-eps, 1+eps) * A)). The single min handles positive and
    negative advantages; the mean denominator is the number of valid tokens.
    This is only the policy core (no value loss, entropy or GAE).
    """
    if (
        new_logp.shape != old_logp.shape
        or new_logp.shape != advantage.shape
        or valid.shape != new_logp.shape
    ):
        raise ValueError("new_logp, old_logp, advantage and valid must share [B, T]")
    if valid.dtype != torch.bool:
        raise TypeError("valid must be bool")
    if not 0.0 < clip_eps < 1.0:
        raise ValueError("clip_eps must be in (0, 1)")

    ratio = torch.exp(new_logp - old_logp)                          # [B, T]
    unclipped = ratio * advantage
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantage
    surrogate = torch.minimum(unclipped, clipped)                   # [B, T]
    surrogate = surrogate.masked_fill(~valid, 0.0)
    denominator = valid.sum().clamp_min(1).to(new_logp.dtype)
    return -(surrogate.sum() / denominator)
```

**关键 shape、梯度与边界**

- 每个量都是 `[B,T]`，loss 是标量；梯度只通过 `new_logp` 回传，masked token 的梯度为 0。
- `min` 自动选择分支，四种情况的梯度如下（`A = advantage`，`r = ratio`）：

| 情况 | 选中的分支 | `∂loss/∂new_logp`（单个有效 token） |
|---|---|---|
| `A > 0, r > 1+ε` | clipped（常数） | `0` |
| `A > 0, r < 1−ε` | unclipped | `−A·r` |
| `A < 0, r > 1+ε` | unclipped | `−A·r`（为正，压低该坏动作的概率） |
| `A < 0, r < 1−ε` | clipped（常数） | `0` |

  注意 `min` 不是“按 advantage 正负分别 clip”：负 advantage 时被截断的是“继续降低坏动作概率”的那一侧，这正是 PPO 保守更新的含义。
- 在边界 `r = 1±ε` 处导数不唯一（实现取次梯度）；不需要为它写特判。
- 所有 token 都无效时 loss = 0；如果这不是想要的语义，应在调用层检查 `valid.any()`。
- `ratio` 用 `exp(new − old)` 而不是 `new / old`（后者在 log-prob 下不正确，且 log-prob 为负时无意义）；`old_logp` 忘记 detach 会把梯度传到旧策略。

**常见错**

- 忘记负号（优化器默认最小化 loss）；或把负号放在 `min` 里而不是最终。
- 对 `loss` 做 clamp，而不是对 `ratio` 做 clamp；或把 `clamp` 写成原地 `clamp_` 影响反向。
- 平均时除以 `B*T`（包括 padding），而不是 `valid.sum()`；或全无效时除以 0。
- 用 `new_logp / old_logp` 代替 `exp(new - old)`；或把 ratio 写成 `old/new`。
- 手动写 `if A > 0: ... else: ...` 但公式并不等价；或把 `advantage` 先做均值再逐 token。
- 把 `old_logp` 留在计算图里；把 advantage 也回传梯度。
- 把 PPO 的 policy core 说成“完整 PPO”（漏了 value loss / entropy / GAE 等），或在实现里悄悄加上别的项。
- 未说明 `clip_eps` 的范围（`0.2` 是常见值，但这是约定，不是唯一答案）。

**追问**

- *为什么 clip？* 限制新旧策略单步变化，避免高方差更新导致策略崩塌；超出区间且继续优化不再改善 surrogate 时梯度被截断。
- *完整 PPO 还缺什么？* 常见有 value loss、entropy bonus、GAE/return、可能的 KL 惩罚、mini-batch 多 epoch；面试先确认要哪一块，别把不同实现混成“标准答案”。
- *PPO 与 GRPO 的差别？* GRPO 常用同一 prompt 的一组样本做组内相对 advantage，省掉 value model；细节见 11。
- *`ratio=1` 时？* surrogate 等于 A；clip 不生效；loss 为 `-mean(A)`。
- *为什么 advantage 需要标准化？* 降低尺度敏感、稳定训练；但它是实现选择，不是 PPO 定义的一部分。
- *旧策略概率从哪来？* 采样时的 log-prob，必须与 `new_logp` 在同一 token / 同一对齐下；否则 ratio 没有意义。

---

## 10 · DPO Loss

**题意**：实现 `sequence_logprob(logits, token_ids, response_mask)` 与 `dpo_loss(...)`。DPO 直接使用 chosen / rejected 成对数据：比较 policy 与 reference 在 chosen / rejected 上的序列 log-prob 差，目标为

```text
margin = (log π(c) − log π_ref(c)) − (log π(r) − log π_ref(r))
L = − mean_B log σ(β · margin)
```

**接口约束**

- `logits [B,T,V]`；`token_ids [B,T]` 整数；`response_mask [B,T]` bool（True = response token）；**假设 `logits[:, t]` 已经对齐预测 `token_ids[:, t]`**。自回归 LM 通常要把 `logits[:, :-1]` 与 `token_ids[:, 1:]` 对齐，并同步切 `response_mask`。
- `sequence_logprob` 只对 `response_mask=True` 的 token 求 log-prob 之和，返回 `[B]`；masked token 的 id 不做范围检查，也不会贡献。
- `dpo_loss` 用 keyword-only 参数：`policy_chosen`、`policy_rejected`、`reference_chosen`、`reference_rejected`、`chosen_ids`、`rejected_ids`、`chosen_mask`、`rejected_mask`、`beta=0.1`；返回标量。
- `beta > 0`；batch 非空；policy 与 reference 的同侧 logits 形状必须一致；chosen / rejected 的 batch 必须一致。
- 参考模型通常 `requires_grad=False` 或 `detach()`；本函数不替你 detach。prompt token 的 mask 应为 False（它是条件，不是偏好行为）。

**思路**

1. 对 logits 做 `log_softmax(dim=-1)`，`gather` 出每个目标 token 的 log-prob；用 `response_mask` 把非 response 位置清零，再沿 `T` 求和得到 `[B]` 的序列 log-prob。
2. 分别算 policy / reference 的 chosen / rejected 四个序列 log-prob。
3. `margin = (π_c − ref_c) − (π_r − ref_r)`；`loss = -F.logsigmoid(beta * margin).mean()`（`logsigmoid` 数值稳定）。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def sequence_logprob(logits: Tensor, token_ids: Tensor, response_mask: Tensor) -> Tensor:
    """Sum response-token log-probabilities per sequence.

    ``logits`` [B, T, V] must already predict ``token_ids`` [B, T] position by
    position; for a causal LM the caller shifts logits and ids consistently
    (e.g. logits[:, :-1] with ids[:, 1:]). ``response_mask`` [B, T] is bool and
    selects response tokens to sum; masked ids are never range-checked and do
    not contribute. Returns [B].
    """
    if logits.ndim != 3:
        raise ValueError("logits must be [B, T, V]")
    batch, length, vocab = logits.shape
    if token_ids.shape != (batch, length) or response_mask.shape != (batch, length):
        raise ValueError("token_ids and response_mask must be [B, T]")
    if token_ids.dtype not in (torch.long, torch.int):
        raise TypeError("token_ids must be an integer tensor")
    if response_mask.dtype != torch.bool:
        raise TypeError("response_mask must be bool")
    if vocab == 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")

    token_ids = token_ids.to(device=logits.device, dtype=torch.long)
    mask = response_mask.to(device=logits.device)
    safe_ids = torch.where(mask, token_ids, torch.zeros_like(token_ids))
    if bool(((safe_ids < 0) | (safe_ids >= vocab)).any().item()):
        raise ValueError("token id out of range at an unmasked position")
    log_probs = torch.log_softmax(logits, dim=-1)                        # [B, T, V]
    token_logp = log_probs.gather(-1, safe_ids[..., None]).squeeze(-1)   # [B, T]
    return token_logp.masked_fill(~mask, 0.0).sum(dim=-1)

def dpo_loss(
    *,
    policy_chosen: Tensor,
    policy_rejected: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    chosen_ids: Tensor,
    rejected_ids: Tensor,
    chosen_mask: Tensor,
    rejected_mask: Tensor,
    beta: float = 0.1,
) -> Tensor:
    """Sequence-level DPO loss.

    margin = (log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log
    ref(rejected)); loss = mean(-logsigmoid(beta * margin)). ``*_ids`` and
    ``*_mask`` have shape [B, T]; logits have shape [B, T, V]. Reference
    logits are usually computed with no grad; this function does not detach
    them for you.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    if policy_chosen.shape != reference_chosen.shape:
        raise ValueError("policy/reference chosen logits must have the same shape")
    if policy_rejected.shape != reference_rejected.shape:
        raise ValueError("policy/reference rejected logits must have the same shape")
    if policy_chosen.shape[0] != policy_rejected.shape[0]:
        raise ValueError("chosen and rejected batch sizes must match")
    if policy_chosen.shape[0] == 0:
        raise ValueError("batch must be non-empty")

    pi_chosen = sequence_logprob(policy_chosen, chosen_ids, chosen_mask)
    pi_rejected = sequence_logprob(policy_rejected, rejected_ids, rejected_mask)
    ref_chosen = sequence_logprob(reference_chosen, chosen_ids, chosen_mask)
    ref_rejected = sequence_logprob(reference_rejected, rejected_ids, rejected_mask)
    margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)     # [B]
    return -F.logsigmoid(beta * margin).mean()
```

**关键 shape、梯度与边界**

```text
logits [B,T,V] → log_softmax → [B,T,V] → gather(-1, ids[...,None]) → [B,T]
              → mask / sum over T → seq_logprob [B]
margin [B] → -logsigmoid(beta * margin) → mean → scalar
```

- **梯度**：`∂L/∂margin = −β · σ(−β·margin)`；再经 policy 的 `π_c` 与 `π_r` 回传（reference 侧通常无梯度）。平均再乘 `1/B`；masked token 的梯度为 0；`logsigmoid` 避免 `log(sigmoid(x))` 在 x 很负时下溢。
- **先验证恒等式**：当 policy 与 reference 完全相同，`margin=0`，loss 应为 `log 2 ≈ 0.6931`。当 chosen 相对 reference 的 log-prob 提高、rejected 降低时，margin 增大、loss 下降。
- **序列求和，不是 token 平均**：DPO 的 log-prob 是 response token log-prob 的和；最后只对 batch 平均。若除以 response 长度，那是另一种“长度归一化”变体，要显式声明。
- `sequence_logprob` 的输出是 `[B]`；`gather` 的 index 需 `ids[..., None]` → `[B,T,1]`，再 `squeeze(-1)`；masked 位置先换成安全 id 0 再 gather。
- `T` 可以因样本不同而被 padding，只要 mask 正确；所有 token 都被 mask 的样本序列 log-prob 为 0（loss 仍可算，但通常应避免空 response）。
- `logits` 与 `ids` 的错位是常见 bug：若 `logits[:, t]` 预测的是 `ids[:, t+1]`，必须显式 shift；本函数不猜你的布局。

**常见错**

- **shift 错位**：把 `logits[:, t]` 当成预测 `token_ids[:, t+1]`（或相反），训练目标整体偏一格；本实现要求调用方对齐好。
- prompt token 计入 response sum；或 chosen/rejected 用了不同的 mask 却忘记说明。
- 对 token 级 log-prob 取平均而不是求和；或最后对 token 求平均而不是对 batch 求平均。
- chosen / rejected 写反；`beta` 符号错；`logsigmoid` 写成 `log(sigmoid)` 数值不稳。
- reference 没有冻结（梯度回传 / 权重跟着更新），或 reference 用了 policy 当前权重。
- 索引越界或 masked 位置仍拿 `-100` 去 gather；空 batch `.mean()` 得 NaN。
- 把 DPO 说成需要在线 reward model / rollout；标准 DPO 直接用离线 chosen-rejected pair。
- 忽略 `F.logsigmoid` 的稳定实现，自己写 `math.log(1/(1+exp(...)))` 导致溢出。

**追问**

- *DPO 与 PPO/RLHF 的关系？* DPO 把 KL 约束下的偏好优化重参数化，直接在偏好对上做分类式 loss，不需要显式 reward model 和在线采样；PPO 走 reward → advantage → policy gradient 的路线。
- *`beta` 控制什么？* 对 reference 的偏离强度 / 偏好信号的尺度；太小约束弱，太大更贴 reference；是超参，需要按任务调。
- *reference 一定要吗？* 标准 DPO 有 reference；去掉它（或做其他变体）会改变目标与稳定性，不能把无 reference 的实现当作标准 DPO。
- *为什么用序列 log-prob 的和？* 似然比是序列级；token 平均或长度归一化会改变偏好强度，尤其对长短不同的 response。
- *DPO 的评测看什么？* chosen margin、pairwise accuracy、长度偏差、reward 代理与下游指标；不要只看训练 loss。
- *常见变体有哪些？* IPO、KTO、ORPO 等改变目标或数据形式；回答时先说清是哪种目标，不要把变体混在一起。

---

## 11 · GRPO 的组内相对策略损失

**题意**：实现一个**明确约定**的 GRPO-style loss：每个 prompt 有 `G` 个 completion，`rewards [B,G]` 先在组内标准化为 advantage；policy / old / reference log-prob 与 response mask 都是 `[B,G,T]`。policy 项用 PPO-style ratio clipping；reference KL 用 k3 近似；返回 `(total_loss, policy_loss, kl_mean)`。

**接口约束**

- `new_logp / old_logp / ref_logp / response_mask` 都是 `[B,G,T]`（mask 为 bool）；`rewards [B,G]`；`G >= 1`（`G=1` 时没有组内相对信号，见下）。
- `0 < clip_eps < 1`；`kl_coef >= 0`；`eps > 0`；`rewards` 会转为 `new_logp` 的 dtype/device；`old_logp`、`ref_logp`、`rewards` 视为常数。
- 约定：
  - `advantage = (rewards − group_mean) / (group_std + eps)`，`group_mean/std` 沿 `dim=1`（G）计算；std 用**总体标准差** `unbiased=False`。
  - policy 项：`− mean_valid min(ratio * A, clip(ratio, 1−ε, 1+ε) * A)`，`ratio = exp(new − old)`，token 平均的分母是有效 token 数。
  - KL：`delta = ref_logp − new_logp`，`kl_token = exp(delta) − delta − 1`；`kl_mean` 是有效 token 的均值。
  - `total = policy_loss + kl_coef * kl_mean`。

**思路**

1. 对 `rewards` 沿 G 维求均值与总体标准差，`A = (r − mean)/(std + eps)` → `[B,G]`；`A[..., None]` 广播到 `[B,G,T]`。
2. 算 `ratio`、两项 surrogate、`min`、mask、token 平均 → `policy_loss`。
3. `delta = ref − new`；`kl_token = exp(delta) − delta − 1`；mask、token 平均 → `kl_mean`；加权求和得到 `total`。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def grpo_loss(
    new_logp: Tensor,
    old_logp: Tensor,
    ref_logp: Tensor,
    rewards: Tensor,
    response_mask: Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """One explicit GRPO-style objective; returns (total, policy_loss, kl_mean).

    Shapes: log-probs and mask [B, G, T]; rewards [B, G]. There are G sampled
    completions per prompt.

    * advantage = (reward - group mean) / (group population std + eps), over
      G (dim=1); a constant group or G == 1 gives zero advantage;
    * policy term = -mean over valid tokens of min(ratio * A,
      clip(ratio, 1-eps_clip, 1+eps_clip) * A), ratio = exp(new - old);
    * kl_mean = masked average of ``exp(delta) - delta - 1`` with
      ``delta = ref_logp - new_logp``. Sampled from the new policy, this k3
      estimator targets KL(new || ref), not KL(ref || new);
    * total = policy_loss + kl_coef * kl_mean.

    Different GRPO papers/libraries choose different clipping, KL estimators,
    std corrections and length normalisation. These conventions are explicit
    so they can be compared, not presented as the only valid GRPO formula.
    """
    if new_logp.ndim != 3:
        raise ValueError("log-probs must be [B, G, T]")
    if new_logp.shape != old_logp.shape or new_logp.shape != ref_logp.shape:
        raise ValueError("new_logp, old_logp and ref_logp must share [B, G, T]")
    if response_mask.shape != new_logp.shape or response_mask.dtype != torch.bool:
        raise ValueError("response_mask must be bool [B, G, T]")
    if rewards.shape != new_logp.shape[:2]:
        raise ValueError("rewards must be [B, G]")
    if new_logp.shape[1] == 0:
        raise ValueError("group size G must be positive")
    if not 0.0 < clip_eps < 1.0:
        raise ValueError("clip_eps must be in (0, 1)")
    if kl_coef < 0:
        raise ValueError("kl_coef must be non-negative")
    if eps <= 0:
        raise ValueError("eps must be positive")

    rewards = rewards.to(device=new_logp.device, dtype=new_logp.dtype)
    response_mask = response_mask.to(device=new_logp.device)
    group_mean = rewards.mean(dim=1, keepdim=True)                    # [B, 1]
    group_std = rewards.std(dim=1, keepdim=True, unbiased=False)      # [B, 1]
    advantage = (rewards - group_mean) / (group_std + eps)            # [B, G]

    ratio = torch.exp(new_logp - old_logp)                            # [B, G, T]
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.minimum(
        ratio * advantage[..., None],
        clipped_ratio * advantage[..., None],
    )                                                                  # [B, G, T]
    delta = ref_logp - new_logp                                       # [B, G, T]
    kl_token = delta.exp() - delta - 1.0                              # k3 estimate
    token_count = response_mask.sum().clamp_min(1).to(new_logp.dtype)
    policy_loss = -(surrogate.masked_fill(~response_mask, 0.0).sum() / token_count)
    kl_mean = kl_token.masked_fill(~response_mask, 0.0).sum() / token_count
    total = policy_loss + kl_coef * kl_mean
    return total, policy_loss, kl_mean
```

**关键 shape、梯度与边界**

```text
rewards [B,G] → mean/std keepdim [B,1] → A [B,G] → A[...,None] [B,G,1] → broadcast [B,G,T]
logp [B,G,T] → ratio → min(ratio*A, clip(ratio)*A) → mask → token mean → policy_loss
delta = ref_logp − new_logp → exp(delta) − delta − 1 → mask → token mean → kl_mean
total = policy_loss + kl_coef * kl_mean
```

- **KL 的方向（容易说反）**：`delta = log π_ref − log π_new`。当 token 由新策略采样时，`E[exp(delta) − delta − 1] = KL(π_new ‖ π_ref)`（k3 估计量）。它估计的是 **policy 到 reference** 的 KL，不是 `KL(π_ref ‖ π_new)`。可用 `π_new=[0.5,0.5]`、`π_ref=[0.9,0.1]` 验证：k3 均值 ≈ 0.5108，而反向 KL ≈ 0.3681。
- **梯度**：policy 项与 PPO 相同，只是 advantage 换成组内标准化的 `A`；KL 项对 `new_logp` 的导数是 `kl_coef · (1 − exp(delta)) / N_valid`；masked token 梯度为 0；`rewards` / `old_logp` / `ref_logp` 不接梯度。
- `G=1`：`group_std=0` → `A=0` → policy loss 为 0，只剩 KL 项；这不是有效的相对信号，调用层应避免或至少记录。所有 reward 相等时同理。
- 分母是有效 token 总数（跨 B、G、T 求和）；如果按序列长度归一化或先对每个 completion 平均再对组平均，是**另一种约定**，需要声明。
- `eps` 防止 `std=0` 时除零；`unbiased=False` 与 `unbiased=True` 在小 G 时差别明显，选哪一种要写明。
- `delta.exp()` 在极端 log-prob 差下可能溢出；生产实现可 clamp 或改用 k1 近似，但要记录改变了什么。
- 不同 GRPO 论文 / 库对 clip、KL 估计与放置、std 修正、长度归一化的选择并不一致；本实现只代表**这里声明的约定**。

**常见错**

- 沿错维求均值/方差（沿 T 而不是 G）；把 `rewards [B,G]` 的 G 当成 token 维。
- 用 `unbiased=True` 且 G=1 → 方差 NaN；或忘记 `eps`。
- `A` 广播成 `[B,G,T]` 时维度错位（例如 `A[:, None]` 变成 `[B,1,G]`）。
- 把 masked token 计入分母；或 KL 项没有 mask。
- 把 k3 说成 `KL(ref ‖ new)`；或把 `delta` 写成 `new − ref`（符号反了）。
- 忘记 `kl_coef` 或把它加到错误的位置（有的实现把 KL 放进每个 token 的 surrogate 里）；先把公式写清楚。
- 把 `old_logp` / `ref_logp` / `rewards` 留在计算图里；或对它们做了不必要的 `exp` 造成数值问题。
- 以为 GRPO 只是“PPO 去掉 value model”：advantage 的来源、组归一化、KL 约定都会改变目标。
- 把某个库的实现（如不同的 clip-higher、dynamic sampling、token-level vs sequence-level loss）当作唯一标准答案。

**追问**

- *GRPO 与 PPO 的关键差别？* 同一 prompt 采样一组 completion，用组内相对 reward 作为 advantage，通常省掉独立的 value model；但具体算法仍有多种变体。
- *为什么组内标准化？* 只比较同一 prompt 下的相对质量，减少 reward 尺度对更新的影响；G=1 时没有相对比较。
- *KL 系数起什么作用？* 控制策略偏离 reference 的惩罚；0 表示不约束，越大越保守；与 clip 一起稳定训练。
- *为什么用 k3 而不是直接算 KL？* 我们只有采样 token 的 log-prob，没有整个分布；k3 是无偏（在采样分布下）且非负的近似，计算便宜。
- *reward 怎么设计？* 任务相关（规则、模型打分、人工偏好等）；要防 reward hacking、长度偏差、组内全部同分的退化；记录 reward 版本与评测口径。
- *G 选多大？* 计算与方差 / 信号质量的权衡；G 越大组内统计更稳但更贵；需要消融。

---

## 12 · 手写 LayerNorm 与 Pre-Norm MLP Residual Block

**题意**：实现 `layer_norm(x, weight, bias, eps=1e-5)` 与 `MLPResidualBlock(d_model, hidden_dim)`：输入 `x [..., d_model]`（至少 2 维，如 `[B,T,D]`），输出

```text
y = x + fc2(GELU(fc1(LayerNorm(x))))
```

其中 LayerNorm 沿最后一维、使用总体方差与可学习 affine；`fc1: D → H`，`fc2: H → D`；残差要求两边同形。

**接口约束**

- `layer_norm`：`x` 浮点、最后一维非空；`weight`/`bias` 形状 `[D]`；`eps > 0`；不调用 `F.layer_norm` 或 `nn.LayerNorm`；返回同形。
- `MLPResidualBlock`：`d_model > 0`、`hidden_dim > 0`；`x.ndim >= 2` 且 `x.shape[-1] == d_model`；返回同形。
- 残差是 `x + update`；`update` 必须投回 `d_model`；GELU 位于两层 Linear 之间。
- 参数：`weight`、`bias` 是 `nn.Parameter`；`fc1`、`fc2` 是 `nn.Linear`。

**思路**

1. 沿最后一维求均值 `mean`，再求 `var = mean((x - mean)^2)`（除以 `D` 的总体方差，不是 `D-1`）；`normalized = (x - mean) / sqrt(var + eps)`；乘 `weight` 加 `bias`。
2. `fc1` 把 `D` 扩到 `hidden_dim`，GELU 逐元素非线性，`fc2` 投回 `D`。
3. 最后 `return x + update`；若 `fc2` 的权重和 bias 置 0，输出应精确等于 `x`（恒等路径的 sanity test）。

**参考实现**（依赖：PyTorch；省略公共 import）

```python
def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    """LayerNorm over the last dimension with population variance + affine.

    ``weight`` and ``bias`` are [D] and broadcast over all leading axes. Each
    token/row is normalised independently, so batch composition does not
    affect the result (unlike BatchNorm).
    """
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("x must have a non-empty last dimension")
    if not x.is_floating_point():
        raise TypeError("x must be floating point")
    if weight.shape != (x.shape[-1],) or bias.shape != (x.shape[-1],):
        raise ValueError("weight and bias must have shape [x.shape[-1]]")
    if eps <= 0:
        raise ValueError("eps must be positive")
    mean = x.mean(dim=-1, keepdim=True)                                  # [..., 1]
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)                   # [..., 1]
    return (x - mean) / torch.sqrt(var + eps) * weight + bias

class MLPResidualBlock(nn.Module):
    """Pre-norm residual block: y = x + fc2(GELU(fc1(LayerNorm(x))))."""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError("d_model and hidden_dim must be positive")
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [..., d_model] with at least one batch dimension")
        normalized = layer_norm(x, self.weight, self.bias)              # [..., D]
        hidden = F.gelu(self.fc1(normalized))                            # [..., H]
        return x + self.fc2(hidden)
```

**关键 shape、梯度与边界**

```text
x [B,T,D] → LayerNorm (mean/var over D, keepdim) → [B,T,D]
          → fc1 → [B,T,H] → GELU → [B,T,H] → fc2 → [B,T,D]
          → x + update → [B,T,D]
```

- **LayerNorm 的轴**：沿最后一个 feature 轴，对每个 token / 样本独立；不是 BatchNorm 那样跨 batch 统计。`mean/var` 用 `keepdim=True` 得到 `[...,1]` 再广播。
- **方差分母**：LayerNorm 用总体方差（除以 `D`）。用 `unbiased` 样本方差会与 `F.layer_norm` 不一致。
- **eps 的位置**：在 `sqrt` 里面（`sqrt(var + eps)`），不是外面；`eps > 0` 防止方差为 0 时除零。
- **梯度**：residual 提供恒等路径 `∂y/∂x = I + ∂update/∂x`；所有参数与 `x` 都应有有限梯度。`fc2 = 0` 时 `y = x`，`x.grad` 为全 1（在 loss = y.sum() 下）。
- **非线性**：没有 GELU 时两个 Linear 仍等价于一个线性变换，残差块表达能力不足。
- **残差形状**：`x` 与 `fc2` 输出必须同形；隐藏宽度 `H` 只出现在中间，不能把 `x` 与 `[B,T,H]` 相加。
- **训练/推理**：本 block 没有 dropout；若加 dropout，放在残差相加前，并确认 `eval()` 行为。`LayerNorm` 对 batch 组成不敏感，`eval()` 与否结果一致。

**常见错**

- 用 `D-1` 的样本方差；或沿 batch 轴 / token 轴做归一化（那是 BatchNorm / 其他东西）。
- `eps` 加在 `sqrt` 外面；或直接用 `torch.var` 的默认 `unbiased=True`。
- 忘记 `keepdim`；`weight/bias` 广播错轴；把 `weight` 当标量。
- 没有 affine；或把 affine 放在归一化前。
- `fc2` 输出宽度不是 `d_model`，`x + update` 形状不匹配；隐藏宽度 `H` 直接和 `x` 相加。
- 去掉 GELU；或把 GELU 放在 `fc2` 后面；或把 residual 写成 `Norm(x + sublayer(x))`（post-norm）却不说明。
- 对 `x` 做原地修改；或忘了 residual 导致深层梯度退化。
- 把 LayerNorm 与 BatchNorm 的“依赖 batch”性质混为一谈。

**追问**

- *Pre-norm 与 post-norm 的区别？* 本实现是 pre-norm（先 Norm 再子层，再加 residual）；post-norm 是 `Norm(x + sublayer(x))`。两者训练动态不同，不能把一种说成唯一正确。
- *为什么残差？* 保留恒等路径，缓解深层梯度消失，让子层学习增量。
- *LayerNorm 与 RMSNorm 的差别？* RMSNorm 不减均值，只按均方根缩放；更省计算，常用于 LLM。
- *GELU 与 ReLU/SiLU 的差别？* 都是逐元素非线性；GELU 平滑、在 0 附近不是硬截断；选择常取决于模型与经验，不是数学必需。
- *参数量 / FLOPs 怎么算？* 本 block 参数约 `D + D·H + H + H·D + D`；主要 FLOPs 来自两个 Linear，约 `2·B·T·D·H` 量级（乘加各算一次时翻倍）。
- *为什么 Transformer 用 LayerNorm 而不是 BatchNorm？* 序列长度可变、batch 统计随 batch 组成变化；LayerNorm 对每个 token 独立，训练/推理一致。

---

## 附录 A · 常见变形与加练（按需自写）

这些不是新的核心题，而是面试官在你的实现上最容易追加的改动。先口述“改哪几个不变量”，再动手。

1. **InfoNCE（从 §02 的 CE 长出）**：对 `z1, z2 [B,D]` 按行 L2 normalize；`logits = z1 @ z2.T / τ`；`targets = arange(B)`；`loss = 0.5 * (CE(logits, targets) + CE(logits.T, targets))`。注意温度、正样本在对角线、batch 内负样本；`τ` 太小会尖。
2. **Sliding-window attention**：在 causal mask 上再与 `(q_pos − k_pos) < window` 取交集；dense 版仍会算 `[L,S]` 全量，真实省算力需要稀疏 kernel。它改变连接图，而 FlashAttention 不改变连接图。
3. **Block-sparse attention**：把 token 分块，按 `(query_block, key_block)` 列表构造 allowed mask；可与 causal 取交集；越界 block 要报错；dense 验证 mask 不等于 kernel 真的省了 FLOPs。
4. **Blockwise / online softmax**：把 K/V 分块，逐块维护每行的 `running_max`、`running_sum`、`running_out`；新块到来时用新最大值缩放旧累积量。数学上仍是 exact attention，浮点顺序略有差异；Python 循环不是 fused kernel。它和 block-sparse 是两个正交维度。
5. **RoPE**：把 Q/K 的成对维度视为二维旋转，位置 `p` 用角度 `p·θ`；Q/K 同转后内积携带相对位置；不要转 V；长上下文外推时有频率缩放问题。
6. **一个训练 step 的顺序**：`model.train()` → `optimizer.zero_grad(set_to_none=True)` → forward → loss → `isfinite` 检查 → `backward()` → 梯度裁剪 → `optimizer.step()`；推理用 `model.eval()` + `torch.no_grad()`。`eval()` 和 `no_grad()` 是两件事。
7. **KV cache 显存估算**：每层约 `2·B·Hkv·S·D·bytes`（K 与 V）；GQA 把 `Hq` 换成 `Hkv`；再乘层数。把“计算量”和“缓存带宽/显存”分开讨论。

## 附录 B · 必测断言索引（对应 reference/test_torch_drills.py）

- **01**：与 `torch.softmax` 对齐；大 logits 有限；masked 行归一化与全屏蔽行；梯度与 `torch.softmax` 对齐；非法 shape/dtype。
- **02**：与 `F.cross_entropy` 的 loss 和梯度对齐；三种 reduction；`ignore_index` 与有效子集一致且被忽略行梯度为 0；全 ignore 为 0；shift invariance；越界与类型错误。
- **03**：与手写公式对齐；reduction；全无效为 0；方向性；Q/P 梯度公式；非法 mask/shape。
- **04**：`attention_core` 与显式 `softmax(QKᵀ/√D)V` 对齐；`L≠S`、`Dv≠D`；mask 与全屏蔽行；梯度有限；MHA 形状/梯度/因果性/错误输入。
- **05**：causal 下三角、past decode、chunk mask；padding 组合；修改 padded token 不影响有效 query；全屏蔽 core 行输出 0。
- **06**：`L=3,S=7,Dv≠D` 输出形状与梯度；memory padding 不影响输出；错误输入。
- **07**：`expand_kv_heads` 的映射顺序；与显式 `repeat_interleave` 对齐；`Hkv=Hq` 等价 MHA；模块形状/梯度/非法 head 数。
- **08**：prefill 与逐 token decode 一致；chunk decode 一致；与带 causal mask 的 MHA 一致；非法 cache 形状。
- **09**：正负 advantage 的四种分支与数值；有效 token 平均；分支梯度（clip 时为 0，未 clip 时为 `−A·r`）；非法输入。
- **10**：`sequence_logprob` 的 mask/梯度；policy=reference 时 loss=`log 2`；chosen 更优时 loss 下降；mask 位置不影响 loss 且梯度为 0；非法输入。
- **11**：均衡组 / G=1；k3 的方向（0.5108 vs 0.3681）；组内 advantage 的 policy 梯度；已知 policy 值；masked token 不影响结果；非法输入。
- **12**：手写 LayerNorm 与 `F.layer_norm` 对齐；逐 token 独立性；残差 identity（`fc2=0` → `y=x`）；梯度有限；非法输入。

在装有 PyTorch 的环境运行：

```bash
python reference/test_torch_drills.py -v
```

如果任何断言失败，先检查 PyTorch 版本与 `assert_close` 容差，再检查实现；不要为了让测试通过而放宽到失去意义。数据题的 40 个断言可在当前环境直接运行，见 [DATA_TASKS.md](DATA_TASKS.md)。
