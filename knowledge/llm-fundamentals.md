# LLM 基础：Transformer、注意力、位置编码、MoE 与推理

> **适用**：AI/ML 社招中的 LLM 基础、模型架构、推理优化、多模态基础问答。
> **读法**：每节按“直觉 → 机制 → 公式/例子 → 追问与坑 → 边界”组织。遮住正文，用“画图 + 60 秒口述 + 自测题”检验，而不是只读。
> **事实边界**：只引用公开论文与官方文档；模型代际的 token rate、上下文长度、参数量等数字只作为公开报告里的例子，不是通用常数；框架字段名、默认值和实现细节随版本变化，以锁定版本为准。
> **配套**：[后训练与 RL](./posttraining-rl.md)、[系统设计](./system-design.md)、[跨主题题库](./interview-qa.md)、[语音与音频](./speech-and-audio.md)、[知识包首页](./README.md)。

## 0. 一张总图与答题模板

一个 decoder-only 语言模型做的是自回归条件建模：

$$
p_\theta(y \mid x)=\prod_{t=1}^{T}p_\theta(y_t \mid x, y_{<t})
$$

训练时最小化 next-token 交叉熵；推理时按这个分布采样或取 argmax。整条链路可以拆成四个问题：

| 环节 | 在做什么 | 典型技术 | 主要成本 |
|---|---|---|---|
| 表示 | 文本/图像/音频变成 token，并注入顺序信息 | tokenizer、embedding、RoPE 等位置编码 | 词表、序列长度 |
| 混合 | token 之间交换信息 | self-attention、causal mask、GQA、滑动窗口 | prefill 的 $O(T^2)$ 计算、KV cache |
| 变换 | 逐 token 做非线性计算 | FFN、SwiGLU、MoE、归一化、残差 | 参数显存、每 token FLOPs |
| 服务 | 把训练好的权重变成低延迟、低成本推理 | prefill/decode、batching、PagedAttention、量化、投机解码 | 显存带宽、GPU 时长、首包延迟 |

**30 秒总述模板**：

> 现代 LLM 是堆叠的 decoder-only Transformer：每层先做因果 self-attention 混合上下文，再过 FFN 做逐 token 变换，残差和归一化保证深层可训练；位置由 RoPE 一类编码注入。训练是 next-token 交叉熵，推理分 prefill 和 decode：前者并行处理输入、偏计算，后者逐 token 生成、偏显存带宽，靠 KV cache、continuous batching、PagedAttention 等降低延迟和碎片。具体选 GQA 还是 MHA、dense 还是 MoE，都是在质量、显存、带宽和工程复杂度之间取舍。

**回答架构题的顺序**：先说输入输出和 shape → 画数据流 → 给公式或一个数字例子 → 说成本与权衡 → 补失败模式与边界。面试官追问“为什么”时，尽量回到三个第一性原理：**信息如何混合、梯度如何传播、时间和显存花在哪里**。

---

## 1. Tokenizer 与 embedding

### 1.1 直觉

模型不直接读字符，而是读词表里的整数 ID。BPE、WordPiece、SentencePiece/Unigram 等子词方法在“词表大小”和“序列长度”之间折中：常见词是一个 token，生僻词拆成若干子词，byte-level BPE 还能覆盖任意字节序列。Token 既不是字符也不是词，所以“字数”和“token 数”不能直接换算；中文、代码、数字、低资源语言的 token 密度差异很大。

### 1.2 机制

1. 文本先归一化、按规则切分，再按学到的合并规则或概率模型切成 token，映射为 ID。
2. ID 查 embedding 表得到 $x_t \in \mathbb{R}^{d}$；通常还会加上位置信息（见第 4 节）。
3. 输出端是 LM head：把最后一层 hidden state 投影到词表 logits，再 softmax 得到下一个 token 的分布。
4. 输入 embedding 与输出 LM head 可以共享权重（weight tying），以减少参数并常带来正则效果；很多大模型不共享，以换取更大容量。具体要看模型配置。

一个最小例子：logits 为 `[2.0, 1.0, 0.1]`，则 softmax 约为 `[0.66, 0.24, 0.10]`。温度 $T$ 把 logits 除以 $T$：$T<1$ 更尖、更确定；$T>1$ 更平、更多样。top-k / top-p 是在采样前截断候选集合，再重归一化；贪心解码等价于每步取 argmax。

### 1.3 常见追问与坑

- **词表越大越好吗？** 大词表缩短序列，但增大 embedding/LM head 参数和 softmax 成本，也让低频 token 学得更少；小词表则序列变长、attention 更贵。是取舍。
- **为什么 tokenizer 不匹配很致命？** 两个模型 tokenizer 不同时，token 级 log-prob、KL、蒸馏和 logit 对齐都没有一一对应关系；跨 tokenizer 的蒸馏需要重映射、序列级目标或文本级替代。不能把两个模型的 token id 直接比较。
- **数字和代码为什么容易出问题？** 切分方式可能把数字拆得零碎，影响算术与格式；工程上常做数字规范化、专门分词或工具计算，而不是假设 tokenizer 自动懂数。
- **embedding 维度和词表大小怎么估参数？** embedding 约 $V \times d$，若 LM head 不共享再加 $V \times d$。例如 $V=32000$、$d=4096$，一项约 131M 参数。

---

## 2. Transformer block：残差、归一化与 FFN

### 2.1 直觉

Attention 负责“从上下文取信息”，FFN 负责“对每个位置做非线性加工”，残差和归一化负责让几十层网络能稳定训练。LLM 的绝大部分参数通常都在 FFN（以及 attention 的投影矩阵）里，而不是 attention 的 softmax 本身。

### 2.2 机制

一个 pre-norm decoder block 可写成：

$$
\begin{aligned}
h &= x + \operatorname{Attn}(\operatorname{Norm}(x)) \\
y &= h + \operatorname{FFN}(\operatorname{Norm}(h))
\end{aligned}
$$

- **Pre-norm vs post-norm**：pre-norm 把归一化放在子层之前，残差主干保持恒等路径，深层训练通常更稳；post-norm 更接近原始 Transformer，但往往需要更细的 warmup/初始化。没有“pre-norm 一定更好”的定理，但它是现代大模型的主流选择。
- **LayerNorm vs RMSNorm**：LayerNorm 减均值、除标准差，再乘可学习 $\gamma$、加 $\beta$；RMSNorm 不减均值，只除以均方根 $\sqrt{\operatorname{mean}(x^2)+\epsilon}$，通常没有 bias。RMSNorm 更省计算，广泛用于现代 LLM。两者都在特征维上做归一化，不是 BatchNorm 的跨样本统计。
- **FFN**：常见形式 $W_2\,\sigma(W_1 x)$；SwiGLU 形式为 $W_{down}(\operatorname{SiLU}(W_{gate}x)\odot W_{up}x)$。SwiGLU 多一个门控矩阵，隐藏维常取约 $\frac{8}{3}d$ 或 $4d$，需按模型配置算参数。
- **残差**：给梯度提供恒等路径，缓解深层网络的优化困难；也让“某层做小幅修正”成为可能。这是直觉，不意味着残差完全消除梯度消失/爆炸。

**参数估算例子**：设 $d=4096$、$L=32$、MHA（32 个 Q head、32 个 KV head、$d_h=128$）、FFN 隐藏维 $d_{ff}=11008$、SwiGLU、词表 32000。

- 每层 attention：$4d^2 = 4 \times 4096^2 \approx 67.1\text{M}$。
- 每层 SwiGLU：$3 \times d \times d_{ff} = 3 \times 4096 \times 11008 \approx 135.3\text{M}$。
- 每层约 202.4M，32 层约 6.48B；加 embedding 约 0.131B，若 LM head 不共享再加 0.131B，总计约 **6.74B**，和常见的“7B 级”配置吻合。
- 粗略记忆：**dense + MHA + 4× FFN 约每层 $12d^2$ 参数**；GQA 的 K/V 投影更小，SwiGLU 的 FFN 系数不同，但数量级不变。

### 2.3 常见追问与坑

- **为什么 attention 之外还要 FFN？** Attention 是上下文信息的加权汇总，本质是线性混合（加上 softmax 权重）；FFN 提供逐位置的非线性变换和大量参数容量。两者分工不同。
- **为什么现在多用 RMSNorm？** 少一次减均值和 bias 计算，数值行为也够用；但“效果一定更好”需要看模型与训练配方。
- **残差、归一化、学习率、初始化要一起看。** 面试里把训练不稳定只归因于某一个组件，通常不够。
- **参数量 ≠ 显存。** 训练显存还包括梯度、Adam 一/二阶动量、激活和临时 buffer；推理显存还包括 KV cache。7B 模型 fp16 权重约 14 GB，但训练远不止 14 GB。

---

## 3. Attention 全解

### 3.1 直觉

Attention 像一次“带权检索”：当前 token 发出 query，和上下文中每个 token 的 key 算相似度，softmax 成权重后加权汇总 value。因为 query 来自当前位置、key/value 来自历史，模型可以在生成下一个 token 时按需回看前文。

### 3.2 公式与 shape

单头：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$$
\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

- $X\in\mathbb{R}^{T\times d}$，$Q,K,V\in\mathbb{R}^{T\times d_k}$（实际实现里 $W$ 的 shape 会随 head 拆分）。
- $M$ 是 mask：causal mask 把未来位置置为 $-\infty$；padding mask 把无效 token 置为 $-\infty$。mask 的布尔方向（True 表示保留还是屏蔽）是实现中最常见的 bug 之一。
- 多头：把 $d$ 拆成 $h$ 个 $d_h=d/h$ 的子空间，各自做 attention，再拼回并过输出投影 $W_O$。多头不是简单重复计算，而是让不同头学习不同的关系模式；参数总量与单头 $d$ 维相近。

### 3.3 为什么除以 $\sqrt{d_k}$

若 $q_i,k_i$ 各维近似独立、均值 0、方差 1，则点积 $q\cdot k=\sum_{i=1}^{d_k}q_i k_i$ 的方差约为 $d_k$，标准差约为 $\sqrt{d_k}$。$d_k=64$ 时 logits 的典型幅度约 8，softmax 很容易饱和：最大项接近 1，其余接近 0，梯度变小。除以 $\sqrt{d_k}$ 把方差拉回 1 附近，让 softmax 工作在更健康的区间。这个论证依赖独立性假设，但给出了可解释的尺度直觉。

### 3.4 MHA、GQA、MQA

| 结构 | Q heads | KV heads | KV cache 相对量 | 质量与代价 |
|---|---:|---:|---:|---|
| MHA | $H$ | $H$ | 1× | 表达力充足，cache/带宽最大 |
| GQA | $H$ | $G$（$1<G<H$，$H$ 能被 $G$ 整除） | $G/H$ | 质量与带宽的折中；常从 MHA checkpoint 上“uptrain”得到 |
| MQA | $H$ | 1 | $1/H$ | cache 最小、decode 带宽最省，质量可能下降 |

GQA 中多个 Q head 共享同一组 K/V；实现时把 K/V 沿 head 维复制（如 `repeat_interleave`）到 Q head 数，再走同样的 attention。注意 `repeat_interleave` 的分组顺序和 `repeat` 不同。GQA 节省的是 **KV cache 容量和 decode 阶段的 KV 读取带宽**，不改变 prefill 中 $QK^\top$ 的 $O(T^2)$ 计算量。

### 3.5 KV cache：公式、例子与边界

自回归 decode 时，历史 token 的 K/V 不变，因此可以缓存。**整模型、每条序列、每个历史 token** 的 cache 元素数约为：

$$
\text{KV bytes}=2 \times L \times T \times H_{kv}\times d_h \times b
$$

其中 2 是 K 和 V，$L$ 是层数，$T$ 是已缓存 token 数，$H_{kv}$ 是 KV head 数，$d_h$ 是每头维度，$b$ 是每个元素的字节数。

**例子**：$L=32$、$T=4096$、$H_{kv}=8$、$d_h=128$、fp16（$b=2$）：

- 每 token：$2\times32\times8\times128\times2=131072$ B $=128$ KiB。
- 单条 4096 token 序列：$4096\times128$ KiB $=512$ MiB。
- 若用 MHA（$H_{kv}=32$），同一配置是 2 GiB；GQA 降到 512 MiB。
- 32 条这样的序列同时驻留，仅 KV 就 16 GiB；还没算权重、激活、碎片和临时 buffer。

**常见追问**：

- **为什么不缓存 Q？** Q 只在当前步使用，历史步的 Q 不再需要；K/V 会被未来所有步读取。缓存 Q 没有收益。
- **KV cache 为什么是长上下文服务的主要瓶颈之一？** 它随 $L\times T\times H_{kv}$ 线性增长，且每步都要读取；并发一高就撞显存和带宽。手段包括 GQA/MQA、KV 量化、滑动窗口/稀疏化、分页管理、前缀复用、卸载到 CPU、以及 MLA 一类低秩压缩。
- **PagedAttention 解决什么？** 把 KV cache 切成固定大小的 block，用类似虚拟内存页表的方式管理，减少为最大长度预留导致的内部碎片和分配外部碎片，并支持前缀共享/写时复制。它主要优化显存利用和调度，不改变 attention 的数学。
- **Prefix caching 的 key 要包含什么？** 模型版本、tokenizer、chat template、system prompt/前缀内容，最好还包括 LoRA/adapter、位置偏移等；否则会串版本、串租户或错位。命中后要注意 RoPE 位置偏移是否正确。
- **为什么 decode 偏带宽、prefill 偏计算？** decode 每步要把权重和 KV 从显存读一遍，计算量相对小；prefill 一次处理很多 token，矩阵乘的算术强度高。批量增大时 decode 也可能变成计算受限，不能一概而论。

### 3.6 FlashAttention 与高效 attention

标准实现常显式物化 $T\times T$ 的 attention 矩阵，显存 $O(T^2)$，且反复读写 HBM。FlashAttention 通过分块（tiling）、在线 softmax 和重计算，把注意力计算融合进 SRAM，避免完整矩阵落盘，显存降到 $O(T)$ 级别（前向），并显著减少 HBM 访问；它是**精确 attention**，不是近似。FlashAttention-2 进一步改进并行划分和工作分配。需要区分“数学等价、IO 更省”和“稀疏/近似 attention”这两类优化。

### 3.7 常见追问与坑

- **$QK^\top$ 的复杂度？** 单层 $O(T^2 d)$ 时间；朴素实现 $O(T^2)$ 显存。FFN 是 $O(T d d_{ff})$。长序列时 attention 的二次项会主导。
- **Causal mask 会让计算少一半吗？** 理论上只算下三角，但朴素 GPU kernel 仍常按完整矩阵算再 mask；FlashAttention 等实现会利用因果结构跳过上三角块。面试时说“数学上约一半有效，工程上取决于 kernel”。
- **Attention 是“可解释”的吗？** 权重高只说明该位置的 V 被加权，不能直接当作因果解释或事实依据；attention map 不是解释的充分证据。
- **多头的头数越多越好吗？** 在总维度固定时，头太多会让每头维度太小；头数、$d_h$、模型宽度要一起调。GQA 减少的是 KV 头，不是 Q 头。
- **Attention 能替代位置编码吗？** 不能。没有位置信息时，self-attention 对输入顺序是置换等变的；causal mask 只限制可见性，不告诉模型“隔了多远”。位置编码见下一节。

---

## 4. 位置编码：从绝对位置到 RoPE 与多模态坐标

### 4.1 直觉

Self-attention 本身不知道 token 的先后与距离。位置编码要回答两件事：**顺序**（谁在前）和**距离**（隔多远）；在长上下文里还要面对**外推**（训练短、推理长）。

### 4.2 主要方案

| 方案 | 做法 | 优点 | 局限 |
|---|---|---|---|
| 正弦/余弦绝对位置 | 用不同频率的 sin/cos 加到 embedding | 无需学习、可外推公式 | 实际外推常不理想 |
| 可学习绝对位置 | 每个位置一个 embedding | 简单 | 超出训练长度没有定义；位置数受限于最大长度 |
| 相对位置偏置 | 在 attention score 上加与距离有关的 bias（如 T5 bias） | 更直接表达相对距离 | 实现与长度外推仍需设计 |
| ALiBi | 不往 embedding 加位置，而是按距离对 attention logits 加线性惩罚 | 简单、外推较好 | 是归纳偏置，不保证所有任务最优 |
| RoPE | 对 Q/K 的二维子空间按位置旋转 | 内积自然包含相对位置；易接入现有 attention | 超出训练长度仍会退化，需要位置插值/缩放等方法 |

**RoPE 的直觉**：把每对维度看成二维向量，按位置 $m$ 旋转角度 $m\theta_i$。旋转后的 query 与 key 做内积时，结果只依赖相对位移 $m-n$（再叠加内容相似度）。频率 $\theta_i$ 随维度变化，低维负责高频/局部，高维负责低频/长程。RoPE 只作用于 Q/K，不作用于 V；它让 attention score 含相对位置，但**不等于**模型自动获得无限长度外推能力。

**长上下文扩展**：位置插值（Position Interpolation）把超出训练长度的位置压缩回原范围；YaRN 等方法按频率调整插值/缩放；此外还有继续训练更长序列、调整 RoPE base、滑动窗口、稀疏/线性层混合等。它们各有代价：压缩位置可能损失短距离分辨率，继续训练成本高，滑动窗口会丢远距离精确检索。**“支持 128K/1M 上下文”只说明最大输入长度；“能不能用好”要看有效上下文评测**：不同深度检索、多跳、聚合、时间定位等。RULER 等工作表明，很多模型在简单 needle 测试上接近满分，但在更长、更复杂的任务上明显退化；“Lost in the Middle”也显示相关信息位于长上下文中部时性能下降。评估时应同时报告最大长度、有效长度和任务难度。

### 4.3 多模态位置编码

视觉和音视频不能只用一个扁平序号，至少有三个坐标问题：

- **空间**：图像有高、宽；patch 的二维位置。
- **时间**：视频帧、音频帧有真实时间；不同 FPS/帧率要落在同一时间坐标上。
- **跨模态**：同一时刻的画面和声音如何对齐。

公开报告中的代表性做法：

- **MRoPE**（Qwen2-VL 报告）：把 RoPE 的通道维度分成 temporal、height、width 三组位置 ID；文本的三个轴可共享同一个位置 ID。这样同一套 attention 能同时编码时间、空间与文本顺序。
- **TM-RoPE**（Qwen2.5-Omni 报告）：让 temporal position ID 对应真实时间（而非简单 token 序号），从而对齐不同采样率的音视频流。
- **显式文本时间戳**：把时间写成文本标记，让 LLM 能直接读写时间、做时间定位；代价是增加 token 并依赖时间戳格式/精度。

**边界**：位置编码解决“何时/何处”，不自动解决“语义对齐”。跨模态仍需要成对数据、对齐目标和后训练监督；位置 ID 设计得再巧，也替代不了数据与评测。具体模型的 MRoPE 维度划分、时间戳格式等细节以其技术报告为准。

### 4.4 常见追问与坑

- **RoPE 为什么是“相对”的？** 按 RoFormer 的旋转约定，$R_m^\top R_n=R_{n-m}$，所以旋转后的 $q_m^\top k_n$ 只通过相对位移 $n-m$ 依赖位置。它是把相对位置编码进内积，但绝对位置仍通过旋转实现。
- **RoPE 有可学习参数吗？** 原始 RoPE 没有可学习位置参数，只有频率（base 等）配置；一些扩展方法会加可学习缩放/温度。
- **为什么长上下文不能只把位置上限调大？** 训练分布没见过的位置、频率分配、attention 的数值尺度和数据长度都会影响；需要继续训练或合适的外推方法，并用长上下文任务验证。
- **ALiBi 和 RoPE 怎么选？** 两者都引入相对位置偏置，但机制不同（加 bias vs 旋转）；没有跨任务统一赢家，且大模型主流选择还受生态、训练配方和长度扩展工具影响。

---

## 5. 长上下文、稀疏化与混合架构

### 5.1 直觉

长上下文的核心矛盾：**全 attention 能精确回看任意历史，但 prefill 计算随 $T^2$、KV cache 随 $T$ 增长**。所有长上下文方案都是在“精确检索能力、计算/状态成本、可训练性”之间做取舍，没有免费的午餐。

### 5.2 四条常见路线

1. **局部/滑动窗口 attention**：每个 token 只看最近 $W$ 个 token，再间隔插入全局层或特殊全局 token。成本从 $O(T^2)$ 降到约 $O(TW)$，但窗口外的信息只能靠全局层、记忆或检索。Longformer 是局部窗口 + 任务驱动全局注意力的代表；Mistral 7B 报告使用了滑动窗口注意力。
2. **Attention sink / StreamingLLM**：保留开头若干 token 的 KV 作为“注意力汇”，再配合最近的窗口，可在不微调的情况下做很长流式生成。它利用了初始 token 常吸收大量 attention 的现象；但这不等于模型能精确回忆窗口外的任意细节，适合流式语言建模，不应当作完整长文档理解方案。
3. **线性注意力 / 状态空间模型 / 递归层**：把历史压进固定大小状态，每步更新；Mamba 是选择性状态空间模型的代表；Gated DeltaNet 用门控与 delta rule 改进线性注意力的记忆更新。单步和显存开销不随上下文线性增长，适合长流式输入；代价是“固定状态会遗忘”，精确回看久远细节通常弱于全 attention。注意“线性”指序列长度方向的复杂度，不表示质量线性或无需训练。
4. **混合架构**：多数层用局部/线性/递归机制，间隔插入全 attention 层，恢复精确检索能力；或把滑动窗口与全局层交替。公开的 Gated DeltaNet 论文也报告了与滑动窗口/Mamba2 混合的变体。混合比例、层位置、窗口大小都是消融变量，不是定论。

### 5.3 怎么评估“真的用上了长上下文”

- **最大上下文长度**（能输入多长）≠ **有效上下文长度**（能稳定利用多长）。
- 用不同深度/位置的检索、多跳、聚合、时间定位、干扰项、需要跨段整合的任务，而不只是“大海捞针”。
- 比较 oracle（只给相关片段）与全上下文，看信息是“没找到”还是“找到了但没用对”。
- 对长对话/长音频，额外看时间定位、说话人/事件顺序和跨段一致性；对 RAG，看召回位置与上下文组织。
- 报告延迟、显存和成本随长度的变化；长上下文往往在 p95 上最先暴露问题。

### 5.4 常见追问与坑

- **用了 RoPE 或支持 1M 上下文，就能无限长吗？** 不能。位置外推、训练长度、attention 的数值尺度、KV 显存、数据分布和有效检索能力都会限制。
- **滑动窗口一定比全 attention 差吗？** 取决于任务：局部任务、流式生成可能几乎无损，精确长程检索会掉；全局层/检索/记忆可以部分补偿。
- **线性注意力能替代 attention 吗？** 在长流式、低状态成本场景有价值；精确检索、复制、长程依赖仍有挑战。混合架构是当前常见的折中方向，但具体模型要以论文和消融为准。
- **长上下文和 RAG 是对立的吗？** 不是。RAG 决定“给什么证据”，长上下文决定“一次能放多少证据”；二者都受位置偏差、噪声和有效利用率影响。

---

## 6. MoE：稀疏专家模型

### 6.1 直觉

Dense 模型每个 token 都过同一套 FFN。MoE 把 FFN 换成多个“专家”，router 为每个 token 选 top-k 个专家计算。这样**总参数量可以很大，但每个 token 的激活计算量只按 top-k 增长**。它扩的是 FFN 容量，不是 attention 的上下文长度或 KV cache。

### 6.2 机制

典型稀疏 MoE 层：

$$
y=\sum_{i\in \operatorname{TopK}(g(x))} p_i\,E_i(x),\qquad
g(x)=\operatorname{softmax}(W_g x)
$$

- Router 输出每个专家的 gate 分数；选 top-k（k 常为 1、2 或更多），用对应权重加权专家输出；有的实现会重新归一化 top-k 权重。
- **总参数 vs 激活参数**：若 FFN 有 $E$ 个专家、每 token 激活 $k$ 个，则 FFN 总参数约为 dense 的 $E$ 倍，但每 token 的 FFN 计算约为 $k$ 倍（忽略 router）。attention 部分通常仍共享。举一个纯示意的例子：某层 dense FFN 1B 参数，改为 16 个专家、top-2，则总参数约 16B、激活约 2B；这不代表整个模型的比例，也不代表质量一定提升。
- **负载均衡**：router 容易把 token 集中到少数专家，造成少数专家过热、其余训练不足。Switch Transformer 使用辅助负载均衡损失；ST-MoE 等使用 router z-loss 稳定训练；DeepSeekMoE 探索更细粒度的专家和共享专家；DeepSeek-V3 报告了无辅助损失的负载均衡策略（用偏置项调节路由）。具体公式与系数以原文为准。
- **Capacity factor / token dropping**：为控制计算和通信，每个专家有容量上限；超出容量的 token 可能被丢弃或改路由（不同实现不同）。容量因子影响训练稳定性与质量。
- **专家并行（EP）**：专家分布在不同设备上，token 需要 all-to-all 路由到专家再返回；通信是主要成本之一，且容易与计算/负载不均互相放大。
- **推理特点**：所有专家参数通常仍需常驻显存（或按需换入），所以总显存大；每 token 计算量小，但 batch 内的 token 路由不均会导致设备负载不均。MoE 的显存效率需要结合总参数、激活参数、EP 配置和 batch 看。

### 6.3 为什么 MoE 与 RL 结合时更敏感

- Router 是离散的 top-k 选择，参数小幅变化可能改变 token 的专家路由，导致同一 token 的 log-prob/ratio 抖动；token-level 的 importance ratio 方差可能变大。这是 GSPO 等序列级方法强调“对 MoE 更稳”的动机之一。
- 负载均衡辅助损失与主任务目标可能冲突；RL 中 reward 变化会进一步影响路由分布。需要监控每层专家负载、丢弃率、路由熵、不同模态/语言的路由差异。
- **不要断言“一个专家对应一种模态/语言”**。路由是数据驱动的，是否出现 specialization 要靠路由统计与消融验证；全局平均均衡也可能掩盖局部不均衡。

### 6.4 常见追问与坑

- **MoE 比 dense 更省吗？** 训练/推理的每 token 激活 FLOPs 可能更低，但总显存、通信、调度、负载均衡和工程复杂度更高；是否划算取决于规模、硬件、batch 和任务。
- **MoE 能降低 attention 的 $O(T^2)$ 吗？** 不能。它替换的是 FFN；长上下文成本还要靠 attention 结构、KV 管理、位置编码等解决。
- **MoE 的 load balancing loss 越大越好吗？** 不是。太强会压制专家专业化、损害质量；太小会负载崩溃。要结合路由熵、专家利用率、dropping 和下游指标调。
- **Dense 还是 MoE？** 小规模/低并发/显存受限时 dense 更简单；追求更大容量、且推理能以较低激活计算摊薄总参数时，MoE 更有吸引力。最终看质量/成本/延迟的 Pareto。

---

## 7. 推理：prefill、decode、KV cache 与服务优化

### 7.1 指标先分清

| 指标 | 含义 | 常见坑 |
|---|---|---|
| TTFT | 请求到首个输出 token 的时间 | 不等于首包音频；包含排队和 prefill |
| TPOT / ITL | 后续每个输出 token 的平均间隔 | 平均值掩盖尾延迟；受 batch 和输出长度影响 |
| 端到端延迟 | 请求到完成（或到首个可播放包） | 流式场景必须定义“完成”的时点 |
| 吞吐 | tokens/s、requests/s | 高吞吐可能靠大 batch 换延迟 |
| goodput | 满足 SLO 的有效吞吐 | 比裸吞吐更接近业务 |
| RTF | 处理时长 / 音频时长 | RTF<1 只说明快于实时，不保证首包低 |

### 7.2 Prefill 与 decode

- **Prefill**：把输入上下文一次或分块送进模型，所有位置可并行计算，生成 KV cache，并得到第一个输出 token 的 logits。长输入时 attention 的 $O(T^2)$ 和 FFN 的 $O(Td^2)$ 都重，通常更偏计算受限；TTFT 主要受它和排队影响。
- **Decode**：每次只生成一个 token，读取全部权重和 KV cache。单步计算量小，但显存访问量大，通常更偏显存带宽受限；TPOT 和吞吐主要受它影响。
- **Chunked prefill**：把长 prefill 切成若干块，与 decode 请求混合调度，避免一个超长 prefill 长时间阻塞其他请求，平滑 TTFT/TPOT 的尾延迟。块大小、调度策略和优先级都是工程取舍；它不改变模型数学，也不是“流式语义理解”本身。
- **Continuous batching**：请求在 batch 中按步动态进出，而不是等整批完成；配合 PagedAttention 管理 KV。它把 decode 的 memory-bound 阶段填满，提升吞吐，但 batch 越大、单流 TPOT 可能越差，需要按 SLO 调。
- **Prefill/decode 分离**：把两类负载放到不同资源池，便于分别扩缩容和优化；代价是 KV 传输和调度复杂度。是否值得取决于负载形态。

### 7.3 显存与 KV 管理

- 权重、KV cache、激活/临时 buffer、通信 buffer、框架开销共同占显存；长上下文和高并发下 KV 往往是大头。
- PagedAttention 用分页管理 KV，减少碎片并支持共享；prefix caching 复用相同前缀的 KV；连续前缀命中的 key 必须包含模型/tokenizer/模板版本。
- KV 量化（如 INT8/FP8/更低比特）能降显存和带宽，但会引入误差，需要按任务验证；不同层/不同头的敏感度可能不同。
- 长对话中，历史 transcript 可以只存文本、按需重算/压缩；不要把所有历史都当作必须常驻的 KV。

### 7.4 投机解码（speculative decoding）

用一个小而快的 draft 模型先猜 $\gamma$ 个 token，大模型一次前向并行打分，再按接受规则保留最长可接受前缀；被拒绝处由目标模型重新采样。在精确实现下，输出分布与目标模型一致（贪心时等价于验证前缀），因此是“用更多并行计算换更少串行步数”。收益取决于 draft 质量、接受率、draft 成本、batch 大小和目标模型/硬件的带宽比；在 batch 很大或 draft 很慢时收益会下降。它和 MoE 的“多 token 预测/MTP”不是同一件事：后者是训练目标/辅助头，前者是推理时的验证策略。

### 7.5 量化与蒸馏

- **权重量化**（W8/W4 等）：主要降权重显存和读取带宽；GPTQ、AWQ 等是常见训练后量化方法，需要校准数据并验证精度。**W8A8** 还量化激活，收益更依赖 kernel 与硬件，SmoothQuant、LLM.int8() 等处理激活 outlier。
- **KV cache 量化**：降低长上下文显存/带宽，但对 attention 精度敏感，需要单独评测。
- **蒸馏**：用大模型教小模型（响应级/分布级/on-policy，见 [posttraining-rl.md](./posttraining-rl.md)），换取更低延迟/成本；必须用独立评测确认能力不退化。
- 量化/蒸馏都不是“免费压缩”：精度、长尾、校准分布、硬件支持都要看。

### 7.6 并行与部署

| 并行方式 | 切什么 | 典型用途 | 主要代价 |
|---|---|---|---|
| 数据并行 DP | 切 batch，复制模型 | 训练吞吐、服务副本 | 显存不降；需要同步梯度/权重 |
| 张量并行 TP | 切层内矩阵乘 | 单机多卡大模型、低延迟推理 | 高频 all-reduce，跨机通信贵 |
| 流水线并行 PP | 切层到不同 stage | 多机大模型训练 | pipeline bubble，调度复杂 |
| 专家并行 EP | 切 MoE 专家 | MoE 训练/推理 | all-to-all 通信、负载均衡 |
| ZeRO/FSDP | 切参数、梯度、优化器状态 | 训练显存优化 | 通信量增加，见后训练文档 |

训练和服务的目标不同：训练看吞吐、显存、稳定性；服务看 TTFT/TPOT、并发、goodput 和成本。不能把训练侧的并行配置直接当成推理配置。

### 7.7 一个数量级估算（假设值，不是实测）

设 7B dense 模型、fp16 权重 14 GB、目标 GPU 有效显存带宽约 2 TB/s、层数 32、KV 头 8、$d_h=128$、上下文 4096：

- **权重读取上限**：batch=1 时每步至少读约 14 GB，$2\text{ TB/s}/14\text{ GB}\approx 143$ token/s。这是理想上界，未计 KV、kernel 开销和延迟。
- **加 KV**：按 3.5 节，4096 上下文 KV 约 512 MiB；每步读取约 14.5 GB，上限约 138 token/s。
- **batch=32**：每步读取约 $14\text{ GB}+32\times512\text{ MiB}\approx 31.2\text{ GB}$，约 64 步/s，即约 $64\times32\approx 2050$ token/s（同样只是带宽上界；大 batch 后可能转为计算受限）。
- **prefill 粗估**：前向矩阵乘 FLOPs 约 $2NT$（$N$ 为参数量，$T$ 为 token 数），7B × 4096 约 57 TFLOP；若有效算力 400 TFLOP/s，约 0.14 s（未计 attention 二次项、通信和调度）。
- 这些数字用于说明“为什么 decode 受带宽、prefill 受算力、batch 能摊薄权重读取”，**不是任何具体硬件的性能承诺**。

### 7.8 常见追问与坑

- **TTFT 低就够了吗？** 不够。长输出看 TPOT/总时长；语音看首包和可播放延迟；实时交互还看打断和尾延迟。
- **batch 越大吞吐越高吗？** 吞吐通常先升后饱和，延迟会变差；超过显存/KV 预算会 OOM 或触发抢占。要在 SLO 下看 goodput。
- **投机解码会改变输出分布吗？** 正确实现的接受/拒绝采样保持目标分布；近似实现或草率截断可能不等价。面试里说清“验证 + 接受规则”比背加速比重要。
- **量化到 4bit 一定不掉点吗？** 不一定。任务、校准集、层敏感性、激活量化都会影响；需要独立评测，尤其长上下文、代码、数学和多语言。
- **为什么训练卡数多不代表推理快？** 训练和推理的瓶颈不同；推理常受内存带宽、KV、调度和 batch 影响。TP 过大可能因通信抵消收益。

---

## 8. 多模态基础：视觉、音频与 Omni

### 8.1 视觉链路

**ViT 的直觉**：把图像切成 $P\times P$ 的 patch，线性投影成 token，加位置编码后送 Transformer。原图 $H\times W$ 的 patch 数约为 $HW/P^2$。分辨率翻倍，patch 数约 4 倍，全 attention 成本可能约 16 倍，所以高分辨率 OCR 与 token 预算天然冲突。

**典型 VLM 结构**：

```text
图像 → ViT / 视觉 encoder → projector / resampler → 视觉 token
文本 → tokenizer ────────────────────────────────→ 与视觉 token 一起进 LLM → 文本
```

- **projector**：把视觉特征映射到 LLM 的 hidden 空间；MLP、Q-Former/重采样器、cross-attention 都是常见设计。CLIP 类对比学习常用来预训练视觉 encoder；LLaVA 等工作用图文指令数据做端到端指令微调。
- **dynamic resolution**：保留原始宽高比，在像素/token 预算内 resize 或切 tile；小字 OCR 需要足够像素，但 token 成本会上升。
- **window attention + 少量全局层**：让大分辨率 ViT 的多数层只做局部 attention，少数层交换全局信息；这是视觉 encoder 内部的成本控制，不要和 LLM 的上下文长度混为一谈。
- **merger / token 压缩**：在 ViT 后把相邻 patch 特征合并（例如 2×2 合并），把 LLM 输入序列降到约 1/4。它能显著降成本，但也可能压掉小字、表格线、密集版面细节，需要与分辨率、encoder 和训练数据共同补偿。
- **多层级特征**：只把 ViT 最后一层给 LLM 可能丢掉局部纹理/多尺度信息；一些工作把多个中间层特征融合后注入 LLM。它改变的是跨层特征融合，不只是“多拼几个 token”。

**OCR/文档理解的瓶颈分层**：

1. **像素层**：分辨率不足、压缩、模糊、倾斜；
2. **视觉编码层**：patch/merger/window 压掉局部细节；
3. **结构与顺序层**：阅读顺序、表格、公式、坐标、跨页；
4. **语言层**：LLM 看见了但解码/知识/指令遵循出错。

所以看到 OCR 错误不要条件反射“加 OCR SFT”：先做分辨率、crop、oracle 文本/结构等对照，定位是“没看见”还是“看见了没答对”。评测要分文本密度、语言、版面、清晰度和分辨率；总平均分可能掩盖小字/表格灾难性退化。

### 8.2 音频链路

音频是带时间轴的连续序列。常见输入是：波形 → 分帧/STFT → log-mel 或可学习前端 → audio encoder → 下采样/projector → 与文本 token 一起进 LLM。输出侧则常走 codec token + decoder/vocoder，或直接生成连续声学特征。

关键区别：

- **输入 audio encoder token** 服务于“理解”：内容、事件、说话人、情绪等；token rate 可以很低（例如 25 Hz、12.5 Hz、6.25 Hz 是公开报告中出现过的设计；一小时分别约 90K、45K、22.5K 个 token）。
- **输出 neural codec token** 服务于“重建可听声音”：内容、音色、韵律、噪声细节都要保留，通常用多码本 RVQ；帧率与码本数决定 token 预算和重建质量。
- 两者不是同一种 token，不能拿输入 6.25 Hz 去推断输出 codec 的码率。更多细节和自测题见 [speech-and-audio.md](./speech-and-audio.md)。

### 8.3 Omni 与语音交互架构

“Omni”通常指一个模型统一处理文本、图像、音频、视频输入，并可能直接生成文本和语音；不同系统的边界不同，面试先问清“输入理解、文本生成、语音输出、实时全双工”各覆盖到哪。

常见设计模式：

- **级联（cascaded）**：ASR → LLM（+RAG/工具）→ TTS。模块可替换、可观测、易审计；但错误和延迟串联，转写会丢副语言信息。
- **原生 speech-to-speech（S2S）**：音频经 encoder/codec 进共享模型，直接生成语音 token 或文本+语音；可保留韵律、情绪、重叠，减少中间文本瓶颈；但训练、调试、安全、评测更难。
- **Thinker–Talker 分离**：Thinker 负责语义/推理/文本或工具输出，Talker 依据文本与多模态条件生成语音 codec（Qwen2.5-Omni 报告是公开例子）；Moshi 则用双流建模用户与模型语音。分离解决“文本低码率/高语义”与“语音高码率/声学细节”的时间尺度冲突，代价是跨模块误差和计算开销。
- **流式**：chunked prefill、增量 encoder、causal codec decoder、可取消的播放 buffer。注意“支持流式”不等于“全双工”；全双工还要处理重叠、打断和何时说。

**边界**：原生 S2S 不一定比级联延迟低——encoder、Talker、codec、调度、网络 buffer 都要算；级联也不一定慢，流式 ASR/TTS 可以很低延迟。要同硬件、同并发、同输入长度比较 TTFA、p95、任务成功率和成本。语音系统的完整指标与样题见 [system-design.md](./system-design.md) 与 [speech-and-audio.md](./speech-and-audio.md)。

### 8.4 多模态训练与评测要点

1. **阶段**：先对齐（常冻结 LLM，只训 encoder/projector）→ 多模态指令 SFT → 偏好/可验证后训练。冻结比例、阶段长度不是唯一配方，要靠消融。
2. **模态干扰**：加图像/音频后文本能力可能退化。常见缓解是保留文本 replay、控制模态采样与学习率、分阶段解冻、KL/蒸馏锚定、按能力做回归；没有“加了多模态自动更强”。
3. **反事实评测**：遮掉/替换关键区域或音轨，交换字幕和画面，构造“文本先验相同但证据相反”的样本，检查模型是否真的用了视觉/音频证据，而不是只靠语言先验。
4. **成对评测**：同一问题分别给原音频、gold transcript、ASR transcript，定位是 encoder、对齐、推理还是生成问题；多模态生成还要分别看内容、声学/视觉质量和交互指标。
5. **不要只看总分**：能力矩阵 × 语言/分辨率/长度/噪声切片；安全、延迟、成本是约束，不是可被平均分抵消的小权重。

---

## 9. 训练目标与 scaling：一页够用的版本

- **预训练目标**：标准 causal LM 的 next-token 交叉熵（见 [posttraining-rl.md](./posttraining-rl.md) 的 SFT 部分；预训练只是数据规模更大、通常不加 instruction mask）。也可加 MTP、MLM、对比学习等辅助目标，但主流 LLM 是自回归。
- **Teacher forcing 与 exposure bias**：训练时前缀来自数据，推理时前缀来自模型自己；错误前缀在训练中分布不同，可能滚雪球。SFT 的局限、on-policy 蒸馏和 RL 的动机都与此相关。
- **Scaling laws**：Kaplan 等发现 loss 随参数、数据、计算呈幂律；Chinchilla 等进一步指出固定计算下模型大小与训练 token 数应大致同比例增长，很多早期大模型训练不足。注意“20 token/参数”是特定拟合与设置下的经验结论，不是所有数据质量、架构和目标下的普适定律；现代大模型常明显超出该比例，用更多数据换更小推理成本。
- **训练计算粗估**：dense Transformer 训练（前向+反向）FLOPs 常近似为 $6ND$（$N$ 参数量，$D$ 训练 token 数），另加 attention 的 $O(L T^2)$ 项；这是数量级估算，不含重计算、通信与低效。可用于 sanity check 硬件预算。
- **显存构成**：参数、梯度、优化器状态（Adam 有 $m,v$）、激活、通信/临时 buffer。混合精度、梯度检查点、ZeRO/FSDP、offload 都是在这几项之间换时间/通信/显存；详见 [posttraining-rl.md](./posttraining-rl.md) 的训练工程部分。
- **数据质量**：去重、质量过滤、领域配比、去污染、语言/长度/难度分布，往往比换一个“更新”的架构更影响最终效果。数据配方要能被消融和复现。

---

## 10. 公式与数量级速查

| 项目 | 公式/数量级 | 备注 |
|---|---|---|
| 自回归概率 | $p(y\mid x)=\prod_t p(y_t\mid x,y_{<t})$ | log 空间求和更稳定 |
| Attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k}+M)V$ | mask 用 $-\infty$ |
| 每层参数（dense MHA，4× FFN） | 约 $12d^2$ | GQA/SwiGLU 需调整 |
| KV cache | $2LH_{kv}Td_h b$ bytes | 2=K,V；不含碎片/临时 buffer |
| 单 token KV（$L=32,H_{kv}=8,d_h=128$,fp16） | 128 KiB | MHA 32 头则 512 KiB |
| 7B fp16 权重 | 约 14 GB | 训练显存远大于此 |
| 训练 FLOPs | 约 $6ND$ | 另有 attention 项 |
| Prefill FLOPs 粗估 | 约 $2NT$ | 前向矩阵乘 |
| 解码带宽上界 | 有效带宽 ÷ 每步读取字节 | 7B/2 TB/s 约 143 token/s（理想） |
| 音频 PCM 码率 | $f_s\times$ bit depth $\times$ channels | 16 kHz/16-bit 单声道=256 kbps |

**三个容易记错的数字**：

1. 7B 的 fp16 权重约 14 GB，不是 7 GB；训练还要梯度/优化器/激活。
2. GQA 省的是 KV cache 和 decode 带宽，不是 attention 的 $O(T^2)$ 计算。
3. 上下文长度是“能输入多长”，不是“能稳定利用多长”；有效上下文要单独评测。

---

## 11. 十个高压快问（遮住答案口述）

1. **为什么 self-attention 要除以 $\sqrt{d_k}$？** 点积方差随维度增长，缩放稳定 logits，避免 softmax 饱和与梯度变小。
2. **MHA、GQA、MQA 的主要差别？** Q head 数相同，KV head 数依次减少；cache/带宽下降，共享增强，质量可能变化；GQA 折中。
3. **KV cache 为什么只存 K/V？** Q 只在当前步用；历史 K/V 会被后续所有步读取。
4. **Prefill 和 decode 的瓶颈分别是什么？** Prefill 长输入偏计算/容量；decode 逐 token 偏显存带宽与调度。大 batch 后 decode 也可能计算受限。
5. **FlashAttention 是近似吗？** 不是，数学精确；通过分块、在线 softmax、重计算减少 HBM 访问，降低显存。
6. **RoPE 为什么能编码相对位置？** 旋转矩阵内积只依赖位置差；但外推仍需训练/缩放方法，且有效长度有限。
7. **MoE 省了什么、没省什么？** 省每 token 的激活 FFN 计算；不省总参数显存、不省 attention 的 $O(T^2)$，还增加 all-to-all 与负载均衡问题。
8. **PagedAttention 解决什么？** KV cache 碎片与共享问题；不改变 attention 数学。
9. **投机解码为什么能加速又不改分布？** 小模型提议，大模型并行验证并按接受规则纠正；正确实现等价于目标分布，收益取决于接受率与带宽比。
10. **为什么长上下文模型仍会“忘”？** 最大长度≠有效利用；位置外推、检索干扰、训练分布、状态压缩、注意力位置偏差都会影响。

---

## 12. 自测清单

- [ ] 能画出一个 decoder block，并标出残差、Norm、attention、FFN 的先后。
- [ ] 能手推 $d_k$ 缩放的理由，并说出 $QK^\top$ 的复杂度。
- [ ] 能写 KV cache 公式，并算出 32 层/8 KV 头/128 维/4096 长度/fp16 的 cache 大小。
- [ ] 能解释 GQA 的实现和收益，以及它不改善什么。
- [ ] 能讲清 RoPE、ALiBi、位置插值/YaRN 的取舍，以及 MRoPE/TM-RoPE 解决什么问题。
- [ ] 能解释 MoE 的路由、负载均衡、EP 通信和 RL 稳定性。
- [ ] 能区分 prefill/decode、TTFT/TPOT、吞吐/goodput，并做一个带宽估算。
- [ ] 能说出 FlashAttention、PagedAttention、投机解码、量化各自优化什么。
- [ ] 能讲出 VLM 的三段式结构、OCR 的四层瓶颈和多模态训练的三阶段。
- [ ] 能讲清 audio encoder token 与 codec token 的区别，以及 Omni/cascade/S2S 的取舍。

---

## 13. 来源与延伸阅读

以下链接为公开论文/技术报告，标题已对照 arXiv 元数据核对（2026-12）；具体结论、默认值和数字以原文/当前版本为准。

**Transformer、attention 与位置编码**

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)（Vaswani et al., 2017）
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)（Ainslie et al., 2023）
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)（Shazeer, 2019，MQA）
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)（Su et al., 2021）
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)（Press et al., 2021）
- [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860)（Dai et al., 2019）
- [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)（Chen et al., 2023）
- [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)（Peng et al., 2023）
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)（Dao et al., 2022）
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)（Dao, 2023）
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)（Xiao et al., 2023）
- [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)（Beltagy et al., 2020）
- [Mistral 7B](https://arxiv.org/abs/2310.06825)（Jiang et al., 2023，滑动窗口注意力）
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)（Liu et al., 2023）
- [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)（Hsieh et al., 2024）

**MoE、线性/混合架构**

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)（Shazeer et al., 2017）
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)（Fedus et al., 2021）
- [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)（Zoph et al., 2022）
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)（Dai et al., 2024）
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（DeepSeek-AI, 2024，含无辅助损失负载均衡与 MLA）
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)（Gu & Dao, 2023）
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)（Yang et al., 2024）

**推理与服务**

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（Kwon et al., 2023）
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)（Leviathan et al., 2023）
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)（Chen et al., 2023）
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)（Frantar et al., 2022）
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)（Lin et al., 2023）
- [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)（Xiao et al., 2022）
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)（Dettmers et al., 2022）
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)（Zheng et al., 2023）

**多模态、视觉与音频**

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)（Dosovitskiy et al., 2020）
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)（Radford et al., 2021，CLIP）
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)（Liu et al., 2023，LLaVA）
- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)（Wang et al., 2024，MRoPE）
- [Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215)（Xu et al., 2025，TMRoPE/Thinker–Talker 的公开示例）
- [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037)（Défossez et al., 2024）
- [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)（Radford et al., 2022，Whisper）
- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477)（Baevski et al., 2020）
- [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units](https://arxiv.org/abs/2106.07447)（Hsu et al., 2021）
- [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312)（Zeghidour et al., 2021）
- [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)（Défossez et al., 2022，EnCodec）

**训练与 scaling**

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)（Kaplan et al., 2020）
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)（Hoffmann et al., 2022，Chinchilla）
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)（Rajbhandari et al., 2019）
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)（Shoeybi et al., 2019）
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)（Hu et al., 2021）
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)（Dettmers et al., 2023）
