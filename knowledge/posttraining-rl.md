# 后训练与 RL：从 SFT 到 PPO、DPO、GRPO、DAPO、GSPO 与 OPD

> **适用**：AI/ML 社招中的后训练、RLHF/RLVR、偏好优化与训练工程问答。
> **读法**：第一遍读 §0–§2 建立共同语言；第二遍按方法读 §3–§9；第三遍只看 §10 对比表、§13 公式/口述卡和 §12 高频问答。遮住正文，先自己口述再对照。
> **口径**：公式采用公开论文/常见实现的形式；不同框架在 advantage 归一化、KL 位置、loss 聚合、mask、clip 和 reference 的使用上差异很大，具体项目以锁定版本的代码与日志为准。本包不写“最新算法/默认超参”的断言，也不把某个项目的参数当成通用推荐值。
> **配套**：[LLM 基础](./llm-fundamentals.md)、[系统设计](./system-design.md)、[跨主题题库](./interview-qa.md)、[语音与音频](./speech-and-audio.md)、[知识包首页](./README.md)。

## 0. 90 秒总述与地图

后训练可以理解为：**先用示范教模型“怎么说”，再用反馈教模型“更倾向哪种行为”**。一条回答不是一次动作，而是按顺序生成的一串 token；训练的关键是把整条回答的反馈变成 token 或 sequence 的更新信号，同时约束模型不要偏离参考模型太远。

一段可用的 90 秒口述：

> 预训练给模型基础分布；SFT 在固定示范上做 next-token 模仿，负责格式、协议和冷启动，但只覆盖数据里的前缀，存在 exposure bias。偏好对齐阶段，PPO 在线采样、用 reward/critic 的 advantage 和 old-new ratio clipping 更新 policy；DPO 用固定的 chosen/rejected 对，直接优化相对 reference 的 log-prob margin，省掉显式 reward model 和在线 rollout。GRPO 用同一 prompt 的多条 rollout 的组内相对 reward 代替 critic；DAPO 是面向长 CoT 的 GRPO 配方，用 Clip-Higher、Dynamic Sampling、Token-Level Loss 和 Overlong Shaping 修熵坍塌、零方差组、长度聚合与截断噪声；GSPO 把 importance ratio、clipping 和优化粒度提升到整条 sequence；OPD 让学生在自己的前缀上接受 teacher 的 next-token 分布，用 dense 信号换稀疏的终局 reward。选型先看反馈是什么、需要探索吗、状态分布重要吗、预算和稳定性如何，而不是按算法名排名。

**后训练训练循环的共同骨架**：

```text
prompt → rollout（谁采样？）→ 评分（verifier / RM / teacher / 人工）
      → 信号（reward / advantage / teacher 分布）
      → log-prob 与 ratio（old / new / ref）
      → loss 聚合（token / sequence / group）
      → backward → optimizer step → 同步 rollout 权重 → 下一轮
```

**先看反馈，再看算法**：

| 手里的反馈 | 典型来源 | 训练状态 | 常用方法 | 主要风险 |
|---|---|---|---|---|
| 固定示范 | 人工/强模型写出答案 | 固定前缀 | SFT、response distillation | 覆盖不足、exposure bias、模仿错误 |
| 固定偏好对 | 人工 A/B、强/弱答案、verifier 预筛 | 离线固定 pair | DPO 及其变体 | pair 噪声、长度偏差、无在线探索 |
| 可验证结果 | 规则、单元测试、编译器、结构校验器 | 学生在线 rollout | GRPO / DAPO / GSPO（也可用 PPO） | 稀疏 reward、verifier 漏洞、零方差组 |
| 人类/模型偏好 | 标注员、reward model、AI judge | 在线或离线 | PPO、GRPO 等接 RM；DPO 接 pair | reward hacking、judge 偏差 |
| 教师 token 分布 | 强 teacher 的 logits/log-probs | 学生在线前缀 | OPD / on-policy distillation | teacher 无新信息、模式不兼容、成本 |
| 过程/步骤反馈 | PRM、步骤标签、工具反馈 | 视实现 | PPO/GRPO 的多阶段 reward | 标注贵、过程标准可能限制新解法 |

**三个容易混淆的分层**：

- **RLHF / RLAIF / RLVR** 说的是“反馈从哪里来”：人类反馈、AI 反馈、可验证规则。它们不是 optimizer。
- **PPO / GRPO / DAPO / GSPO** 说的是“怎样根据反馈更新 policy”。
- **DPO / KTO / ORPO / SimPO** 是“偏好数据上的离线优化目标”；DPO 有 KL 约束 RL 的推导来源，但训练 loop 不是在线策略梯度。

---

## 1. 先统一语言：policy、reward、advantage 与 KL

### 1.1 把 LLM 当成一个策略

对 prompt $x$，policy $\pi_\theta$ 生成回答 $y=(y_1,\dots,y_T)$：

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})
$$

- **state** $s_t=(x,y_{<t})$：当前上下文/前缀。
- **action** $a_t=y_t$：下一个 token。
- **trajectory / rollout**：一条完整回答，或多轮 agent 的一次完整交互。
- **policy $\pi_\theta$**：当前要训练的模型。
- **old policy $\pi_{\text{old}}$**：产生当前这批 rollout 时的策略快照，用于 importance ratio 的分母；通常一批内冻结，下一轮刷新。
- **reference policy $\pi_{\text{ref}}$**：行为锚点，通常是 SFT 模型，用来约束漂移；一般冻结。
- **reward** $R$：外部对动作/结果的评分；LLM 里常见的是整条回答结束后的 outcome reward。
- **return** $G_t$：从时刻 $t$ 起的累计折扣 reward；单轮终局 reward 任务里，常把所有前缀的 return 近似为最终 reward。
- **value** $V(s_t)$：critic 对“从当前 prefix 继续，预期能拿多少 return”的预测。
- **advantage** $A_t$：实际 return 相对 baseline 的差值，$A_t=G_t-b(s_t)$；正数鼓励、负数抑制。
- **on-policy / off-policy**：训练状态/动作是否主要由当前或接近当前的策略采样。on-policy 更贴近推理分布，但采样贵、方差大；off-policy/离线更便宜，但可能落到当前策略不会访问的状态。
- **token-level / sequence-level**：ratio、loss、advantage 是按 token 还是按整条 response 计算。终局 reward 下常见做法是把整条 response 共享一个 advantage，广播到各 token。

**old vs ref 一句话**：old 回答“这批样本是谁采的”，ref 回答“不要离谁太远”；它们可以初始化自同一个 checkpoint，但职责不同。

### 1.2 Reward、value、advantage 不要混叫

| 概念 | 回答的问题 | 谁产生 | 是否可学习 |
|---|---|---|---|
| Reward | 这条完整回答/这个动作实际得几分 | verifier、RM、环境、人工 | 通常外部给定 |
| Value | 从当前 prefix 继续，预期能得几分 | critic/value model | 是，通常回归 return |
| Advantage | 这次表现比预期好多少 | GAE / 组内统计 / 其它 baseline | 不是单独模型 |
| Learned RM | 整条回答的标量预测 | 偏好对训练 | 是 |
| Verifier | 规则上是否正确 | 程序/测试/解析器 | 通常不学习 |

- **RM ≠ critic**：RM 评价完整回答，critic 估计中间状态的期望回报；RM 不生成 token，critic 也不负责生成。
- **RM ≠ verifier**：verifier 给可程序验证的确定性信号，RM 学的是偏好代理，可能有分布外错误。
- **advantage 不是“绝对好坏”**：同一分数在不同难度题上含义不同；减 baseline 才能区分“高分但失常”和“低分但惊喜”，并降低方差。

### 1.3 为什么用 log-prob，以及 KL/熵/交叉熵

概率连乘容易下溢，所以实现里用 log：

$$
\log \pi_\theta(y\mid x)=\sum_{t=1}^{T}\log \pi_\theta(y_t\mid x,y_{<t})
$$

| 概率 | log（自然对数） | 直觉 |
|---:|---:|---|
| 1.0 | 0 | 完全相信 |
| 0.5 | −0.693 | 一半把握 |
| 0.1 | −2.303 | 很不相信 |
| 0.01 | −4.605 | 极不相信 |

- **交叉熵**：$H(p,q)=-\sum_v p(v)\log q(v)=H(p)+D_{\mathrm{KL}}(p\|q)$。当目标 $p$ 固定时，最小化交叉熵等价于最小化 forward KL。SFT 就是目标为 one-hot 的交叉熵。
- **KL**：$D_{\mathrm{KL}}(p\|q)=\sum_v p(v)[\log p(v)-\log q(v)]$。不对称；$D_{\mathrm{KL}}(p\|q)$ 与 $D_{\mathrm{KL}}(q\|p)$ 不是同一个东西。LLM 后训练通常用 $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})$ 作为“偏离参考”的代价；它既可以在 reward 里逐 token 扣，也可以作为单独的 loss 项，取决于实现。
- **熵** $H(\pi)=-\sum_v\pi(v)\log\pi(v)$：描述策略自身的不确定性/多样性。RL 中 entropy bonus 鼓励探索；它与 reference KL 不是同一件事（一个是自身分布形状，一个是相对锚点的距离）。
- **log-ratio**：$\log\pi_\theta(y_t|s_t)-\log\pi_{\text{old}}(y_t|s_t)$ 是 importance ratio 的 log。实现里常缓存 old/ref 的 per-token log-prob，再与当前 policy 的 log-prob 对齐；mask、tokenizer、chat template 任一不一致都会让这个差值失真。

### 1.4 最小 policy-gradient 直觉

最简单的 REINFORCE 型目标：

$$
L=-\mathbb{E}[\,R\cdot \log\pi_\theta(y\mid x)\,]
$$

$R>0$ 时提高这条回答的概率，$R<0$ 时降低；绝对值越大更新越强。用 baseline $b$ 降方差：

$$
L=-\mathbb{E}[\,(R-b)\cdot \log\pi_\theta(y\mid x)\,]
$$

PPO、GRPO、DAPO、GSPO 的共同点，都是在这条直觉上决定：**advantage 怎么估、ratio 怎么算、clipping 加在哪、loss 怎么聚合**。reward 不会直接加到权重上：它先进入 objective/advantage，再产生 loss，经过 backward 产生梯度，optimizer 才更新参数。

### 1.5 常见追问与坑

- **“RL 是不是直接把 reward 加到模型权重上？”** 不是。reward 是标量评价，必须通过 loss/梯度才影响参数。
- **“on-policy 就完全不用旧数据？”** 不代表。on-policy 说的是用于当前更新的主要状态/动作由当前或接近当前的策略采样；系统仍可能混入 replay、SFT warmup、离线冷启动数据，但必须说明混合方式与比例。
- **“DPO 算不算 RL？”** 它来自 KL 约束 RL 的推导，但工程上通常是固定偏好对的离线优化；回答时区分“问题来源”和“执行方式”。
- **KL 的方向**：reward 最大化目标通常写成 $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})$（reverse KL，mode-seeking）；交叉熵/SFT 对应 forward KL。不要看到 KL 就默认方向。

---

## 2. SFT：监督微调到底在学什么

### 2.1 目标与实现

SFT 在给定 prompt $x$ 和示范回答 $y$ 上做 teacher forcing 的 next-token 交叉熵：

$$
L_{\text{SFT}}=-\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t})
$$

- 实际实现通常只对 answer/completion token 计 loss，prompt/padding 位置的 label 设为 `-100` 或用 response mask 排除；chat template 的 role 标记是否计入 loss 也要和训练框架一致。
- loss 的分母通常是有效 answer token 数；按样本先平均再按 batch 平均，或按全部 token 平均，得到的梯度权重不同（见 §11）。
- **数字例子**：三个目标 token 的概率分别为 0.5、0.8、0.25，则

$$
L=-[\ln0.5+\ln0.8+\ln0.25]
=-[-0.693-0.223-1.386]\approx2.303
$$

（注意：概率乘积为 0.1，负对数就是 2.303；不要把它算成 1.833。）如果模型把正确 token 的概率提高，loss 下降。

### 2.2 SFT 的能力与边界

**适合**：格式学习、工具协议、instruction following 的冷启动、把高质量示范变成可生成行为、把 teacher 的基本模式迁移给学生。

**边界**：

1. **只强化数据里的轨迹**：未覆盖的状态不会自动得到反馈；模型自己生成时会到达训练时没见过的 prefix。
2. **示范错误会被稳定模仿**：数据清洗与验证比多训几轮更重要；teacher 生成数据也要过滤/验证。
3. **多解问题被单一路径抑制**：多个都正确的推理路径，one-hot 目标会把其它路径当负例；需要多样性数据或偏好/RL 信号。
4. **Exposure bias**：训练前缀来自数据，推理前缀来自模型；一步错可能滚雪球，尤其长 CoT/多轮/工具。
5. **SFT 不优化结果 reward**：高分答案和低分答案只要写在训练集里，loss 一样地鼓励；它不探索、不利用 verifier，也不直接优化任务成功率。

### 2.3 SFT 数据与训练工程

- **数据**：prompt 分布、任务覆盖、语言/领域/长度、答案质量与多样性；去重、PII/合规、与评测集去污染。数据量不是唯一指标，质量/覆盖/难度梯度更重要。
- **Mask 与截断**：prompt、system、特殊 token、padding 是否计 loss；`max_length` 截断可能截掉答案尾部，制造“学不会结尾”的假象；chosen/rejected 对齐截断在 DPO 里尤其致命。
- **Packing**：把多条短样本拼成一条接近 max_length 的序列，注意 attention mask/position 是否隔离以及 loss 是否串样本；不同框架支持不同。
- **训练曲线**：SFT loss 下降不保证任务指标上升；要固定 held-out 集、看多种解码/多次采样、看格式与安全回归；小数据容易过拟合。
- **Chat template**：训练/推理模板不一致会显著影响行为；tokenizer 版本、特殊 token、BOS/EOS 处理要版本化。
- **CPT vs SFT**：continued pretraining 继续做 next-token 建模，学分布、语言、领域与长上下文；SFT 在指令—回答上塑形行为。少样本领域适应常先 CPT 再 SFT，但并非所有任务都需要。

### 2.4 常见追问与坑

- **“SFT 损失还能怎么改？”** 可做 loss mask、长度加权、质量加权、拒绝/负样本（如 NLL on rejected）、多任务混合。改目标就会改变权重语义，别只改代码不说明。
- **“SFT 完为什么还要 RL？”** 如果目标是结果正确、需要自己探索/利用 verifier，或当前策略会访问训练数据没覆盖的失败状态，偏好/在线 RL 更自然。
- **“SFT 数据越多越好吗？”** 低质量/重复/噪声数据会固化坏行为；数量应与质量、覆盖、去重、模型规模一起看。
- **“为什么模型会复读/会说错格式？”** 检查数据里的格式一致性、EOS/停止条件、重复样本、模板、解码参数与数据长度分布。

---

## 3. Reward Modeling 与 RLHF：先有可靠的偏好信号

### 3.1 经典 RLHF 管线

以 InstructGPT 论文的公开管线为例：收集示范 → SFT → 收集同一 prompt 下多回答的排序 → 训练 reward model → 用 PPO 优化 policy，同时加 reference KL。不同团队/模型的具体顺序会变，但“示范—偏好—在线优化”的三段是常见骨架。

**偏好数据**：对同一个 prompt，让标注员比较多个回答，或给出 chosen/rejected 对；也常见“强模型答案 vs 弱模型答案”“verifier 高分 vs 低分”“修正后 vs 原答案”。`chosen` 只表示“在这一对里更好”，不保证完美；`rejected` 也不一定完全错误。

**Bradley–Terry 型 RM**：

$$
P(y_w\succ y_l\mid x)=\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)
$$

$$
L_{\text{RM}}=-\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)
$$

它学的是**相对排序**；分数不具跨数据集、跨版本的绝对物理意义。也可以加 margin、做多轮/多任务/多目标 RM，或直接用生成式 judge。

### 3.2 RLHF 的目标与 KL

$$
\max_\pi\;\mathbb{E}_{x\sim D,\,y\sim\pi(\cdot\mid x)}[\,r(x,y)\,]
-\beta\,D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
$$

- $r$ 可以是学到的 RM、规则 verifier、环境回报或它们的组合；$\pi_{\text{ref}}$ 通常是 SFT 模型。
- $\beta$ 控制偏离参考的代价：固定 reward 时，$\beta$ 越大越保守、越不容易为 proxy reward 牺牲语言能力；太小容易 reward hacking/漂移，太大则几乎学不到新行为。
- KL 可以逐 token 扣在 reward 里（此时进入 advantage），也可以作为独立 loss 项；两种位置不等价，不要同时打开两条 KL 路径却不清楚各自系数与 reference。
- 常见的 KL 估计是采样式（如 k1/k3）；实现里要确认是 `log πθ - log πref` 的哪种形式、是否 detach、mask 与长度如何归一。

### 3.3 RM、verifier、judge：三种评价器

| 评价器 | 优点 | 局限 | 适合 |
|---|---|---|---|
| 学习型 RM | 可覆盖开放、主观、多目标；可批量打分 | 分布外、长度/风格偏差、可被攻击；是 proxy | 有帮助性、语气、风格、开放质量 |
| 规则 verifier | 可复现、确定性、便宜 | 只覆盖可结构化验证的维度；可能被 parser/漏洞绕过 | 数学答案、代码单测、工具参数、结构约束 |
| LLM judge | 灵活、可解释理由、可做多维度 | 位置/长度/自偏好偏差、成本、可能被训练数据污染 | 开放问答、成对偏好、rubric 评分 |
| 人工 | 最贴近真实偏好 | 贵、慢、方差、需培训/仲裁 | 小规模 gold、关键安全/体验、校准 judge |

**Outcome vs process reward**：

- **outcome**：整条回答结束给分数；便宜、可扩展（如 exact match/单测），但 credit assignment 粗，错误定位弱。
- **process**：给中间步骤/每步反馈；可以更细，但标注昂贵，且过程标准可能限制模型发现新解法。PRM（过程奖励模型）与 PRM800K 是公开例子。
- 不是“process 一定更好”；要结合任务、标注预算、验证器可靠性与最终指标。

### 3.4 Reward hacking：为什么 reward 上升、模型可能变差

RM/verifier/judge 都是 proxy。优化过度时，策略会找捷径：更长、更自信、格式更漂亮、关键词堆砌、只读字幕不看画面、过度调用工具、为了低 WER 放慢语速等。公开的“reward model overoptimization”研究表明，随着对 proxy RM 优化增强，真实奖励先升后降；KL 惩罚与更好的 RM 数据能部分缓解。

**防线**：独立 held-out 评测、人类盲抽、反事实样本、多源 reward、保留分项与硬门槛、长度/延迟约束、换 judge、对 verifier 做红队、训练集与评测集去污染。不要用“训练 reward 更高”证明模型更好。

### 3.5 常见追问与坑

- **RM 和 critic 的区别？** RM 评价完整回答；critic 预测中间 prefix 的预期 return；PPO 里二者可以同时存在。
- **为什么需要 KL？** 防止 policy 为 proxy reward 偏离 SFT 分布太远，保住语言能力/安全/可预测性；KL 不是万能的，不能替代好的数据和评测。
- **为什么 RM 分数不能直接比较大小？** 它只按偏好对训练出相对次序，尺度未校准；跨 prompt、跨数据集不可比。入 PPO 前常需归一化/标准化。
- **RLAIF 是什么？** 用 AI 反馈（judge/强模型/原则）替代或补充人类偏好；它仍可能继承 judge 的偏差，需要校准、换 judge 和人工抽检。
- **RLVR 是什么？** Reinforcement Learning with Verifiable Rewards，描述 reward 来自规则/可验证结果；它不是与 PPO/GRPO 并列的 optimizer。用 GRPO + 数学 exact-match 就是“GRPO 做 RLVR”的一个例子。
- **“reward 越大越好吗？”** 只要它是 proxy，就不是；要看独立任务指标与人工体验，并监控 reward 与长度、格式、重复率的相关性。

---

## 4. PPO：在线 actor–critic 与 clipped objective

### 4.1 四个角色

| 组件 | 回答的问题 | 输入 → 输出 |
|---|---|---|
| Actor / policy | 下一步生成什么 | prefix → token 分布 |
| Critic / value | 从当前 prefix 继续，预期能得多少 | prefix → 标量 $V$ |
| Reward model / verifier / environment | 这条完整回答好不好 | response → reward |
| Reference model | 当前 policy 离起点远不远 | prefix → 参考 token 分布 |

**PPO 的基本流程**：当前 policy 采样 rollout → RM/verifier 给 reward → critic 估计 value，算 advantage → 用 old/new probability ratio 的 clipped surrogate 更新 actor，同时回归 value、加 KL/entropy 正则 → 更新后进入下一轮。大模型 PPO 常把同一批 rollout 切成 mini-batch 重用若干 epoch；重用时用 importance ratio 修正，但太多 epoch 会让数据变 stale。

### 4.2 公式

**Probability ratio**：

$$
\rho_t(\theta)=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\text{old}}(y_t\mid s_t)}
=\exp\!\big(\log\pi_\theta(y_t\mid s_t)-\log\pi_{\text{old}}(y_t\mid s_t)\big)
$$

**Clipped surrogate（最大化目标）**：

$$
J_{\text{PPO}}=\mathbb{E}_t\!\left[\min\!\big(\rho_t A_t,\;\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\big)\right]
$$

训练代码最小化 $-J$。**为什么 `min` 能限幅**：

- $A_t>0$：希望 $\rho_t$ 增大；增到 $1+\epsilon$ 后，再增大不会让目标更大——surrogate 给不出额外收益。
- $A_t<0$：希望 $\rho_t$ 减小；减到 $1-\epsilon$ 后，再减小也不给额外收益。

注意：这只限制 actor surrogate 的收益，不是“policy 一定不会变太多”的硬约束；还要监控 KL、entropy、clip fraction、reward 和独立评测。

**GAE**：critic 给 $V(s_t)$；TD 残差与 advantage：

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad
A_t=\delta_t+\gamma\lambda\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots
$$

- $\gamma$ 控制回报折扣，$\lambda$ 控制 bias–variance；$V(s_{T+1})=0$（终止状态）。
- 经典 LLM PPO 常是终局 reward，只有末尾 token 有任务 reward，其余为 0；KL penalty 可逐 token 加。critic 在完整 rollout 后做一次 teacher-forced batched forward，同时输出各位置 value——不是串行调用 $T$ 次。
- **三 token 例子**：只有第 3 步 reward $r_3=1$，前两步 0；$V(s_1)=0.40,V(s_2)=0.45,V(s_3)=0.50,V(s_4)=0$；$\gamma=1,\lambda=0.9$：
  - $\delta_1=0+0.45-0.40=0.05$，$\delta_2=0+0.50-0.45=0.05$，$\delta_3=1+0-0.50=0.50$。
  - $A_3=0.50$；$A_2=0.05+0.9\times0.5=0.50$；$A_1=0.05+0.9\times0.5=0.50$。
  - 早期 token 也得到正 advantage，是因为它们位于最终成功的 trajectory 上；GAE 把终局信号向前传播，并不是它们各自被单独判断为“正确”。

**PPO 完整 loss（示意）**：

$$
L_{\text{PPO}}=-J_{\text{PPO}}+\beta_{\text{KL}}D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})
+c_v\,L_{\text{value}}-c_{\text{ent}}H(\pi_\theta)
$$

不同实现可能把 KL 放进 reward，或用不同的 value clip、ratio 归一化、mask 与 loss 聚合；**以实际公式/代码为准**，不要只对名字。

### 4.3 参数地图

| 参数 | 控制什么 | 过小/过大的风险 |
|---|---|---|
| clip $\epsilon$ | actor 单步 ratio 的信任范围 | 小：学得慢；大：失去保护 |
| update epochs / mini-batch | 同一批 rollout 重复利用几轮 | 多：stale、过拟合 rollout；少：样本效率低 |
| $\gamma$ | 未来 reward 折扣 | 小：短视；大：长时序方差高 |
| $\lambda$ | GAE 的 bias–variance | 小：更依赖 critic、偏差大；大：方差高 |
| value clip | critic 更新限制 | 小：critic 跟不上；大：value 不稳 |
| $c_v$ / $c_{\text{ent}}$ | value loss / entropy 权重 | 失衡会压制 actor 或导致熵坍塌 |
| KL 系数 | 偏离 reference 的代价 | 同 §3.2；先确认它进 reward 还是 loss |
| max grad norm | 梯度裁剪 | 小：学得慢；大：挡不住异常梯度 |

### 4.4 什么时候用 PPO

- reward 是长时序/多步环境回报，需要 per-state value 与更细的 credit assignment；
- 多轮 agent、工具调用、游戏/环境交互；
- 需要一个强 baseline，且愿意承担 critic、reference、rollout 与调参成本。

**不优先用 PPO 的场景**：只有固定高质量 pair（DPO 更简单）；可验证、每题能采多条且不需要 critic（GRPO 更轻）；长 CoT 大规模 RLVR（GRPO/DAPO/GSPO 更常见）。

### 4.5 常见追问与坑

- **critic 为什么不是 reward model？** 一个估中间状态的期望回报，一个评完整回答；可以同时存在，也都不生成 token。
- **PPO 的 value 是每 token 一个吗？** 是每个 response 位置对应一个状态 value；一次 batched forward 算完，不是串行 T 次。
- **GAE 能精确指出哪个 token 错了吗？** 不能。它提供比整条共享 reward 更细的信号，但仍受 critic 质量、reward 稀疏、$\lambda$ 影响；value 估错会把 advantage 带偏。
- **critic 可以不要吗？** 可以。REINFORCE、RLOO、GRPO 都用不同 baseline；critic 不是 policy gradient 的数学必要条件，只是降方差/细 credit 的一种方式。
- **PPO 显存为什么重？** 常见需要 actor、reference、critic、RM/verifier 以及 rollout engine；加上 optimizer states、激活和 KV；GRPO 省掉独立 critic，但仍要承担多 rollout、log-prob 和组统计。
- **`num_ppo_epochs=4` 就代表更新 4 轮吗？** 不一定；字段可能属于通用配置但未被当前 trainer 实际消费。要看执行路径、`num_iterations`、mini-batch 和 loss loop。

---

## 5. DPO：把偏好对直接变成离线目标

### 5.1 从 KL 约束 RL 到 DPO

从目标 $\max_\pi \mathbb{E}[r]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\text{ref}})$ 出发，其最优 policy 可写成：

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)
\exp\!\left(\frac{r(x,y)}{\beta}\right)
$$

反解 reward：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)
$$

代入 Bradley–Terry 偏好模型 $P(y_w\succ y_l)=\sigma(r(x,y_w)-r(x,y_l))$，$Z(x)$ 在差中抵消，得到：

$$
L_{\text{DPO}}=-\mathbb{E}_{(x,y_w,y_l)}\left[
\log\sigma\!\left(
\beta\Big[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\Big]\right)\right]
$$

- 中括号是“当前 policy 相对 reference 对 chosen 的偏好优势 − 对 rejected 的偏好优势”；$\sigma$ 是 sigmoid。
- 原始 DPO 的 $\log\pi(y\mid x)$ 是 response token log-prob 的**求和**（不是平均）；变体可能做长度归一化，要按具体实现解释。
- 训练时需要冻结的 reference model 计算两条 log-prob（或提前缓存）；policy 可训练，reference 不更新。
- **不需要显式 RM、critic 和在线 rollout**，但**仍然依赖偏好标签与 reference**，不是“无监督”。

### 5.2 数字例子

设 $\beta=0.1$：

- chosen：$\log\pi_\theta=-10$，$\log\pi_{\text{ref}}=-12$ → relative $=+2$。
- rejected：$\log\pi_\theta=-11$，$\log\pi_{\text{ref}}=-10$ → relative $=-1$。
- margin $=2-(-1)=3$，$\beta\times$margin $=0.3$。
- $L=-\log\sigma(0.3)=\log(1+e^{-0.3})\approx0.554$。

若模型把 chosen 相对 rejected 拉得更开，margin 增大、loss 下降；若模型把 rejected 看得更好，margin 为负，loss 大，梯度会提高 chosen、压低 rejected。若两者几乎无法区分，loss 接近 $\log2$。

### 5.3 $\beta$ 到底控制什么

这是面试里最容易说错的地方。要分两层看：

1. 在 KL 约束目标 $\max \mathbb{E}[r]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\text{ref}})$ 中，$\beta$ 是 KL 的权重：固定 $r$ 时，$\beta$ 越大，最优 policy 离 reference 越近（更保守）。
2. 在 DPO loss 里，$\beta$ 又**缩放** chosen 与 rejected 的相对 log-ratio margin，并且会改变梯度的尺度；当 $\beta\to0$ 时，margin 项趋近 0、loss 趋近 $\log2$，学习信号消失。

所以不要简单背成“$\beta$ 越大越保守/越激进”。$\beta$ 同时影响“偏好信号尺度”和“参考锚定的相对作用”，最优值取决于数据质量、模型、reference 和训练步数；不同文献/实现对它的口头描述甚至可能相反。**工程上以公式、reference 是否被正确冻结、KL/奖励曲线和独立评测为准**；DPO 的 $\beta$ 也不能和 PPO 的 `kl_coef` 直接类比。

### 5.4 常见坑与变体

- **pair 质量**：噪声标签直接变成错误的排序梯度；chosen/rejected 长度、标点、格式差异会成为捷径。
- **长度偏差**：log-prob 求和天然随长度变化；chosen 更长时模型可能学“更长=更好”。要控长度、做长度分组/归一化，或在评测里看长度分布。
- **截断**：prompt/response 截断不一致会破坏比较；chosen/rejected 必须按同一口径分词与截断。
- **chosen 的绝对概率不保证单调上升**：DPO 优化的是相对 margin；归一化/参考项可能让 chosen 的绝对 log-prob 也下降。不要用“chosen 概率涨没涨”判断训练是否健康。
- **离线分布**：固定 pair 不会暴露当前 policy 新出现的错误；pair 可能过时或过易。可以迭代地重新采样/标注（iterative DPO），但那已不是一次性离线数据。
- **只做 chosen SFT 不够**：那会丢掉 pairwise 结构；DPO 同时用 chosen 和 rejected 的相对 log-prob。

**常见离线偏好变体**：

| 方法 | 核心改动 | 适用/注意 |
|---|---|---|
| IPO | 对 pairwise 偏好做平方型目标，缓解确定性偏好下的过拟合 | 仍需偏好对；对噪声/目标假设敏感 |
| KTO | 用二元的 desirable/undesirable 标签，不要求成对；受前景理论启发 | 适合只有单条好/坏标签的数据；不是成对偏好 |
| ORPO | 把 SFT 的 NLL 与 odds-ratio 偏好项合并，不需要 reference model | 一体化训练；与 DPO 的目标不同，需看数据与任务 |
| SimPO | 无 reference；用长度归一化的平均 log-prob 作为隐式 reward，并加目标 margin | 缓解长度偏差；但 reference-free 的代价需评测确认 |

这些变体分别改的是“参考模型、损失形状、数据形态、长度归一化或目标 margin”；面试时先说它改哪一项，再谈效果，不要只背名字和 benchmark 数字。

### 5.5 DPO vs 在线 RL：怎么选

| 维度 | DPO（原始离线版） | PPO / GRPO 等在线 RL |
|---|---|---|
| 数据 | 固定 `(prompt, chosen, rejected)` | 当前 policy 的 rollout + reward |
| 状态分布 | 数据采集时的策略/模型 | 当前或接近当前的策略 |
| 探索 | 无；只在 pair 支持集内重排 | 有（采样温度、组内多样本） |
| 显式 RM | 不需要 | PPO 常需要；GRPO 可用 verifier |
| Critic | 不需要 | PPO 需要；GRPO 不需要 |
| 工程 | 简单、便宜、易复现 | 重：rollout、权重同步、reward/verifier、分布式 |
| 适合 | 高质量偏好对、在线评分贵、整条回答风格/helpfulness/安全 | 可验证 reward、需要探索、当前策略会到达新错误状态、多轮环境 |
| 风险 | pair 噪声、长度偏差、离线分布、参考敏感 | reward hacking、critic/ratio/KL 不稳、工程复杂 |

**不是“DPO 低一档、在线 RL 高一档”**。有高质量且稳定的 pair 时，DPO 性价比很高；有便宜可靠的 verifier 且需要从当前策略的错误中学习时，在线 RL 更自然。很多系统是“SFT → 偏好优化 → 在线 RL”的分阶段组合，而不是二选一。

---

## 6. GRPO：用同题多答案的组内基线代替 critic

### 6.1 机制

对每个 prompt $q$，用当前/旧 policy 采 $G$ 条回答 $o_1,\dots,o_G$，得到 reward $R_1,\dots,R_G$。常见 advantage：

$$
\hat A_i=\frac{R_i-\operatorname{mean}(R_1,\dots,R_G)}
{\operatorname{std}(R_1,\dots,R_G)+\varepsilon}
$$

（原论文使用组内标准化；后续工作与不同框架也有只减均值、去标准差、按难度/长度缩放等变体，具体以实现为准。）然后沿用 PPO-like 的 token-level ratio 与 clipping。常见 GRPO 目标（示意）：

$$
J_{\text{GRPO}}=\mathbb{E}\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\min\!\big(r_{i,t}\hat A_i,\;\operatorname{clip}(r_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)
-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})
\right]
$$

- $r_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\text{old}}(o_{i,t}\mid q,o_{i,<t})$。
- 终局 reward 下，组内相对 advantage 常被广播到该 response 的所有有效 token；这并不表示每个 token 对成功负有同等因果责任，而是缺少更细 credit 时的折中。
- KL 的位置（reward 里逐 token、loss 里、是否与 reference 比）与 loss 聚合方式在不同实现中不同；回答时要说明口径。

**数字例子**：同一题 4 个答案 reward 为 `[1, 1, 0, 0]`。均值 0.5；不除标准差时 $A=[+0.5,+0.5,-0.5,-0.5]$；除以总体标准差 0.5 后 $A=[+1,+1,-1,-1]$。若 4 条全对或全错，$A_i=0$，该组没有区分信号。

### 6.2 为什么可以不用 critic

同一 prompt 下的回答共享题目难度，组内均值可近似当作“这道题的平均表现”，因此用相对排名替代一个学出来的 value function。好处：

- 省掉独立 critic 及其 optimizer/activation，显存和工程更简单；
- 对“同题多采样、答案可自动验证”的 RLVR 很自然；
- 组内相对基线对题目难度差异有一定鲁棒性。

代价与边界：

- **依赖组内方差**：全对/全错或 reward 饱和时没有信号；
- **每题要采 $G$ 条**，rollout 成本线性上升；
- **credit 粗**：终局 reward 对所有 token 共享一个 advantage，格式错误和关键推理错误无法区分；
- **组内标准化会改变梯度尺度**：不同题目方差不同，除标准差会让“难题/易题”的有效步长不同；这并非唯一选择，是否使用应做消融；
- **多 reward 维度**：若把 correctness、format、safety 直接加权成一个标量，分项信息会丢失；可以保留 vector reward、分项 gate 或分别统计，具体做法没有统一标准。

**和 PPO 的关系**：GRPO 可以看作 PPO-like 的 critic-free 变体：两者都有 rollout、old-policy ratio、clipping、可选 KL；主要差别在 advantage/baseline 来源与 rollout 组织。**RLOO** 是另一条路线：用其余 $G-1$ 条回答的 leave-one-out 均值作为每条回答的 baseline（而不是全体均值），常用来减少组均值带来的偏差；它也不需要 critic。不要把 GRPO 说成“没有 baseline”。

### 6.3 常见追问与坑

- **G 越大越好吗？** 通常基线更稳，但 rollout 成本线性增长；如果题目已经全对/全错，增大 $G$ 不一定创造方差。看每 prompt 的 reward mean/std、有效 group 比例、每个 completion 的成本和 sample efficiency。
- **全组同分怎么办？** 先看是 all-correct 还是 all-wrong：前者说明题太易/能力已饱和，后者可能题太难或 reward 不可分辨；可调难度/课程、增加采样多样性、改 reward 粒度、动态采样；不要靠多训几轮“创造”缺失的比较信号。
- **GRPO 没有 critic，方差一定更大吗？** 不一定。组内基线对同题很有效，尤其是终局二值 reward；但在需要细粒度状态 value 的长时序任务上，仍可能不如 PPO/actor-critic。
- **为什么要把 advantage detach？** 它是评价信号，不应通过 advantage 路径对 reward/统计量求导；实现中要把 advantage 当常量，只对 policy log-prob 与 KL 求导（除非有特别设计）。
- **“组内归一化”是数学必需吗？** 不是；它是方差控制/尺度选择。原论文与后续工作在这点上并不完全一致，面试时最好说“常见实现会做，具体看配置”。

---

## 7. DAPO：面向长 CoT 的 GRPO 稳定化配方

DAPO 是公开的、面向大规模 LLM RL 的算法/系统工作（论文给出了四项关键技术，并开源了基于 verl 的训练系统）。**它不是完全独立于 GRPO 的新家族**，而是对 GRPO 在长 CoT 上暴露问题的系统性修补。

### 7.1 四项技术分别修什么

| 技术 | 做法 | 针对的问题 | 监控 |
|---|---|---|---|
| Clip-Higher（解耦 clip） | 上下界分开：$[1-\epsilon_{\text{low}},1+\epsilon_{\text{high}}]$，通常 $\epsilon_{\text{high}}>\epsilon_{\text{low}}$ | 对称上界压制低概率探索 token，导致熵坍塌、输出变单一 | entropy、clip fraction、低概率 token 的更新 |
| Dynamic Sampling | 过滤/补采全部答对或全部答错的零方差 prompt，使有效 batch 都有 reward 差异 | 组内 advantage 全 0，无效计算 | sampled prompts、被过滤比例、all-one/all-zero 分开统计、有效 group 数 |
| Token-Level Policy Gradient Loss | 按整个 batch 的有效 token 总数归一化，而不是先对每条 response 等权平均 | 长短回答的梯度权重失衡；长 CoT 被稀释或主导 | 长度分布、per-token loss、response 级权重 |
| Overlong Reward Shaping | 对接近/超过 max length 的回答给平滑的长度惩罚或过滤，降低硬截断的奖励噪声 | 截断样本被当成普通 failure，或模型用无意义长度换分 | 截断率、长度分位、reward–length 相关 |

**典型 DAPO 目标（示意）**：

$$
J_{\text{DAPO}}=\mathbb{E}\left[
\frac{1}{\sum_i|o_i|}\sum_i\sum_t
\min\!\big(r_{i,t}A_i,\;\operatorname{clip}(r_{i,t},1-\epsilon_{\text{low}},1+\epsilon_{\text{high}})A_i\big)
\right]
$$

- Clip-Higher 的作用对象是 **policy ratio 的上界**。例如旧概率 0.10、正 advantage：标准对称 $\epsilon=0.2$ 时，surrogate 中最多按 ratio 1.2（对应 0.12）计收益；若 $\epsilon_{\text{high}}=0.28$，上界到 1.28（0.128）。这不是保证新概率一定到上界，而是让探索 token 继续有收益。
- Dynamic Sampling 不是“只训练困难题”：它丢掉的是本轮**没有梯度信号**的组；若过滤过强，可能把已掌握能力和分布覆盖丢掉，也会增加采样成本。
- Token-level loss 的例子：两条 response 的 token surrogate 总和都是 2，长度分别为 4 和 20：
  - response-mean：短答贡献 2/4=0.5，长答贡献 2/20=0.1；
  - total-token-mean：分母是全部有效 token，长回答的 20 个 token 共同占更多权重。
  哪种更合理取决于目标：response-mean 让每条答案等权，token-mean 让每个 token 等权；长 CoT 常用后者，但若模型靠冗长刷 reward，需要配合 overlong shaping/长度约束。

**数字例子**（未标准化，仅示意）：四条回答 reward 为 `[1.0, 0.5, 0.0, 0.0]`、长度为 `[4, 20, 8, 12]`。组均值 0.375，advantage 为 `[+0.625, +0.125, -0.375, -0.375]`。按 response mean，四条各占 1/4；按 token mean，B/D 的长序列会累积更多梯度。DAPO 明确选择后者，同时用 overlong shaping 防止“无意义变长”。

### 7.2 常见追问与坑

- **DAPO 的四项技术都是“发明”吗？** 不是；它们是已有思路的组合与系统化，论文贡献在于明确问题、配方和开源可复现系统；不要把它说成四个全新数学定理。
- **DAPO 一定比 GRPO 好吗？** 不是定理。它针对 long-CoT 的熵坍塌、零方差、长度聚合和截断噪声；任务短、reward 稠密或 group 方差本来就大时，收益可能有限。要做 matched ablation。
- **Dynamic Sampling 的代价？** 采样/过滤增加计算，可能改变难度分布，需记录保留率和被过滤的 all-correct / all-wrong 比例；不要只看最终 reward。
- **Overlong Shaping 是鼓励短回答吗？** 不是简单的“越短越好”；有效长推理仍应保留正向信号，目标是减少“截断/循环到上限”带来的噪声。
- **Clip-Higher 数值？** 论文中会给出具体 $\epsilon_{\text{low}},\epsilon_{\text{high}}$ 设置；这类数值属于配方选择，不应背成通用默认值。

---

## 8. GSPO：把更新粒度从 token 提升到 sequence

### 8.1 动机

GRPO 的 token ratio 是逐 token 的：一条 response 内不同 token 的 ratio 可能有的 >1、有的 <1；长序列下方差累积，MoE 的路由变化还会让个别 token 的 log-prob ratio 抖动。终局 reward 却是整条 response 的。

GSPO（Group Sequence Policy Optimization）把 importance ratio 改为**长度归一化的 sequence likelihood ratio**：

$$
s_i(\theta)=\exp\!\left(\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\log\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}
{\pi_{\text{old}}(o_{i,t}\mid q,o_{i,<t})}\right)
$$

也就是“整条 response 概率比的几何平均”。然后在 sequence 层做 clipping/更新（示意）：

$$
J_{\text{GSPO}}=\mathbb{E}\left[
\frac{1}{G}\sum_{i=1}^{G}
\min\!\big(s_i(\theta)A_i,\;\operatorname{clip}(s_i(\theta),1-\epsilon,1+\epsilon)A_i\big)
\right]
$$

原始 GSPO 是 sequence-level 目标；公开论文/实现还讨论了 GSPO-token 一类变体：用带 stop-gradient 的 sequence ratio 作为 token 级权重，梯度仍走各 token 的 log-prob。不同实现的裁剪上下界、长度归一化与 advantage 估计器可能不同。目标结构是 **sequence-level ratio + sequence-level clipping**，advantage 仍可来自组内相对 reward；不要把“advantage estimator 叫 grpo”直接理解为“loss 还是 token-level GRPO”。

### 8.2 为什么长度归一化

原始 sequence likelihood ratio 是 $\exp(\sum_t\log\text{ratio}_t)$；随着长度增加，它会指数级变大或变小，直接 clip 容易饱和/数值不稳。除以 $|o_i|$ 后，$s_i$ 是每个 token 平均 log-ratio 的指数，更接近“平均改了多少”，不同长度的尺度更可比。

**例子**：一条 response 的 token-level log-ratio 为 `[0.2, -0.2, 0.1, -0.1]`，和为 0，则 $s_i=\exp(0/4)=1$；GRPO 仍会看到四个局部 ratio（分别约 1.22、0.82、1.11、0.90），GSPO 把它们合成为一个 sequence 信号。

### 8.3 为什么对 MoE 可能更稳

- MoE 中参数的小变化可能改变某些 token 的 expert route，使 token-level log-prob ratio 出现尖峰；token-level clipping 可能不一致地丢掉这些 token，训练信号碎片化。
- Sequence ratio 聚合整条回答的 log-ratio，局部路由扰动被平均；clip 在 sequence 层统一作用，减少“同一条回答中一部分 token 被裁掉、一部分保留”的不一致。
- 这是机制动机，不是“用了 GSPO 就一定稳”的保证；仍需监控 router 负载、KL、entropy、reward 与消融。

### 8.4 代价与边界

- **credit 更粗**：如果 reward 本身是 token/步骤级且可靠，sequence-level 更新可能抹平有用的局部信息；process reward 场景要谨慎。
- **长度归一化会改变信号尺度**：超长回答的平均 log-ratio 被压小；极短回答可能更敏感。
- **sequence clipping 是粗粒度的**：一条回答里不同 token 的更新都被同一个 $s_i$ 缩放；对细粒度信用分配是折中。
- **不是新 reward**：GSPO 改的是估计器/ratio/clip/优化粒度；reward、数据、advantage 仍需设计和验证。

### 8.5 常见追问与坑

- **GSPO 和 GRPO 最大的区别？** 不是“多了个 G”，而是 ratio/clipping/优化从 token 级变成 sequence 级；advantage 估计仍可复用组内相对。
- **GSPO 一定比 GRPO 好吗？** 公开论文报告在其设置下（尤其 MoE）更稳/更高效；这依赖模型、reward、数据与实现，不能当跨任务定理。
- **为什么不是简单对 GRPO 的 loss 求平均？** 顺序、归一化、ratio 的聚合位置都不同：GRPO 逐 token 做 ratio 和 clip，再聚合；GSPO 先沿 sequence 平均 log-ratio 得 $s_i$，再做 clip 和更新。
- **GSPO 还需要 KL/reference 吗？** 实现依配置；KL 与 ratio clipping 是不同约束（一个锚 reference，一个锚 old policy），不要混成同一个东西。

---

## 9. OPD：On-Policy Distillation，在学生自己的前缀上蒸馏

### 9.1 为什么需要 OPD

普通 KD / response distillation 常把 teacher 生成的完整答案当作 SFT target：学生训练时看到 teacher 的前缀，推理时却走自己的前缀。一旦学生走到 teacher 不会走的状态，固定轨迹的监督可能无法覆盖。

**OPD 的顺序**：

```text
学生 πθ 自己生成前缀（rollout）
  → 在每个学生真实访问的 prefix s_t = (x, ŷ_<t) 上
  → teacher πT 给 next-token 分布 q_t(·)
  → 学生在自己的状态上匹配 q_t（或接受 teacher 的反馈）
```

它结合了 on-policy RL 的“状态分布对齐”和 KD 的“dense 监督”。相关公开工作包括 GKD（On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes）和 Thinking Machines 的 OPD 文章；具体目标/实现要对照论文与框架。

### 9.2 统一符号

- prompt $x$；学生采样出的 response $\hat y=(\hat y_1,\dots,\hat y_T)$。
- prefix $s_t=(x,\hat y_{<t})$；学生分布 $p_t(v)=\pi_\theta(v\mid s_t)$；教师分布 $q_t(v)=\pi_T(v\mid s_t)$。
- $V$：共享词表。标准 token-level OPD 通常要求学生与 teacher tokenizer/词表一致；不同 tokenizer 要做映射或用序列级目标/文本级教师。

### 9.3 Full-vocabulary OPD

在每个学生前缀上，对整张词表计算 **reverse KL**：

$$
D_{\mathrm{KL}}(p_t\|q_t)=\sum_{v\in V}p_t(v)
\big[\log p_t(v)-\log q_t(v)\big]
$$

$$
L_{\text{full}}=\mathbb{E}_{x,\;\hat y\sim\pi_\theta}\left[\sum_{t=1}^{T}
D_{\mathrm{KL}}(p_t\|q_t)\right]
$$

- 它给出每个位置的整张分布信息：teacher 支持但学生低估的 token、学生过度自信但 teacher 不支持的 token、以及低概率但仍有信息的候选。
- 成本：若直接保留所有位置的完整 logits/log-probs，中间张量约为 $O(B\times T\times |V|)$，即使分块也有更高 teacher 推理、通信与 softmax 成本。
- 注意这是 reverse KL（mode-seeking）：它会压学生分布中 teacher 不支持的质量，倾向于集中在 teacher 的模式上；与 forward KL 的行为不同。

### 9.4 Sampled-token OPD：一个 token 的估计

学生按 $p_t$ 采到 $\hat y_t$，只计算：

$$
\ell_{\text{sample},t}=\log p_t(\hat y_t)-\log q_t(\hat y_t)
$$

因为 $\hat y_t\sim p_t$：

$$
\mathbb{E}_{\hat y_t\sim p_t}\big[\log p_t(\hat y_t)-\log q_t(\hat y_t)\big]
=\sum_v p_t(v)\big[\log p_t(v)-\log q_t(v)\big]
=D_{\mathrm{KL}}(p_t\|q_t)
$$

所以它是 full reverse KL 的**单样本无偏估计**（在固定前缀/固定 $p_t$ 的意义下），但方差更大：这次抽到哪个 token 决定看到哪部分 teacher 信号。

**Policy-gradient 写法**：很多 OPD 实现把“teacher 比学生更支持采样 token”作为奖励：

$$
a_t=\operatorname{sg}\big[\log q_t(\hat y_t)-\log p_t(\hat y_t)\big],
\qquad
L_{\text{PG}}=-\sum_t a_t\log p_t(\hat y_t)
$$

这里 $\operatorname{sg}$ 是 stop-gradient。若 $q_t(\hat y_t)>p_t(\hat y_t)$，则 $a_t>0$，最小化 $L$ 会提高该 token 概率；反之降低。对固定的前缀，这个 policy-gradient 形式的期望梯度与本地 reverse KL 的梯度一致（可自行展开验证）。**为什么不能直接对 $\log p_t(\hat y_t)-\log q_t(\hat y_t)$ 做普通监督 backprop？** 因为采样 token $\hat y_t$ 依赖当前参数；若把 $\hat y_t$ 当固定 target 求导，期望 $\mathbb{E}[\nabla\log p_t(\hat y_t)]=0$，并没有朝 KL 下降的方向产生系统信号。它的**值**的期望是 KL，不代表把样本当固定标签求导就是 KL 的梯度。这是 OPD 实现里最容易混淆的点之一。

**两个额外边界**：

1. 上述无偏性是“把前缀视作给定”的局部结论；学生生成的前缀分布本身也随 $\theta$ 改变，完整 on-policy 目标还有状态分布项。工程实现用 token-level/sequence-level policy gradient 近似处理这一层，具体以论文/框架为准。
2. 批量实现中可能用 old-policy rollout、importance sampling、不同 temperature/采样参数；这些会改变估计器与方差，不能直接套用“on-policy 无偏”的结论。

### 9.5 一个手算例子

词表三个 token：A、B、C。学生 $p=[0.60,0.30,0.10]$，教师 $q=[0.30,0.60,0.10]$。

- 若学生采到 A：$\ell=\log(0.60/0.30)=\log2\approx+0.693$；用 PG 写法，$a=\log(0.30/0.60)=-0.693$，梯度会降低 A。
- 若采到 B：$\ell=\log(0.30/0.60)=-0.693$；$a=+0.693$，提高 B。
- 若采到 C：$\ell=0$。
- Full KL：$0.6\log(0.6/0.3)+0.3\log(0.3/0.6)+0.1\log1\approx0.208$。单次采样只看到 +0.693 / −0.693 / 0 中的一个；按 $p$ 反复采样，期望才回到 0.208。

**两 prefix 例子**：学生生成 `A → C`，第 1 步 $p(A)=0.6,q(A)=0.3$（压低 A），第 2 步（prefix=A）$p(C)=0.1,q(C)=0.2$（提高 C）。OPD 不会因为第 1 步错了就丢掉第 2 步 prefix；它仍在学生真实访问的状态上给信号。

### 9.6 Top-k 与其他近似

- **student top-k reverse KL**：只在学生 top-k 上算 $D_{\mathrm{KL}}$，需要重归一化集合内概率；丢掉了集合外质量，是近似。
- **teacher top-k forward KL**：只在 teacher top-k 上算 forward KL；常因推理服务能返回 sampled token 与 teacher top-k log-prob 而被采用。它是 forward KL 近似，不是 reverse KL；两者行为（mode-covering vs mode-seeking）不同，不能混称。
- 其他：chunked full KL、稀疏/分层词表、representation-level distillation、多 teacher 聚合等。
- 结构化输出/不同 tokenizer：可作为序列级监督或文本级 teacher 信号处理，但不要假设 token 一一对应。

**实现提醒**：如果同时启用 teacher top-k 分布 loss 与 sampled-token policy gradient，先确认两者是否在优化同一目标、梯度方向是否互相抵消；公开文档中也有“不要在不理解信号时同时打开”的提醒。具体开关以框架版本文档为准。

### 9.7 OPD 什么时候有效、什么时候失效

一篇 2026 年的 OPD 机制研究（见来源）报告了两个经验条件：学生与教师的 thinking pattern 要可兼容；即使教师分数更高，也要给学生提供其尚未掌握的新信息。该研究还观察到成功 OPD 往往伴随高概率 token overlap 的逐步增加，并讨论了长轨迹下的成本/退化。这些是特定研究下的观察，不是普适定理，但提示了诊断维度：

- **overlap ratio**：student 与 teacher 的 top-k token 集合交集比例；
- **overlap-token advantage**：交集 token 上 teacher 相对学生的方向性信号；
- **student/teacher entropy 与 entropy gap**；
- **token position / trajectory depth**：长轨迹后段的 loss、reward、成功率是否退化；
- **response length、截断率、top-k coverage、最终任务指标**。

常见失败：

1. **教师更强但没新信息**：同家族、同数据/配方下，teacher 分布可能与学生太接近，分数高不代表 token 级信号有可迁移信息。
2. **思维模式不兼容**：学生偏好的 prefix 与 teacher 高概率支持区域不重叠，token 级拉不动；可考虑 off-policy cold start、teacher-aligned prompt selection、先 SFT/response distillation 缩小 gap。
3. **长轨迹后段信号退化**：错误/不确定性沿轨迹累积，局部监督可能越来越不可靠。
4. **entropy mismatch**：学生与 teacher 在同一 prefix 的不确定度差太大，更新可能处于不利几何。
5. **不匹配的 tokenizer/词表/模板**：把不同 id 或不同 chat template 的 log-prob 对齐，信号直接错位。

### 9.8 OPD 与其他方法比较

| 方法 | 训练状态 | 反馈 | 主要优点 | 主要问题 |
|---|---|---|---|---|
| SFT | 固定示范 prefix | target token | 简单稳定、冷启动 | 状态分布不一致、exposure bias |
| 普通 KD | 通常教师/固定轨迹 | teacher token 分布或响应 | dense、便宜 | 学生未必访问这些 prefix |
| OPD | 学生自己生成 prefix | teacher next-token 分布 | 状态对齐 + dense | 需 teacher 服务/兼容性；长轨迹退化；成本 |
| RLVR | 学生自己生成 prefix | 终局规则/验证 reward | 可探索、直接优化结果 | 稀疏、credit assignment 难、reward hacking |
| RLHF（PPO 等） | 学生在线 rollout | learned RM / 人工偏好 | 可优化开放/主观目标 | RM 偏差、工程重、reward hacking |

**选型**：如果目标是“把强 teacher 的行为迁到学生自己的错误前缀上”，且 teacher 可提供分布、tokenizer 对齐、有足够预算，OPD 很自然；如果已经有可靠 verifier 且需要探索新解法，outcome RL 更直接；如果只有固定示范，先 SFT/response distillation，再考虑 OPD/RL。常见组合是“冷启动 SFT/off-policy KD → OPD → outcome RL”，但不是固定流水线。

### 9.9 常见追问与坑

- **OPD 是“只让学生模仿教师答案”吗？** 不是；学生先自己生成，教师在其 prefix 上给分布/反馈；它仍然由学生探索状态。
- **single-token 无偏，为什么还不稳定？** 无偏指对 KL 值的期望；单次方差大，长序列上误差累积，低 overlap/后段 mismatch 还会放大。
- **stop-gradient 加在哪？** 加在 reward 项（teacher-student log-prob 差）上；若让梯度穿过 reward 的 `log p`，优化方向会变。具体实现是 policy-gradient 还是直接 full KL，要明确路径。
- **teacher 的 logits 怎么拿？** 需要 teacher serving 能返回 log-probs/logits；若只返回 top-k，则只能做 top-k 近似。成本包括 teacher forward、传输与显存。
- **full-vocab 太贵怎么办？** 先确认是否真的需要全分布；可尝试 top-k、sampled、chunked KL、缩短轨迹、独立 teacher server、representation-level distillation；每种近似都要说明丢掉的信息。
- **OPD loss 降了但能力不涨？** 先查 teacher 是否提供新信息、overlap/entropy gap、后段位置 loss、prompt 分布和最终评测；不要只看 loss。

## 10. 方法对比与选型

### 10.1 一张总表

| 方法 | 数据/状态 | 在线 rollout | 显式 RM | Critic | 更新粒度 | 约束/锚点 | 典型用途 | 主要风险 |
|---|---|---|---|---|---|---|---|---|
| SFT | 固定示范 | 否 | 否 | 否 | token | 无（或早期停止） | 格式、协议、冷启动 | 覆盖不足、exposure bias、模仿错误 |
| DPO | 固定偏好对 | 否 | 否 | 否 | sequence（token log-prob 求和） | 冻结 reference（隐式 KL） | 高质量 pair、开放偏好 | pair 噪声、长度偏差、离线分布 |
| PPO | 当前 policy rollout | 是 | 常见（RM/verifier/环境） | 是 | token（GAE） | old ratio clip + reference KL | 长时序、多轮环境、通用 RLHF | critic/GAE 不稳、工程重、reward hacking |
| GRPO | 每 prompt $G$ 条 rollout | 是 | 可选（RM/verifier） | 否 | token + group advantage | old ratio clip + 可选 KL | 可验证、多采样任务 | 零方差组、credit 粗、rollout 成本 |
| DAPO | 同 GRPO（长 CoT） | 是 | 可选 | 否 | token（total-token mean） | 解耦 clip + 动态采样 + overlong shaping | 长 CoT 大规模 RLVR | 配方耦合、采样成本、过滤偏差 |
| GSPO | 同 GRPO/组采样 | 是 | 可选 | 否 | sequence ratio/clip | sequence clip + 可选 KL | 长序列、MoE、sequence reward | 细粒度 credit 变弱、实现差异 |
| OPD | 学生 rollout prefix + teacher 分布 | 是（学生前缀） | 否（teacher 是信号源） | 否 | token/sequence | teacher 分布 / 可选 KL/任务 reward | 能力迁移、修 exposure bias | teacher 兼容性/新颖性、成本、长轨迹退化 |

### 10.2 选型先问五个问题

1. **反馈是什么？** 固定示范、偏好 pair、可验证结果、学习型 RM、教师 token 分布，还是多轮环境回报？
2. **反馈何时得到？** 每 token、每 step、整条 response，还是 episode 结束？
3. **需要探索吗？** 现有数据已覆盖目标行为时 SFT/DPO 可能够用；需要发现新解法或覆盖当前策略错误状态时，在线方法更自然。
4. **状态分布重要吗？** 学生会不会走到 teacher/训练数据不会走的前缀？多轮工具/环境是否重要？
5. **预算与稳定性如何？** rollout、critic、RM、teacher、人工标注各花多少 GPU/钱/时间？团队能否承担在线训练的复杂度？

**场景 → 优先考虑**：

| 场景 | 优先 | 先验证 |
|---|---|---|
| 只有高质量示范和格式要求 | SFT | 覆盖、错误示范、response mask、模板 |
| 有可靠 chosen/rejected pair，在线评分贵 | DPO | pair 一致性、reference、长度偏差、离线分布 |
| 数学/代码/结构化输出有可靠 verifier | GRPO / DAPO / GSPO | reward 可分辨性、零方差、长度/截断、group size |
| 多轮工具/环境，需逐步 credit | PPO（或带环境奖励的 GRPO） | critic/GAE、环境重置/幂等、reward 设计 |
| 学生走到 teacher 不会走的状态 | OPD | tokenizer 对齐、overlap、teacher 新信息、长轨迹 |
| 整条答案 reward、长序列 ratio 噪声大 | GSPO | sequence reward 粒度、MoE 路由、消融 |
| 长 CoT、熵坍塌、全对/全错 group | DAPO 配方 | dynamic sampling 过滤率、长度、熵 |

**选型不是“越新越好”**：算法名不构成结论。用小规模 matched ablation（固定 base、数据、reward、采样预算、最大长度、评测，只改一个因素）验证；记录代码版本、数据版本、tokenizer/chat template、seed、rollout 参数与有效样本数。

### 10.3 常见组合

- `base → SFT 冷启动 → 偏好优化（DPO/PPO）→ 在线 RL（verifier）`
- `base → SFT → response/off-policy distillation → OPD → outcome RL`
- `SFT → 多轮 agent SFT → 环境 RL（PPO/GRPO）→ 偏好/安全微调`
- `SFT → 多个候选生成 + verifier 打分 → 构造 pair → DPO`（离线、便宜；也可迭代重采样）

没有一条是唯一正确顺序；取决于当前最可靠、最便宜的监督信号和需要探索的程度。

### 10.4 什么时候“不要”用某种方法

- **只有唯一标准答案、没有偏好或 verifier**：先 SFT；硬造 pair 可能引入噪声。
- **reward 没有方差或与目标不相关**：先修 reward/数据，换算法不会凭空创造信息。
- **只有一条 rollout/prompt**：GRPO 组内基线不成立；考虑 PPO critic、RLOO、REINFORCE baseline 或增大采样。
- **reward 是 token/步骤级且可靠**：sequence-level GSPO 可能抹平信息；token-level 方法可能更合适。
- **在线成本无法承担或无法安全执行工具**：先离线 SFT/DPO/蒸馏；不要为了“在线 RL”上复杂系统。
- **任务很短、reward 稠密、group 方差已很大**：DAPO 的 long-CoT 配方未必有收益。

---

## 11. 数据、Reward 设计与评测

### 11.1 数据形态

| 数据 | 最小字段 | 用途 | 关键风险 |
|---|---|---|---|
| 示范 SFT | prompt、target response、来源/许可 | 格式、行为冷启动 | 噪声示范、覆盖不足、模板不一致 |
| 偏好 pair | prompt、chosen、rejected、rubric/来源 | DPO、RM | 长度/风格偏差、pair 噪声、过时 |
| 可验证任务 | prompt、参考结果、verifier 规则、测试 | GRPO/DAPO/PPO | verifier 漏洞、解析失败、泄漏 |
| 过程/步骤标签 | prompt、步骤、步骤标签/来源 | PRM、process reward | 标注贵、标准限制新解法 |
| 教师分布/轨迹 | prompt、teacher response/logits、tokenizer | KD/OPD | tokenizer 不匹配、teacher 无新信息、成本 |
| 评测集 | 固定输入、gold、rubric、版本 | 回归与门禁 | 污染、过拟合、分布漂移 |

**偏好 pair 怎么造**：

1. 同一 prompt、同一上下文下生成多个候选（不同 checkpoint/温度/模型/工具结果）；
2. 用 rubric 比较内容正确、helpful、安全、风格等；允许 tie/both-bad/不可判定；
3. 控制长度、格式、信息量，避免“更长/更自信”成为捷径；
4. 双人标注 + 仲裁，报告一致性；rubric 不清先改 rubric，不要继续堆标注；
5. 保存 provenance（谁标、何时、rubric 版本、模型/数据版本）和失败原因；
6. 用 verifier 预筛可以降成本，但注意 proxy 偏差；人工/模型 judge 抽样校准。

**数据切分**：按 speaker/customer/conversation/时间/来源分组，避免相邻 turn、同脚本、同模板泄漏；训练/验证/测试/回归集分开；对评测集做近重复检查（文本 n-gram、embedding、perceptual/音频指纹等）。

### 11.2 Reward 设计的四个检查

1. **相关性**：高 reward 是否真的对应最终任务成功/用户价值？
2. **可分辨性**：同组回答是否有非零方差，能区分好坏？
3. **尺度**：各维度是否归一化、是否会互相支配？权重是否可解释？
4. **抗投机**：能否通过长度、格式、关键词、重复、工具滥用、parser 漏洞拿分而不解决问题？

**多目标 reward**：常见有 correctness、format、safety、grounding、tool success、latency 等。不要只写“加起来就是总 reward”：

$$
R=\sum_k w_k R_k
$$

需要说明每项是否归一化、是否按 group 标准化、是否有硬门槛、失败时如何记录。安全/关键回归通常应作为约束/硬 gate，而不是可被其它分抵消的小权重；保留 reward 向量用于诊断，不要只留一个总分。

**Verifier 的工程边界**：

- exact match 要处理空白、大小写、等价表达式、单位、解析失败；
- 代码 reward 要隔离执行环境，限制时间/内存/网络/文件系统；防提示注入和越权；
- parser 失败与答案错误分开统计，否则训练会学会绕 parser；
- 训练 reward 与最终 eval 尽量独立，避免把 verifier 过拟合当成能力提升；
- 多轮 agent 的 reward 要绑定环境状态、工具结果与权限上下文；重试/幂等/超时都会影响 reward 语义。

### 11.3 评测：训练 reward 之外的独立证据

**核心原则**：训练 reward 是优化目标，独立评测是证据；二者要分离。至少同时看：

- **任务指标**：exact match、pass@k/avg@k、单元测试通过率、结构化字段准确率、任务成功率、工具参数/执行成功率、人工/业务指标；
- **过程与格式**：格式解析通过率、工具调用合法性、截断率、长度分布、重复率、拒答/安全；
- **稳定性/训练健康**：KL、entropy、clip fraction、ratio 分布、grad norm、value loss（PPO）、zero-variance group 比例、OPD overlap/entropy gap；
- **分层切片**：语言、难度、长度、题型、领域、风险类型；看总体平均之外的 worst slice；
- **多次采样**：单次 greedy 与多次采样；pass@k 与 avg@k 都看；
- **置信区间/方差**：小样本评测要报告 bootstrap CI 或至少多次 seed 的波动，避免被噪声“提升”骗；
- **人工/盲评**：关键质量、安全、自然度用盲评与一致性；自动 judge 只作规模化筛选；
- **污染与泄漏**：训练/评测近重复、benchmark 污染、prompt 泄漏；用新鲜/隐藏集或动态题验证。

**pass@k 与 avg@k**（代码/数学常用）：对每题采样 $n$ 条，$c$ 条正确，无偏的 pass@k 估计为：

$$
\operatorname{pass@}k=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

它衡量“至少一条正确”的概率；avg@k 是多次采样的平均正确率。两者回答的问题不同：pass@k 适合“多试几次能否解出”，avg@k 更接近单次期望；不要只报一个数或只报训练 reward。

**LLM-as-a-judge**：可规模化，但有位置偏差（偏爱先/后出现的答案）、长度/verbosity 偏差、自我偏好、推理能力限制；成对比较时随机交换顺序，控制长度，使用明确 rubric，抽样与人工 gold 校准，定期换 judge/对抗集。judge 不是 ground truth；安全/关键决策保留人工。

**离线涨、线上不涨**：查数据泄漏/分布差异/指标与业务目标不一致/评测过拟合/线上延迟或交互把收益吃掉；先确认离线指标能预测线上，再做 canary。反过来，线上涨也要看是否以安全/成本/长尾为代价。

### 11.4 常见追问与坑

- **评测集多大？** 取决于任务方差与要检测的效应；小集容易噪声大；分层后每格样本更少，要报告 CI/样本数。
- **为什么不能只用 reward？** reward 是 proxy，可能被 hack；训练集/评测集同源时更危险。
- **SFT 只看 loss 行吗？** 不行；loss 是教师强制下的 token 似然，不直接等于生成质量/任务成功率。
- **“pass@k 高”说明模型强吗？** 只说明多次尝试里有一次成功；还要看 avg@k、成本、延迟与失败模式。
- **如何做 reward audit？** 抽样高 reward/低 reward/边界样本，人工看是否真的成功；统计 reward 与长度、格式、重复、工具调用的相关性；找 shortcut 并修数据/verifier。

---

## 12. 训练工程：从配置到 optimizer step

### 12.1 先分清 step 与 batch

- **micro-batch**：单卡一次 forward/backward 的样本数。
- **gradient accumulation**：累积多少个 micro-step 才做一次 optimizer step。
- **data-parallel world size**：参与数据并行的进程/GPU 数。
- **global batch**：一次 optimizer step 覆盖的总样本数。
- **rollout generation batch**：一次采样产生多少 completion；在 GRPO 里还要除以每 prompt 的 $G$ 才是 prompt 数。
- **step / epoch / iteration**：optimizer step、对数据集的一遍遍历、rollout-更新轮次不是一回事；不同框架命名不同。

普通数据并行：

$$
\text{global batch}=\text{per-device batch}\times\text{world size}\times\text{grad accumulation}
$$

GRPO/DAPO：

$$
\text{completion batch}=\text{per-device batch}\times\text{world size}\times\text{grad accumulation},
\qquad
\text{prompt groups}=\frac{\text{completion batch}}{G}
$$

**例子**：64 卡、每卡 micro-batch 1、accumulation 4、$G=8$ → 一次 optimizer step 名义上是 $64\times1\times4=256$ 条 completion，即 $256/8=32$ 个 prompt；每个 global micro-step 64 条 completion，共 4 个 micro-step。注意：不同实现可能把 generation batch 与 train batch 分开；dynamic sampling 会改变有效 prompt 数；日志里的 completion 数、prompt 数、optimizer step 不是同一量。

### 12.2 Rollout 与训练如何对齐

一次在线 update 至少要回答：

```text
这批 response 是哪个 checkpoint / 采样参数生成的？
当前 actor 计算 new log-prob 时是哪份权重？
old log-prob 是否来自同一份 rollout policy、同一 tokenizer/模板？
reference log-prob 来自哪份冻结模型？
rollout engine 何时、如何同步新权重？
```

常见错误：

- actor 更新了，但 rollout engine 还在用旧权重；stale 数据使 ratio 偏移；
- `old_log_prob` 与 response 的生成配置不一致（temperature/top-p/chat template/tokenizer 版本不同）；
- reference policy 被误更新，KL 失去锚点；
- prompt token 没 mask、padding mask 错、EOS/截断处理不一致；
- 把 `num_ppo_epochs` 这类字段直接当成实际 inner update 次数；要看执行代码与 `num_iterations`。

**Colocate 不等于共享权重**：训练和 vLLM 等 rollout engine 即使共享同一批 GPU，optimizer step 后仍需把权重同步到 engine；同步方式（全量/分片/分组）影响峰值显存与停顿。异步/流水线 rollout 能提高吞吐，但会引入 staleness；要限制过期程度、用 importance ratio 修正并监控。

### 12.3 Loss 聚合与 mask

同样的 per-token loss，至少有三种常见汇总：

```text
token-mean：所有有效 token 的总 loss / 有效 token 总数
sequence-mean：每条 response 先对有效 token 平均，再对 response 平均
sequence-sum：每条 response 的 token loss 求和，再对 response 平均
```

- 分母是有效 token 数还是最大长度？prompt/padding 是否 mask？group 内先平均还是 batch 内统一平均？advantage 是 token 级还是整条 response 共享？这些直接改变长短回答、截断回答的梯度权重。
- **GRPO 的 1/|o_i| 与 DAPO 的 total-token 归一化**是不同选择；没有绝对正确，但必须知道自己在用哪个。
- **mask 错了会怎样**：把 prompt/padding 当动作，会污染 log-prob、KL、ratio、advantage 与长度归一化；在 DPO 里还会让 chosen/rejected 的比较失真。
- 截断/最大长度：硬截断会制造“永远学不会结尾”或“循环到上限”的样本；记录截断率、长度分位、reward–length 相关性。

### 12.4 并行、ZeRO 与通信

| 层级 | 参数 | 梯度 | 优化器状态 | 直觉 |
|---|---|---|---|---|
| ZeRO-0 / DDP | 每卡复制 | 每卡复制 | 每卡复制 | 只做数据并行 |
| ZeRO-1 | 复制 | 复制 | 分片 | 先省 Adam 状态 |
| ZeRO-2 | 复制 | 分片 | 分片 | 再省梯度 |
| ZeRO-3 | 分片 | 分片 | 分片 | 三类状态都分片；计算时按需 all-gather |

- **ZeRO-3** 不是让每张卡只算自己那一片网络：每层计算前要 all-gather 完整参数，backward 后 reduce-scatter 梯度，各 rank 用本地 optimizer state 更新自己的分片；通信换显存。
- **Offload** 是把参数/优化器状态放到 CPU/NVMe，属于另一个维度，不是“ZeRO-4”。
- **collectives**：all-gather（收集分片拼完整）、reduce-scatter（归约后按片分发）、all-reduce（归约并复制给所有 rank）、broadcast（一个发给所有）、barrier（同步）。DDP 用 all-reduce 同步梯度；ZeRO-2/3 用 reduce-scatter。
- **并行方式**：数据并行（复制模型、切数据）、张量并行（切层内矩阵）、流水线并行（切层）、专家并行（MoE 专家）、上下文并行（长序列切分）。训练与推理的并行选择不同；TP 跨机通常通信太贵，PP 有 bubble。
- **训练显存**：参数、梯度、Adam 一/二阶动量、激活、通信/临时 buffer、master weights。混合精度、梯度检查点、ZeRO/FSDP、offload 都是时间/通信/显存之间的交换；gradient accumulation 不等于前几个 micro-step 没有通信，具体看框架。

### 12.5 Agentic RL 与多轮环境

多轮工具调用/环境交互会把训练边界从“文本 reward 函数”扩展到：

- 环境 reset、状态初始化、可复现的 episode；工具调用的幂等/超时/重试；
- 工具错误、部分失败、拒答/权限拒绝如何进入 reward 与轨迹；
- 多轮 credit assignment（终局成功但中间步骤错？过程奖励？）；
- 轨迹长度、工具调用次数、延迟与成本约束；
- 安全：沙箱、网络/文件权限、prompt injection、不可逆操作；
- 数据记录：tool trace、状态快照、环境版本、随机种子；否则无法复现与定位。

这些工程问题不解决，算法层面的 GRPO/PPO 很难稳定；面试里能主动讲这些，比背公式更能体现“能落地”。

### 12.6 训练异常诊断表

| 现象 | 优先怀疑 | 第一项检查 |
|---|---|---|
| reward 上升但独立评测下降 | reward hacking / 数据泄漏 / 指标不一致 | 抽查高 reward 样本、reward 分项、长度/格式相关性、评测污染 |
| entropy 快速接近 0 | clip 上界、reward 尺度、KL 太小、数据重复、LR 太大 | ratio/entropy/长度/重复率曲线 |
| KL 或 ratio 爆炸 | old/ref/logprob 对齐、模板、学习率、reward scale、stale rollout | 同一 token 的 old/new/ref log-prob；同步与 mask |
| 所有 group advantage 为 0 | reward 饱和、全对/全错、$G$ 太小 | 分组 reward 直方图，all-one/all-zero 分开统计 |
| 长回答 reward 更高 | 长度泄漏、loss aggregation、截断策略 | reward–length 相关、截断率、长度分布 |
| PPO value loss 爆炸 | critic 学不动、reward scale、GAE mask/bootstrap | value/return 对齐、GAE mask、value clip、critic LR |
| OPD loss 降但能力不涨 | teacher 无新信息、模式不兼容、后段退化 | overlap、entropy gap、按位置 loss、prompt 来源 |
| 训练很慢 | rollout / teacher forward / 通信 / 长尾长度 | profile：生成占比、GPU idle、序列长度、teacher QPS |
| 离线评测涨但线上不涨 | 泄漏、分布差、指标不预测业务、延迟/交互抵消 | 新鲜 holdout、slice、canary、trace 对照 |

诊断原则：一次只改一个因素，保留可复现 baseline；不要同时改 reward、LR、clip、batch 和长度后把结果归因给某一项。

### 12.7 可复现与实验记录

每个 run 至少记录：代码 commit、模型 checkpoint、数据版本/哈希、tokenizer/chat template、硬件、rollout engine 与采样参数、seed、有效 prompt/completion 数、最大长度、reward/verifier 版本、评测集与解码参数。seed 不保证分布式 GPU 逐 bit 可复现；但缺少元数据的曲线无法解释，也无法复现。

---

## 13. 高频问答 26 题（遮住答案口述）

1. **SFT、DPO、PPO 的根本区别？** 先看数据与状态分布：SFT 模仿固定示范；DPO 优化固定偏好对的相对 margin；PPO 用当前 rollout、reward 与 advantage 在线更新。
2. **$\pi_{\text{old}}$ 和 $\pi_{\text{ref}}$ 是一回事吗？** 不是。old 是当前这批 rollout 的采样快照，用于 ratio 分母；ref 是冻结的行为锚点，用于 KL/偏好约束。
3. **PPO 的 ratio 为什么需要 old policy？** 因为样本是旧策略采的；ratio 衡量当前策略相对采样分布改了多少，也是 clipping 的参照。没有 old 就没有 importance ratio。
4. **PPO 的 clip 为什么能限制更新？** 正 advantage 时 ratio 超过 $1+\epsilon$ 不再增加目标；负 advantage 时低于 $1-\epsilon$ 不再增加目标。它是 surrogate 的收益饱和，不是硬约束；仍需监控 KL/entropy。
5. **GAE 是什么？** 用 critic 的 TD 残差按 $(\gamma\lambda)^l$ 加权求和，折中 bias 与 variance；需要 value function 与终止状态处理。
6. **Critic 预测什么，和 reward model 的区别？** critic 预测当前 prefix 的未来 return；RM 评完整回答。critic 一次 batched forward 可输出所有位置 value；不是串行 T 次。
7. **GRPO 为什么可以不用 critic？** 同一 prompt 采多条回答，用组内 reward 均值/标准差构造相对 advantage，均值充当 baseline；代价是零方差组、粗 credit 和 rollout 成本。
8. **GRPO 和 PPO 是完全不同算法吗？** 不是；都使用 rollout、old-policy ratio、clipping；主要差别是 advantage/baseline 来源与 rollout 组织。GRPO 不是“没有 baseline”。
9. **DAPO 四项技术各修什么？** Clip-Higher 防熵坍塌/探索受限；Dynamic Sampling 去零方差组；Token-Level Loss 修长度聚合；Overlong Shaping 修截断奖励噪声。
10. **GSPO 改了什么？长度归一化为什么？** 把 importance ratio 从 token 级改为整条 response 的几何平均（sequence ratio），并在 sequence 层 clipping；避免原始序列概率比随长度指数放大/缩小，平均局部路由扰动。
11. **DPO 为什么不需要 reward model？** 在 KL 约束 RL 与 Bradley–Terry 假设下，最优策略的 reward 可写成相对 reference 的 log-ratio；代入偏好差后配分函数抵消，得到 pairwise loss。它仍依赖偏好标签和 reference。
12. **DPO 的 $\beta$ 怎么理解？** 在 KL 目标中是 KL 权重；在 DPO loss 中缩放 chosen−rejected 的相对 margin，也改变梯度尺度。不要简单说“越大越保守”，也不要和 PPO 的 KL 系数直接类比；以公式与评测为准。
13. **DPO 在什么情况下不如在线 RL 自然？** 需要探索、当前策略会到达 pair 未覆盖的新状态、可验证 reward 可持续给分、多轮工具/环境、或需要优化绝对结果而非相对排序时。
14. **OPD 和普通 KD 有什么区别？** 普通 KD 常在 teacher 生成/固定轨迹上监督；OPD 让学生先自己生成 prefix，再让 teacher 在 student-visited states 上给分布，减少 exposure bias。
15. **OPD 的 sampled-token 和 full-vocab 有什么区别？** single-token 只看实际采到的 token，是本地 reverse KL 的单样本无偏估计，便宜但方差大；full-vocab 对整张词表算 $D_{\mathrm{KL}}$，信号密集但有 $B\times T\times |V|$ 成本。
16. **OPD 里 stop-gradient 加在哪？为什么？** 加在 teacher−student log-prob 差构成的 reward 上；直接对采样 token 的 `log p - log q` 做普通 backprop，期望梯度为 0，并不等于 KL 梯度。另注意前缀分布依赖 θ 的完整 on-policy 目标仍有状态分布项。
17. **OPD 的 teacher 越强越好吗？** 不一定。需要 thinking-pattern 兼容、tokenizer/模板对齐、提供学生尚未掌握的新信息；还要看 overlap、entropy gap、长轨迹后段退化与成本。
18. **reward 上升但模型变差，先查什么？** reward hacking / 数据泄漏 / 指标不一致；查 reward 分项、长度/格式/重复、独立 held-out、人工盲抽、verifier 漏洞、污染。
19. **entropy 快速下降或 KL 爆炸怎么办？** 查 clip 上界、reward 尺度、KL 系数、学习率、重复数据、stale rollout、old/ref/log-prob/模板对齐；一次只改一个因素。
20. **组内 reward 全相同怎么办？** 先分 all-correct 与 all-wrong；检查 reward 可分辨性/难度/采样；考虑 dynamic sampling、课程、细粒度 reward、其它 baseline；多训几轮不会创造缺失信号。
21. **token-mean 和 sequence-mean 有什么影响？** 前者让有效 token 共同决定分母，长回答权重更大；后者每条 response 等权。长 CoT、截断率、reward–length 相关性会因此改变。
22. **GRPO 的 global batch 怎么算？** completion batch = per-device batch × world size × accumulation；prompt groups = completion batch ÷ G。日志里的 completion、prompt、micro-step、optimizer step 要分开确认。
23. **KL 加在 reward 还是 loss？** 两者都是实现选择；必须说明 reference、系数、逐 token 还是序列级、是否 detach；不要同时打开两条 KL 却不清楚各自作用。
24. **RLHF、RLAIF、RLVR、PPO、GRPO 是什么关系？** 前三者是反馈来源/范式（人类、AI、可验证奖励）；PPO/GRPO 是更新 policy 的算法。RLVR 不是 optimizer。
25. **Process reward 一定比 outcome reward 好吗？** 不一定。过程监督 credit 更细，但标注贵、标准可能限制新解法、错误过程标签会误导；outcome 便宜可扩展但稀疏。看任务、预算与验证器可靠性。
26. **怎么选算法？** 按反馈形态、反馈时机、是否需要探索、状态分布重要性、预算/稳定性五个问题；做 matched ablation；不要按“先进程度”选。

---

## 14. 口述模板、公式卡与面试红线

### 14.1 30 秒版本

- **SFT**：在固定示范前缀上提高目标 token 的似然，负责格式和冷启动；不探索、不利用 reward，容易有 exposure bias。
- **PPO**：在线 actor–critic；policy 采 rollout，critic/GAE 给 advantage，用 old/new ratio 的 clipped surrogate 控制更新，并加 KL 锚 reference；通用但重。
- **DPO**：在固定 chosen/rejected 对上优化相对 reference 的 log-prob margin；省掉 RM、critic、在线 rollout，但依赖 pair 质量与覆盖。
- **GRPO**：同 prompt 采 $G$ 条，用组内 reward 统计做 baseline，省掉 critic；零方差组没信号、credit 粗。
- **DAPO**：面向长 CoT 的 GRPO 配方：Clip-Higher、Dynamic Sampling、Token-Level Loss、Overlong Shaping。
- **GSPO**：长度归一化的 sequence likelihood ratio + sequence clipping，让更新粒度对齐 sequence reward，常用于长序列/MoE 稳定性。
- **OPD**：学生自己 rollout，teacher 在学生 prefix 上给 next-token 分布；dense 监督 + 状态对齐，但依赖 teacher 兼容性/新颖性与预算。

### 14.2 60–90 秒综合

> 我不会先按“新旧”给算法排名，而会先看反馈和状态分布。SFT 在固定示范上学 target token，稳定但有 exposure bias；DPO 在固定偏好对上学 chosen 相对 rejected 的 margin，适合高质量离线偏好；PPO/GRPO/DAPO/GSPO 都依赖当前或接近当前策略的 rollout，适合探索和在线 reward。PPO 用 critic/GAE，GRPO 用同题组内统计省掉 critic；DAPO 在长 CoT 上修熵坍塌、零方差组、长度聚合和截断噪声；GSPO 把 ratio/clip 提到 sequence 层。OPD 走另一条路：学生仍在线采样，但反馈是 teacher 在 student prefix 上的分布，因此比 RLVR 密集、比固定 KD 更贴近学生状态。工程选型还要看 reward 能否验证、group 是否有方差、teacher/tokenizer 是否对齐、rollout/critic/teacher 的算力成本，以及独立评测是否真的随训练 reward 提升。

### 14.3 公式最小卡

```text
SFT:            L = -Σ_t log πθ(y_t | s_t)

PPO/GRPO ratio: r_t = exp(logπθ(y_t|s_t) - logπold(y_t|s_t))
Clipped:        J = min(r_t A_t, clip(r_t, 1-ε, 1+ε) A_t)
GAE:            δ_t = r_t + γV(s_{t+1}) - V(s_t)
                A_t = Σ_l (γλ)^l δ_{t+l}

GRPO advantage: A_i = (R_i - mean_group(R)) / (std_group(R) + ε)
DPO:            L = -log σ(β[(logπθ(yw)-logπref(yw)) - (logπθ(yl)-logπref(yl))])
GSPO:           s_i = exp((1/|o_i|) Σ_t log(πθ(o_it|·)/πold(o_it|·)))
OPD full:       D_KL(p_t||q_t) = Σ_v p_t(v)[log p_t(v) - log q_t(v)]
OPD sampled:    ℓ_t = log p_t(ŷ_t) - log q_t(ŷ_t),  E_{ŷ_t~p_t}[ℓ_t] = D_KL(p_t||q_t)
```

### 14.4 面试红线

1. 不把 RLVR 说成与 PPO/GRPO 并列的 optimizer。
2. 不把 $\pi_{\text{old}}$ 和 $\pi_{\text{ref}}$ 混为一谈。
3. 不把 DAPO 说成四个全新数学理论；它是有明确目标的组合配方。
4. 不把 GSPO 说成新 reward；它改 ratio/clip/优化粒度。
5. 不把 sampled-token OPD 的“无偏”理解成低方差或必然稳定，也不把直接 backprop 当作 KL 梯度。
6. 不把 full-vocab 说成“只多算几个 token”；成本包含完整词表张量和 teacher serving。
7. 不用框架参数名推断实际 update 次数；回到代码路径与日志。
8. 不把通用论文数字/默认超参说成自己的项目效果或通用最优。
9. 不把 reward 上升当成模型变好；独立评测、人工抽检、安全与成本都要看。
10. 不在未确认 tokenizer、模板、mask、reference 是否一致时比较算法或复现实验。

### 14.5 自测（不看答案，60 秒内回答）

1. 用一句话区分 old policy 和 reference policy。
2. 给 reward `[1,1,0,0]` 算 GRPO 的未标准化与标准化 advantage。
3. 写出 DPO loss，并解释 reference 在哪里。
4. 说出 DAPO 四项技术各自修复的异常。
5. 解释 GSPO 为什么做长度归一化，以及它牺牲了什么。
6. 解释 sampled-token OPD 的期望等于 reverse KL，并说明为什么不能直接对采样 token 做普通 backprop。
7. 训练 reward 上升、独立评测下降，列出三个优先检查。
8. 说出 PPO 中 actor、critic、RM/verifier、reference 各自负责什么。

---

## 15. 来源与延伸阅读

以下为公开论文/报告/官方文档；arXiv 标题已对照元数据核对（2026-12），实现细节与默认值以原文/当前版本为准。

**基础与偏好优化**

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)（Ouyang et al., 2022，InstructGPT）
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)（Schulman et al., 2017）
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)（Schulman et al., 2015）
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)（Rafailov et al., 2023）
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)（Gao et al., 2022）
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)（Lightman et al., 2023，PRM/PRM800K）
- [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036)（Azar et al., 2023，IPO）
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)（Ethayarajh et al., 2024）
- [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691)（Hong et al., 2024）
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)（Meng et al., 2024）

**GRPO、DAPO、GSPO 与相关 RL**

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)（Shao et al., 2024，GRPO）
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)（DeepSeek-AI, 2025）
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)（Yu et al., 2025）
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)（Zheng et al., 2025）
- [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)（Ahmadian et al., 2024，RLOO 等 baseline）
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)（Agarwal et al., 2023，GKD）

**OPD 与蒸馏**

- [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)（Thinking Machines Lab, 2025，公开技术文章）
- [verl: On-Policy Distillation (OPD) documentation](https://verl.readthedocs.io/en/latest/algo/opd.html)（官方文档；具体实现/开关以当前版本为准）
- [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016)（Li et al., 2026，OPD 机制研究；结论以原文为准）

**数据、评测与工程**

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)（Zheng et al., 2023，judge 偏差）
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)（Wang et al., 2022）
- [Orca: Progressive Learning from Complex Explanation Traces of GPT-4](https://arxiv.org/abs/2306.02707)（Mukherjee et al., 2023，解释轨迹蒸馏）
- [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)（Cobbe et al., 2021，GSM8K/verifier）
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)（Chen et al., 2021，HumanEval/pass@k）
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)（Rajbhandari et al., 2019）
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)（Shoeybi et al., 2019）
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)（Hu et al., 2021）
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)（Dettmers et al., 2023）
- [DeepSpeed ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/)（官方文档）
- [verl documentation](https://verl.readthedocs.io/)（开源 RL 训练框架文档；版本相关）


