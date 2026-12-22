# 跨主题高频题库：50 题

> **怎么用**：每题先遮住“答题骨架”，用 60–90 秒口述；再对照“追问”和“常见坑”。不要背整段答案——记住每题“先答什么、怎么展开、边界在哪”。需要展开公式或背景时，点击题目后的主题链接回到对应长文。
> **定位**：本题库不重复长文推导，只给“考察点 / 答题骨架 / 追问 / 常见坑”；题目与答案均为通用知识，不绑定任何公司、项目或个人经历。
> **配套**：[LLM 基础](./llm-fundamentals.md)、[后训练与 RL](./posttraining-rl.md)、[系统设计](./system-design.md)、[语音与音频](./speech-and-audio.md)、[手写 Coding 练习](./coding/README.md)、[知识包首页](./README.md)。

**难度标记**：`基础` = 必须能秒答；`进阶` = 需要机制/公式/例子；`高难` = 需要边界、诊断或设计判断。

---

## A. ML / LLM 基础（Q1–Q9）

### Q1. 为什么 self-attention 要除以 $\sqrt{d_k}$？复杂度是多少？ `基础`

- **考察点**：scaled dot-product 的数值直觉；attention 的时间/显存复杂度。
- **答题骨架**：若 $q,k$ 各维近似独立、方差 1，点积方差约 $d_k$，logits 幅度随维度增大 → softmax 饱和、梯度变小；除以 $\sqrt{d_k}$ 把尺度拉回。单层 $QK^\top$ 时间 $O(T^2d)$，朴素显存 $O(T^2)$；mask 是加在 softmax 前的 $-\infty$ 项。
- **追问**：FlashAttention 为什么能省显存？是近似吗？→ 分块 + 在线 softmax + 重计算，减少 HBM 访问；数学精确，不是近似。
- **常见坑**：只说“防溢出”；忘了 mask 与 head 维度；把 $O(T^2)$ 说成与 $d$ 无关。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q2. MHA、GQA、MQA 有什么区别？KV cache 怎么估？ `基础`

- **考察点**：KV head 共享；cache 公式与数量级；GQA 的边界。
- **答题骨架**：Q head 数相同，KV head 数分别为 $H$、$G$、1；多 Q head 共享 K/V。KV cache $=2LH_{kv}Td_hb$；例：32 层、8 KV 头、128 维、4096 长、fp16 → 512 MiB；每 token 128 KiB。GQA 省 cache 与 decode 带宽，不省 prefill 的 $O(T^2)$。
- **追问**：MHA→GQA 怎么改？→ `repeat_interleave` 复制 K/V 到 Q head 数，注意分组顺序；GQA 还要看 Q head 是否整除。
- **常见坑**：漏掉 K/V 的因子 2；把 GQA 说成减少 Q 头；以为 GQA 降低 attention 计算。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q3. Prefill 和 decode 的瓶颈有什么不同？continuous batching 和 chunked prefill 解决什么？ `进阶`

- **考察点**：计算/带宽区分；TTFT/TPOT；调度与尾延迟。
- **答题骨架**：prefill 并行处理输入、长上下文偏计算/容量，影响 TTFT；decode 逐 token、读权重和 KV、偏显存带宽，影响 TPOT/吞吐。Continuous batching 动态进出请求填满 decode；chunked prefill 切块与 decode 混排，降低长 prefill 对尾延迟的阻塞。
- **追问**：batch 越大越好吗？→ 吞吐升但单流延迟可能变差；在 SLO 下看 goodput。预填充/解码分离的代价？→ KV 传输、调度与资源利用。
- **常见坑**：把 decode 永远说成 compute-bound；只报吞吐不看 p95；把 chunked prefill 当成“流式语义理解”。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q4. RoPE 为什么能编码相对位置？长上下文为什么仍会退化？ `进阶`

- **考察点**：旋转内积；位置外推；有效上下文与评测。
- **答题骨架**：对 Q/K 成对维度按位置旋转，旋转矩阵内积只依赖位置差；不同频率覆盖局部/长程。超出训练长度会受位置分布、频率、数值尺度影响；常见扩展有位置插值、YaRN、继续训练更长序列等，但都要用不同深度检索/聚合/多跳等任务验证“有效使用”，不能只看最大长度。
- **追问**：ALiBi 和 RoPE 的差别？MRoPE/TM-RoPE 解决什么？→ 把通道分给 t/h/w 或对齐真实时间；位置编码不等于语义对齐。
- **常见坑**：“RoPE 无限长”；“支持 1M 就一定能用好”；把位置编码当作跨模态对齐的全部。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q5. MoE 省了什么、没省什么？训练/RL 有什么坑？ `进阶`

- **考察点**：稀疏路由；总参数 vs 激活参数；负载均衡；EP 通信；RL 稳定性。
- **答题骨架**：router 为每个 token 选 top-k FFN 专家，总参数大、每 token 激活 FFN 小；不省 attention 的 $O(T^2)$，总专家显存、all-to-all、容量/token dropping 和负载均衡都要付出。训练要监控专家负载/丢弃/路由熵；RL 中路由切换会让 token ratio 抖动，是 GSPO 等序列级方法的动机之一。
- **追问**：负载均衡损失越大越好吗？→ 过强压制专业化；需看质量与路由统计。“一个专家对应一个模态”对吗？→ 数据驱动，需路由统计/消融。
- **常见坑**：说 MoE 省显存；把 MoE 与 MQA 混为一谈；把专家分工当事实。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q6. PagedAttention 与 prefix caching 各解决什么？缓存 key 要注意什么？ `进阶`

- **考察点**：KV 内存管理；共享/分页；版本与隔离。
- **答题骨架**：PagedAttention 把 KV 切成 block、用页表管理，减少碎片并支持共享/写时复制；不改 attention 数学。Prefix cache 复用相同前缀的 KV，降低重复 prefill/首包；key 要包含模型/tokenizer/chat template/前缀内容/adapter/租户等，命中后要校对位置偏移与 RoPE。
- **追问**：什么情况下前缀缓存反而有害？→ 命中率低、失效/串租户风险、显存挤占、位置/版本错位；要有 TTL/容量/监控。
- **常见坑**：说 PagedAttention“近似 attention”；缓存 key 只看 prompt 文本；忽略多租户隔离。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q7. 量化与投机解码分别在优化什么？各自有什么边界？ `进阶`

- **考察点**：权重量化 vs 激活量化；校准与评测；draft/verify；接受率。
- **答题骨架**：权重量化（W8/W4，GPTQ/AWQ 等）主要降权重显存/带宽；W8A8 还量化激活（SmoothQuant、LLM.int8 等），对 kernel/硬件更敏感；需要校准与任务评测。投机解码用小 draft 提议、大模型并行验证并按接受规则纠正，正确实现保持目标分布；加速取决于接受率、draft 成本、batch 和带宽比。
- **追问**：4bit 一定不掉点吗？→ 看任务、校准、层敏感度、长上下文/代码/多语言。大 batch 下投机解码还有收益吗？→ 可能下降。
- **常见坑**：“量化无损”；“投机解码改变输出分布”；把 MTP/多 token 预测等同投机解码。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q8. VLM 的基本链路是什么？OCR 错误怎么分层定位？ `进阶`

- **考察点**：ViT/patch/projector；dynamic resolution/merger；OCR 四层瓶颈；多模态训练。
- **答题骨架**：图像切 patch → ViT → projector/merger → 与文本一起进 LLM。OCR 瓶颈分：像素（分辨率/压缩）→ 视觉编码（merger/window 丢细节）→ 结构与阅读顺序/坐标 → LLM 知识/解码/指令。训练常为对齐 → 指令 SFT → 偏好/RL，需保留文本 replay、防模态干扰、做反事实/成对评测。
- **追问**：dynamic resolution 和 merger 分别控制什么？→ 前者决定像素/patch 证据，后者决定进入 LLM 的 token 数。为什么“多给 token”不一定更好？→ 截断/位置/训练分布/成本。
- **常见坑**：看到 OCR 错就只加 OCR SFT；分辨率越高越好；多模态训练自动不退化；只看总平均分。→ [llm-fundamentals.md](./llm-fundamentals.md)

### Q9. 音频 encoder token 与 speech codec token 有什么区别？Omni 架构怎么取舍？ `进阶`

- **考察点**：理解表征 vs 可重建表征；token rate 算术；cascade vs S2S vs Thinker–Talker。
- **答题骨架**：输入 encoder token 服务理解（内容/事件/说话人/情绪），可低帧率；输出 codec token 要重建声音（音色/韵律/噪声），常用多码本 RVQ。25 Hz 一小时约 90K token；12.5 Hz × 16 码本 × 60 s = 12,000 token/分钟，不能把输入 rate 当输出码率。Cascade 可观测/可替换；S2S 保留副语言但调试/安全/评测更难；Thinker–Talker 分离语义与声学。S2S 不一定更低延迟。
- **追问**：为什么不用 waveform 直接自回归？→ 16 kHz 每秒 16,000 点，太长；codec 压缩。RVQ 多码本一定分工明确吗？→ 需 probing/消融。
- **常见坑**：混用输入/输出 rate；把 Thinker–Talker 等同于所有 Omni；把“流式”当“全双工”。→ [speech-and-audio.md](./speech-and-audio.md)

---

## B. 后训练与 RL（Q10–Q18）

### Q10. SFT、DPO、PPO、GRPO 的根本区别是什么？ `基础`

- **考察点**：数据、状态分布、反馈与更新方式；不按算法名排序。
- **答题骨架**：SFT 在固定示范前缀上做 next-token 模仿；DPO 在固定 chosen/rejected 对上优化相对 reference 的 margin；PPO 用当前 policy rollout + reward + critic/GAE + old/new ratio clip；GRPO 用同 prompt 组内 reward 统计代替 critic，仍用 PPO-like ratio/clip。区别首先在数据和状态分布，其次才是 loss。
- **追问**：什么时候 DPO 不如在线 RL？→ 需要探索、当前策略会到达新错误状态、多轮环境/可验证 reward 持续给分时。为什么 SFT 后还要 RL？→ 结果导向、exposure bias、reward 不可直接监督。
- **常见坑**：说 DPO 是无监督；说 GRPO 没有 baseline；说“PPO 是唯一 RL”。→ [posttraining-rl.md](./posttraining-rl.md)

### Q11. 区分 $\pi_{\text{old}}$、$\pi_{\text{ref}}$、reward、value、advantage；critic 和 reward model 有什么不同？ `基础`

- **考察点**：RL 基本对象与职责边界。
- **答题骨架**：old 是产生这批 rollout 的采样快照，用于 ratio 分母；ref 是冻结锚点，用于 KL/偏好约束。Reward 评完整回答/结果；value 是 critic 对当前 prefix 未来 return 的预测；advantage 是实际 return 减 baseline。Critic 不评完整回答、不生成 token；reward model 不预测中间状态价值。
- **追问**：为什么 advantage 要减 baseline？→ 降方差、区分题目难度、“高分但失常” vs “低分但惊喜”。GAE 的 $\lambda$ 调什么？→ bias/variance。
- **常见坑**：old 与 ref 混用；把 RM 当 critic；把 reward 直接当 advantage；认为 reward 直接加到权重上。→ [posttraining-rl.md](./posttraining-rl.md)

### Q12. 写出 PPO 的 ratio 和 clipped objective；为什么 `min` 能限幅？GAE 是什么？ `进阶`

- **考察点**：公式、符号、clip 正负 advantage 的行为；GAE。
- **答题骨架**：$\rho_t=\exp(\log\pi_\theta-\log\pi_{\text{old}})$；$J=\mathbb{E}\min(\rho_tA_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)$。$A>0$ 时 ratio 超过上界不再有额外收益；$A<0$ 时低于下界不再有收益；只是 surrogate 饱和，不是硬约束。GAE 用 TD 残差 $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ 按 $(\gamma\lambda)^l$ 加权求和，综合 bias/variance。
- **追问**：critic 怎么算 value？→ 完整 rollout 后一次 teacher-forced batched forward 输出各位置 value，不是串行 T 次。为什么要 old policy？→ 样本由它采样，ratio 需要参照。
- **常见坑**：说 clip 保证策略不变；把 GAE 当“找出错 token”；只看 `num_ppo_epochs` 判断更新次数。→ [posttraining-rl.md](./posttraining-rl.md)

### Q13. GRPO 怎么算 advantage？全组同分怎么办？它和 PPO/RLOO 的关系？ `进阶`

- **考察点**：组内 baseline；零方差；归一化；critic-free 的代价。
- **答题骨架**：同 prompt 采 $G$ 条，$\hat A_i=(R_i-\operatorname{mean})/(\operatorname{std}+\epsilon)$（也有不除标准差的实现）；终局 reward 广播到 response token。全对/全错时 advantage≈0，无信号；分 all-correct/all-wrong、调难度/奖励粒度、dynamic sampling；不要靠多训几轮。GRPO 是 PPO-like critic-free 变体；RLOO 用 leave-one-out 均值作 baseline，是另一类不需要 critic 的降方差做法。
- **追问**：$G$ 越大越好吗？→ 成本线性升、方差可能降，但饱和题不创造信号。组内标准差归一化有问题吗？→ 不同题梯度尺度不同，可做消融。
- **常见坑**：说 GRPO 无 baseline；把“全对”和“全错”混为一种；用全局均值做组内基线。→ [posttraining-rl.md](./posttraining-rl.md)

### Q14. DAPO 的四项技术分别解决什么？ `进阶`

- **考察点**：长 CoT 的 GRPO 病理；Recipe vs 新算法；监控。
- **答题骨架**：Clip-Higher 解耦上下界，给低概率探索 token 更大上升空间，缓解熵坍塌；Dynamic Sampling 过滤全对/全错零方差组；Token-Level Policy Gradient Loss 按全 batch 有效 token 归一化，改变短/长回答权重；Overlong Reward Shaping 对接近/超过最大长度的回答平滑惩罚或过滤，减少截断噪声。
- **追问**：Dynamic Sampling 有代价吗？→ 多采样、过滤偏差、难度分布变化；监控过滤率。Overlong shaping 是鼓励短回答吗？→ 不是，保留有效长推理。
- **常见坑**：把 DAPO 说成四个新数学定理；说它总比 GRPO 好；忽略过滤/长度/熵的消融。→ [posttraining-rl.md](./posttraining-rl.md)

### Q15. GSPO 相比 GRPO 改了什么？为什么长度归一化？对 MoE 为什么可能更稳？ `高难`

- **考察点**：sequence-level importance ratio/clip；长度尺度；MoE 路由噪声；代价。
- **答题骨架**：GSPO 定义 $s_i=\exp(\frac1{|o_i|}\sum_t\log\frac{\pi_\theta}{\pi_{\text{old}}})$，在 sequence 层做 ratio、clipping 与优化；advantage 仍可来自组内相对。长度归一化避免原始 sequence ratio 随长度指数放大/缩小、clip 饱和；MoE 中个别 token 路由切换造成 ratio 尖峰，sequence 聚合可平均局部扰动。代价是 token-level credit 变粗。
- **追问**：GSPO 是否改变了 reward？→ 没有，改的是估计器/优化粒度。GSPO-token 是什么？→ 把 sequence ratio 以 stop-gradient 方式作为 token 级权重，梯度仍走各 token log-prob 的变体；以论文/实现为准。
- **常见坑**：说 GSPO 只是“对 GRPO loss 求平均”；说它引入新 reward；保证“一定稳”。→ [posttraining-rl.md](./posttraining-rl.md)

### Q16. 推导 DPO loss；$\beta$ 是什么？DPO 有哪些坑与变体？ `进阶`

- **考察点**：KL 约束 RL → 最优策略 → Bradley–Terry → pairwise loss；β 语义；离线限制。
- **答题骨架**：$\max_\pi \mathbb{E}[r]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\text{ref}})$ 的最优 policy 可写成 reference 乘 $\exp(r/\beta)$；反解 reward 代入 BT，配分函数抵消，得 $L=-\log\sigma(\beta[\Delta_{\text{chosen}}^{\text{relative}}-\Delta_{\text{rejected}}^{\text{relative}}])$。$\beta$ 在 KL 目标中是权重，在 loss 中缩放 margin 与梯度尺度，不能简单说“越大越保守”，也不等于 PPO 的 `kl_coef`。DPO 需冻结 reference、固定 pair；有长度偏差、pair 噪声、离线分布、chosen 绝对概率不一定单调。
- **追问**：DPO 为什么不需要 RM？→ 隐式 reward 用相对 reference 的 log-ratio 表示，配分函数抵消；但仍需偏好标签与 reference。变体改什么？→ IPO 平方目标、KTO 二元标签、ORPO 合并 SFT/odds ratio、SimPO 参考无关+长度归一。
- **常见坑**：把 DPO 说成 chosen SFT；忘记 reference；把 pair 当 token-level 偏好；用 loss 值跨 β 比较。→ [posttraining-rl.md](./posttraining-rl.md)

### Q17. OPD 是什么？sampled-token 与 full-vocab 有什么区别？stop-gradient 与常见失败点？ `高难`

- **考察点**：on-policy 蒸馏；reverse KL；采样估计；梯度陷阱；teacher 兼容性。
- **答题骨架**：学生先自己 rollout，在每个 student prefix 上，学生分布 $p_t$、teacher 分布 $q_t$；full 版算 $D_{\mathrm{KL}}(p_t\|q_t)$，成本 $B\times T\times |V|$；sampled 版只看实际采到的 token，$\mathbb{E}_{\hat y_t\sim p_t}[\log p_t(\hat y_t)-\log q_t(\hat y_t)]=D_{\mathrm{KL}}(p_t\|q_t)$，无偏但方差大。常见实现用 policy-gradient：$a_t=\operatorname{sg}(\log q_t-\log p_t)$，$L=-\sum a_t\log p_t$；直接对采样 token 的 $\log p-\log q$ 做普通 backprop 期望梯度为 0，不是 KL 梯度。前缀分布也随 $\theta$ 变化，完整目标还有状态分布项。
- **追问**：teacher 越强越好吗？→ 不一定；需模式兼容 + 提供新信息；看 overlap、entropy gap、后段退化、成本。top-k 是 forward 还是 reverse KL？→ 都可能：student top-k reverse KL 或 teacher top-k forward KL；要重归一化并说明截断偏差，不能混称。
- **常见坑**：“sampled 无偏 = 低方差/稳定”；忽略 tokenizer/模板；把 OPD 当响应级 KD；full-vocab 只多算几个 token。→ [posttraining-rl.md](./posttraining-rl.md)

### Q18. 怎么设计 reward，避免 reward hacking？RLHF/RLAIF/RLVR 和 PPO/GRPO 是什么关系？ `进阶`

- **考察点**：反馈来源 vs optimizer；RM/verifier/judge；process vs outcome；奖励审计。
- **答题骨架**：RLHF/RLAIF/RLVR 是反馈来源（人类/AI/可验证规则），PPO/GRPO 是更新算法，不能并列。Reward 设计检查相关性、可分辨性、尺度、抗投机；多目标保留分项与硬 gate。Outcome 便宜但稀疏；process 更细但贵且可能限制新解法，不一定更好。Reward 上升 eval 下降优先查 hacking/泄漏/指标不一致。
- **追问**：RM 分数能直接比大小吗？→ 只学相对排序，跨数据/版本不可比；入 PPO 常需归一化。KL 太弱/太强？→ 太弱漂移/hack；太强学不动；看 reference 与评测。
- **常见坑**：把 RLVR 当 optimizer；把 judge 当 ground truth；只看总分；认为“更自然”一定更好。→ [posttraining-rl.md](./posttraining-rl.md)

---

## C. 数据与评测（Q19–Q26）

### Q19. 让你设计一个新模型/新功能的评测体系，你怎么做？ `进阶`

- **考察点**：能力矩阵、gold、自动化、judge 校准、污染、线上验证、门禁。
- **答题骨架**：先定义业务目标与能力矩阵（任务×语言×风险 slice），每格配数据与指标；真实回归集 + 新鲜 holdout + 对抗集；自动指标/judge/人工三层，judge 与人工 gold 校准、换序、控长度；离线分项+CI；shadow→canary→A/B；硬 gate + 回滚；版本化与污染检查。
- **追问**：评测集多大？→ 看效应量与方差，报告样本数/CI；小样本多次采样。怎么防过拟合评测集？→ 冻结历史集 + 新鲜集 + 隐藏/动态题。
- **常见坑**：只报总分；用模型自己当唯一 judge；训练/评测同源；离线涨就当可上线；忽略延迟/成本/安全。→ [system-design.md](./system-design.md)

### Q20. 离线指标涨了，线上效果没涨，怎么排查？ `进阶`

- **考察点**：泄漏、分布差、指标预测力、交互/延迟、实验设计。
- **答题骨架**：先确认实验与版本、切片和样本量；查训练/评测泄漏与近重复；查线上输入分布、设备/语言/租户差异；查离线指标是否真对应业务（代理指标被刷）；查延迟/打断/fallback 是否抵消质量收益；做错误样本与 trace 对齐；用新鲜 holdout / canary 复核。
- **追问**：怎么证明离线指标有预测力？→ 历史版本回放、相关性/排序一致性、slice 级别；小流量 shadow 校验。simpson 悖论？→ 总体涨、某个大租户/语言跌。
- **常见坑**：直接再训一版；只看总体平均；把离线 reward 当线上业务；忽略延迟与交互。→ [system-design.md](./system-design.md)

### Q21. 数据怎么切分、去重、防污染？随机切分为什么危险？ `基础`

- **考察点**：分组切分、时间切分、近重复、benchmark 污染；数据泄漏。
- **答题骨架**：按 speaker/customer/conversation/时间/来源分组切分，不能把同一对话/同模板相邻 turn 随机分到训练与测试；训练/验证/测试/回归集独立；文本做 n-gram/embedding 近重复，图像/音频用 perceptual hash/fingerprint；对公开 benchmark 做去污染；新数据进评测前先查重。
- **追问**：污染怎么发现？→ n-gram 重叠、embedding 相似、题面/答案匹配、人工核查；难度高、不能保证完全发现。时间切分 vs 随机切分？→ 部署预测未来，时间切更贴近线上。
- **常见坑**：只按 id 去重；随机切分；把同一模板的变体分到两边；只对训练去重不做评测污染检查。→ [posttraining-rl.md](./posttraining-rl.md)

### Q22. 标注 rubric 怎么设计？一致性怎么衡量？ `进阶`

- **考察点**：rubric、正反例、不可判定、双人标注、adjudication、active learning。
- **答题骨架**：先把“完成/好”写成可执行标准，分维度（内容、格式、工具、安全、自然度等）并给正反例/严重度/不可判定/tie；双人独立标注 + 仲裁 + gold 嵌题；用 Cohen's κ/一致性/分歧分析；一致性低先修 rubric 与培训，不要继续堆量；active learning 选高影响/不确定样本；保存 provenance。
- **追问**：标注员之间不一致怎么办？→ 看是定义模糊、样本歧义还是培训问题；用 adjudication 样本改 rubric；不要强行平均。标注成本怎么降？→ 自动预筛 + 人工只标边界/高风险；但注意 proxy 偏差。
- **常见坑**：一个“好/坏”总标签；把标注一致性当模型指标；忽略标注员偏差与漂移。→ [posttraining-rl.md](./posttraining-rl.md)

### Q23. 怎么构造偏好数据（DPO/RM）？有哪些偏差？ `进阶`

- **考察点**：候选生成、pair 选择、rubric、长度偏差、tie/both-bad、provenance。
- **答题骨架**：同 prompt/上下文生成多候选（不同模型/温度/checkpoint/工具结果）→ rubric 比较 → chosen/rejected（可含 tie/both-bad/不可判定）→ 双人+仲裁 → 保存 provenance。控长度/格式/信息量，避免“更长/更自信/更啰嗦”成捷径；用 verifier/RM 预筛注意 proxy 偏差；分布覆盖真实失败与边界；迭代重采样防 pair 过时。
- **追问**：chosen 一定完美吗？→ 不一定，只是这一对里更好；rejected 也不一定全错。只有单条好/坏标签怎么办？→ KTO 等二元方法可考虑，或构造对比。
- **常见坑**：只选容易 pair；长度不匹配；同模型同温度；无 provenance；用训练 judge 又做验收。→ [posttraining-rl.md](./posttraining-rl.md)

### Q24. LLM-as-a-judge 有哪些偏差？怎么校准和使用？ `进阶`

- **考察点**：position/verbosity/self-preference/reasoning 偏差；rubric；swap；人工 gold；使用边界。
- **答题骨架**：judge 可规模化但有位置偏差、长度偏差、自我偏好、推理局限；成对比较交换顺序（两边各评一次/取一致）、控制长度/格式、明确 rubric、随机抽样与人工 gold 校准 agreement/混淆矩阵、换 judge/对抗集；关键体验、安全、方言用人工仲裁；judge 只做筛选，不独占发布门禁。
- **追问**：judge 和模型同源怎么办？→ 自偏好风险；换模型/人工；盲评。judge 分数不稳定？→ 多次采样、温度/顺序控制、置信区间。
- **常见坑**：把 judge 当 ground truth；只看分数不看理由；rubric 与训练目标不一致；不换序。→ [posttraining-rl.md](./posttraining-rl.md)

### Q25. 准确率、F1、WER、pass@k、avg@k 各衡量什么？怎么报告更可信？ `基础`

- **考察点**：指标定义与选择；多次采样；置信区间；slice；Simpson。
- **答题骨架**：accuracy 看整体正确；F1 平衡 precision/recall；WER=(S+D+I)/N；pass@k 是 n 次采样至少一次正确的无偏估计，avg@k 是平均正确率。报告要分 slice、给样本数与置信区间/多次 seed、看最差切片与长尾，不只一个总平均；业务指标与模型指标分开。
- **追问**：pass@k 高说明模型强吗？→ 只说明多次尝试里有成功；还要看 avg@k、成本、延迟。类别不平衡怎么办？→ 看 precision/recall/F1、混淆矩阵、校准与业务代价。
- **常见坑**：把 pass@k 当单次能力；只报均值忽略方差；总体涨掩盖小语种/长尾下降。→ [posttraining-rl.md](./posttraining-rl.md)

### Q26. 合成数据有什么价值与风险？怎么验证？ `进阶`

- **考察点**：覆盖/难例、验证、偏差、评测独立、model collapse。
- **答题骨架**：合成适合扩覆盖、造稀有/边界/对抗样本、补充标注；风险是分布偏差、模板化、错误放大、评判者偏好、模型对合成腔过拟合。需要质量过滤/验证（规则/多模型/人工）、真实 holdout、合成与真实分桶评测、去重、溯源；合成数据用于训练不用于唯一评测。
- **追问**：怎么防“只适应 TTS/模板腔”？→ 真实与合成分 holdout，比 embedding/错误分布/真实回放；合成只补覆盖。迭代用自身输出训练的风险？→ 偏差/多样性下降，需外部真实数据与独立评测。
- **常见坑**：合成=免费无限；只测合成；用 teacher 生成又用 teacher 评；不复核错误/版权/隐私。→ [posttraining-rl.md](./posttraining-rl.md)

---

## D. Coding / MLE 实现（Q27–Q34）

> 代码题在 [coding 练习包](./coding/README.md) 中有可运行参考；这里只给面试口述与易错点。

### Q27. 45 分钟手写 ML 代码，你的流程是什么？ `基础`

- **考察点**：沟通、shape contract、增量验证、边界、复杂度。
- **答题骨架**：先问清输入输出/dtype/mask/cache 要求；写 shape contract（`[B,T,D]` 等）与最小测试；先 B、T、H 小值跑通；每段 assert shape/数值；边写边讲每维含义；最后补边界（T=1、空 batch、全 mask、极端 logits）与复杂度；预留时间做改造题（GQA/cache/batch）。
- **追问**：给你一段参考实现怎么对拍？→ 小张量 `assert_close`，mask 方向、softmax 维、缩放、reshape 连续性。不会写怎么办？→ 先写接口与伪代码，说明思路，再逐段实现。
- **常见坑**：一上来写复杂 kernel；不沟通；忘记 `keepdim`/`transpose` 后 `reshape`；只测 happy path。→ [coding/README.md](./coding/README.md)

### Q28. 写数值稳定的 softmax 与带 `ignore_index` 的 cross-entropy；常见 bug？ `基础`

- **考察点**：减最大值、log-softmax、gather、mask、分母、label smoothing。
- **答题骨架**：`x = x - x.max(dim=-1, keepdim=True).values`；`log_probs = x - x.exp().sum(-1, keepdim=True).log()`；CE 用 `-log_probs.gather(1, target.unsqueeze(1))`；mask 掉 `ignore_index` 后只对有效 token 求平均，分母 `mask.sum().clamp_min(1)`；label smoothing 混均匀分布。
- **追问**：为什么不能 `log(softmax)`？→ 数值不稳；先 `log_softmax`。padding 位置怎么处理？→ mask 且不计分母；全 mask 要防 0 除。
- **常见坑**：对错维度取 max；忘 keepdim；先 softmax 再 log；gather 前没 clamp target；把 padding 算进平均。→ [coding/README.md](./coding/README.md)

### Q29. 写 multi-head attention，mask 怎么加？改成 GQA 要动哪些地方？ `进阶`

- **考察点**：shape 变换、head 维、causal/padding mask、GQA 复制与组序。
- **答题骨架**：`qkv = linear(x).chunk(3,-1)` → `view(B,T,H,Dh).transpose(1,2)`；scores `q @ k.transpose(-2,-1) / sqrt(Dh)`；mask 形状可广播到 `[B,H,T,S]`，用 `masked_fill(~mask, -inf)`；softmax → 加权 V → `transpose(1,2).reshape(B,T,D)` → 输出投影。GQA：K/V 只有 `Hkv` 头，`repeat_interleave(H//Hkv, dim=1)` 复制到 `H`，注意组序；K/V 投影维度也变小。
- **追问**：`transpose` 后能直接 `reshape` 吗？→ 可能内存不连续，需 `contiguous()` 或确保正确 view；用 `reshape` 更安全但语义仍要对。mask 的 True/False 方向？→ 先声明 `allowed` 的语义（本包约定 `True=允许`，所以 `masked_fill(~allowed, -inf)`）；注意 `masked_fill` 的布尔参数是 `True=填充/屏蔽`，它与 `allowed` 是两个不同的变量，不要混用。
- **常见坑**：`repeat` 与 `repeat_interleave` 顺序不同；head 维和 batch 维混；mask shape 广播错；忘 `sqrt(dh)`。→ [coding/README.md](./coding/README.md)

### Q30. 写 KV cache 的 decode 一步：输入、shape、mask、位置偏移分别是什么？ `进阶`

- **考察点**：prefill/decode 区别；cache 只存 K/V；causal 最后一行；RoPE 偏移。
- **答题骨架**：prefill 后缓存每层 K/V；decode 输入只有当前 token（`T=1`），计算新 K/V 后沿序列维拼接；Q 与完整 K/V 做 attention；mask 只需允许全部已缓存位置（causal 的最后一行）；位置用当前绝对位置计算 RoPE；缓存 shape `[B,Hkv,S,Dh]`，GQA 时 Q head 数为 `H`。
- **追问**：cache 会无限增长吗？→ 随 T 线性；需 max length/滑动窗口/驱逐；batch 变长需管理。decode 为什么快？→ 不重算历史 K/V，每步只算新 token；仍要读全部权重与 cache，偏带宽。
- **常见坑**：把 Q 也缓存；每步重算全量 K/V；mask 用错行；RoPE 位置从 0 开始（应为当前绝对位置）；GQA 拼接错 head 数。→ [coding/README.md](./coding/README.md)

### Q31. 实现 temperature / top-k / top-p 采样；常见错误有哪些？ `进阶`

- **考察点**：温度、截断顺序、重归一化、随机性/可复现。
- **答题骨架**：logits / T（T>0；T→0 贪心）→ top-k 保留 k 个最大 → top-p 保留累计概率达到 p 的最小集合（注意是“累计超过 p 的最小集合”，不是保留 `cumsum > p` 的全部后缀）→ 重归一化 → 多项式采样；先温度再截断；greedy 可与采样分支分开；seed/生成器管理。
- **追问**：top-p 和 top-k 同时用？→ 先截断再归一化，顺序会影响集合；明确实现。T=0？→ 不要除 0，直接 argmax。
- **常见坑**：top-p 门槛写错导致保留过多；截断后忘归一化；scatter 回原顺序错；采样参数记录不全导致不可复现。→ [coding/README.md](./coding/README.md)

### Q32. 实现 DPO loss / GRPO loss / PPO ratio 时，最容易错在哪里？ `进阶`

- **考察点**：log-prob 聚合、reference、detach、mask、分母、数值稳定。
- **答题骨架**：先按 response mask 求每条 completion 的 `sum log-prob`（或实现规定的平均）；DPO：`logits = β*((logp_w - ref_w) - (logp_l - ref_l))`，`loss=-logsigmoid(logits).mean()`，reference 不求梯度；GRPO：组内 reward 标准化后 detach，`loss=-(ratio*adv).mean()` 与 clip；PPO：ratio = exp(new-old)，min(clip)；KL/entropy 分开加；全用 log 空间/稳定实现。
- **追问**：advantage 要不要 detach？→ 是评价信号，通常不回传；除非特殊设计。response mask 为什么关键？→ prompt/padding 不能算动作；影响 log-prob/长度归一。DPO 的 reference 可以缓存吗？→ 固定 reference 可预计算；注意与当前 tokenizer/模板一致。
- **常见坑**：reference 也建计算图；GRPO 对 advantage 求导；DPO 用平均还是求和搞混；忘记 mask；组内全同 reward 仍强训。→ [coding/README.md](./coding/README.md)

### Q33. 设计一个带超时、重试、幂等的工具调用执行器（或 rate limiter / p95 聚合 / JSONL 清洗）。 `高难`

- **考察点**：需求澄清、接口、并发/时钟/内存、幂等、测试、改需求。
- **答题骨架**：先问调用方、规模、失败语义、是否可重试、写操作/一致性；定义接口与状态机；超时/deadline 向下传；仅对瞬时错误重试，指数退避+full jitter，最大次数/总 deadline；写操作带 `Idempotency-Key` + 去重/状态查询，重复请求返回同一结果；结构化错误；测试正常/超时/重试/并发/重复；监控与熔断。其他题同法：rate limiter 说 key/窗口/突发/分布式原子/时钟；p95 说乱序/去重/窗口/近似分位；JSONL 说流式、schema 校验、坏行计数、内容 hash 去重、PII、分层采样。
- **追问**：重试导致重复扣款？→ 幂等键+状态查询；不可重试错误不要重试；重试预算按租户。多线程/时钟回拨？→ monotonic、锁/CAS、原子操作；内存无界？→ 租户数上限/TTL。
- **常见坑**：对所有错误重试；没有 jitter；无总 deadline；只保证“消息至少一次”却声称业务 exactly-once；忽略空/单样本/全 mask。→ [system-design.md](./system-design.md)、[coding/README.md](./coding/README.md)

### Q34. 训练/调试代码：loss 是 NaN、shape 对但数值不对、梯度为 None、eval 崩，分别怎么查？ `进阶`

- **考察点**：调试顺序：最小复现 → dtype/shape/device → 二分 → 对拍 → 边界。
- **答题骨架**：NaN：logits 过大/未减 max、除 0/全 mask、bf16 溢出、lr 太大、log(0)；先查 log-softmax、mask、分母、梯度裁剪与 lr。shape 对值不对：`transpose` 后 `reshape`、mask 方向、head 分组、broadcast 错；用小张量与参考实现 `assert_close`。梯度 None/不更新：`detach`、`no_grad`、in-place、参数未注册/未传 optimizer。eval 崩：数据泄漏、dropout/BN 未切 eval、过拟合、模板/预处理不一致。多卡不一致：padding/mask、种子、通信/同步。
- **追问**：怎么保证修好？→ 加最小回归测试/断言，记录根因与影响范围；不要只改到不报错。怎么定位数据泄漏？→ 训练/评测近重复、异常高准确、错误样本检查。
- **常见坑**：直接调小 lr；只看 loss 不看梯度/激活；修复后不加测试；把“NaN 消失”当根因修复。→ [coding/README.md](./coding/README.md)

---

## E. System Design（Q35–Q41）

### Q35. 设计一个实时语音 agent 平台：怎么开场、怎么分层？ `高难`

- **考察点**：澄清、SLO、实时链路、状态、打断、降级、评测。
- **答题骨架**：先问渠道/codec、并发、语言、延迟、工具/写操作、保留/租户；声明假设；按媒体网关 → VAD/endpointing → 流式 ASR → 编排/状态 → KB/工具 → LLM 或 S2S → 流式 TTS/codec → 播放/打断控制器分层；旁路 trace/QA/数据飞轮；讲一条 turn 时序、延迟预算、状态不变量、失败降级、发布门禁；收尾说取舍。
- **追问**：怎么判断错误在 ASR/LLM/TTS？→ paired replay（原音频/gold transcript/ASR transcript）+ 固定后续变量。长通话怎么控上下文？→ 摘要/状态/检索/只保留最近窗口；测有效上下文。
- **常见坑**：直接画十个微服务；不讲打断/状态/fallback；把 native S2S 当天然低延迟；忽略 PII/多租户。→ [system-design.md](./system-design.md) 的完整样题。

### Q36. 语音 agent 的容量与成本怎么估？ `高难`

- **考察点**：Little's law、音频带宽、prefill/decode、KV、GPU 余量、成本拆解。
- **答题骨架**：写变量：并发 $C$、平均时长 $W$、$\lambda=C/W$；音频码率（PCM $f_s\times$bit$\times$ch，例如 16k/16bit 单声道 256 kbps）；turn 速率 × token 数 → prefill/decode token/s → GPU 数（加 batch 效率、并行、冗余）；KV=活跃序列×上下文×每 token 字节；成本拆 ASR 秒、输入/输出 token、TTS 秒、GPU 秒、存储/网络/重试。给假设并做敏感度。
- **追问**：为什么不能按总并发 × 最大上下文算 KV？→ 只有活跃 decode 序列常驻、上下文分布不同、可共享/驱逐；剩余靠 transcript/重算。GPU 估不准怎么办？→ 实测 RTF/吞吐、压测、留余量；按瓶颈加。
- **常见坑**：默认 PCM；不算 prefill；忘 p95/排队/冗余；成本只算 token 不算 fallback/重试/存储。→ [system-design.md](./system-design.md)

### Q37. 工具调用 agent 的状态一致性、幂等和重试怎么设计？ `高难`

- **考察点**：会话状态分层、generation、CAS、幂等键、at-least-once、fallback 一致性、审计。
- **答题骨架**：状态分 media/turn/dialogue/tool/generation/audit；不变量：chunk 归属、事件去重、只有当前 generation 能播放、工具结果绑定 request/权限、fallback 不混播、写操作有效一次；写操作用幂等键+去重/状态机+审批/补偿；状态更新用版本/CAS 或单写者；重试只对幂等/瞬时错误；消息至少一次 ≠ 业务一次；trace 审计。
- **追问**：超时但外部已成功怎么办？→ 凭幂等键查询/重试同一操作，不新建 key；人工/补偿。打断与工具结果同时到达？→ 打断使旧 generation 失效；工具可完成但回答重新生成，不播旧结果。
- **常见坑**：把 exactly-once 挂嘴边；重试不带幂等键；fallback 拼两个半成品；状态都在内存；不审计。→ [system-design.md](./system-design.md)

### Q38. 线上 ASR provider 延迟突增 / LLM 超时 / TTS 失败，你的降级方案？ `进阶`

- **考察点**：监控信号、fallback、状态保持、重复工具/混播、恢复。
- **答题骨架**：先监控分段延迟与错误率、已发送/已处理音频 lag；按条件熔断/切备用 provider，重放未落地音频；LLM 超时给可取消 acknowledgement/重试/降级小模型/模板/转人工；KB 空明确无依据；TTS 切 fallback voice/provider；任何切换都要保持状态、避免重复工具、不混播旧/新输出；记录 fallback 原因、次数、延迟与质量；恢复需探测与滞后。
- **追问**：怎么避免切换抖动？→ 阈值+最小驻留+熔断半开；fallback 也要评测/压测。用户能接受等待多久？→ 按场景设 deadline 与降级档位。
- **常见坑**：只说“切备用”；忘重放/去重；切换后重复执行写操作；fallback 当作成功；只测主路径。→ [system-design.md](./system-design.md)

### Q39. 设计一个上线门禁/评测系统：新模型或新 prompt 能不能发？ `高难`

- **考察点**：能力矩阵、数据与污染、judge 校准、shadow/canary、硬 gate、回滚、刷新。
- **答题骨架**：能力矩阵与切片；gold + 回归 + 对抗集，版本化、去重、去污染；自动指标+judge+人工三层；judge 与人工校准、换序/控长/换 judge；shadow→canary→A/B；目标提升+旧能力不降+安全不过线+延迟/成本不恶化；硬 gate 与自动回滚；制品版本绑定；评测集季度刷新 + 冻结历史集。
- **追问**：小样本/噪声？→ 置信区间、多次采样、序贯检验、分层；大租户单独门禁。judge 和被测模型同源？→ 自偏好/污染；换 judge、人工仲裁。
- **常见坑**：用一个总分；忽略 slice；把 judge 当真相；不做 canary/回滚；评测集泄漏。→ [system-design.md](./system-design.md)

### Q40. 设计数据飞轮：把线上通话持续变训练数据。 `高难`

- **考察点**：归因、采样、标注、训练选型、门禁、刷新、隐私、成本。
- **答题骨架**：trace 采集（音频/转写/turn/tool/outcome/版本）→ failure taxonomy → 分层采样（硬样本过采样+随机样本）→ PII/consent/去重/切分 → 标注/rubric → 按失败类型选 SFT/偏好/RL/蒸馏/最小干预 → 离线门禁 → shadow/canary → 监控 → 回流。hard part 是归因与闭环有效性；先做 trace+评测，再扩训练；按时间/租户/语言切分；刷新日/周/月分节奏。
- **追问**：某语言只有 0.5% 数据？→ 高资源迁移、合成+真实评测、定向标注；不要只用合成。上线没涨？→ 先查标签/归因/泄漏/分布，再查训练。
- **常见坑**：只收点踩；随机切分；每通电话触发训练；用训练 reward 当业务指标；忽略反馈回路/代理被刷。→ [system-design.md](./system-design.md)

### Q41. 多租户语音/Agent 平台的安全与隔离怎么设计？ `进阶`

- **考察点**：租户隔离、权限、密钥、缓存、限流、日志、保留/删除、合规、不可逆操作。
- **答题骨架**：身份/租户鉴权；数据、密钥、日志、缓存、评测、训练授权全部按租户隔离（至少逻辑隔离，高敏感物理隔离）；缓存 key 带租户/版本；每租户配额与限流、独立池；模型路由按租户等级；工具最小权限/审批/审计；录音/转写保留期、删除与导出；跨租户共享模型但不共享数据；按租户灰度与审计。
- **追问**：共享缓存会泄漏吗？→ 是；要租户/版本分区或禁用跨租户共享。某租户要求数据驻留/BYO 模型？→ 区域部署/独立池/适配层；SLA 与成本。
- **常见坑**：最后一句“加权限”；只做逻辑隔离却共享缓存 key；日志/评测集带 PII；忽略训练数据授权与删除。→ [system-design.md](./system-design.md)

---

## F. 项目深挖（Q42–Q46）

> 说明：以下为**答题结构**，不提供任何人的真实项目事实；请用自己的项目与可核验证据填充。没有数字就说没有，不编。

### Q42. 用 90 秒讲一个你主导的项目。 `基础`

- **考察点**：问题定义、个人贡献、决策、结果、边界、表达。
- **答题骨架**：背景/约束（1–2 句）→ 你发现的关键问题/瓶颈 → 你的角色与关键决策（为什么这样做、取舍）→ 可核验结果（指标、对比 baseline、统计口径）→ 局限/没做什么/后续。避免从技术栈流水账开始；先讲“问题与判断”。
- **追问**：这里面最难的决策是什么？→ 给 2 个候选与取舍依据；如果重做会改什么？→ 有反思但别否定全部。
- **常见坑**：把团队成果说成个人；堆术语；没有 baseline/口径；数字与简历/材料不一致；超时。→ [posttraining-rl.md](./posttraining-rl.md)

### Q43. 你为什么用这个方法，而不是 X？怎么证明它有效？ `进阶`

- **考察点**：选型逻辑、baseline、消融、评测、成本。
- **答题骨架**：先给约束（反馈形态、数据、算力、延迟、上线风险）→ 说明候选方案与不选的原因 → 说明你做了哪些最小实验/消融来隔离变量 → 结果与代价（质量/延迟/成本/稳定性）→ 什么条件下会换方案。强调 matched baseline 与独立评测，不只报训练 reward。
- **追问**：如果只允许改一个因素，你改什么？→ 最不确定、影响最大的；用一组小实验验证。有没有负结果？→ 讲失败与如何止损。
- **常见坑**：只说“SOTA/大家都在用”；没有 baseline；没有控制变量；把相关性当因果；把离线 reward 当线上效果。→ [posttraining-rl.md](./posttraining-rl.md)

### Q44. 讲一个你遇到的最大坑/失败，以及怎么定位和修复。 `进阶`

- **考察点**：排查方法、根因、证据、修复验证、复盘。
- **答题骨架**：现象与影响 → 假设与最小复现 → 逐项排除（数据/mask/模板/版本/同步/指标）→ 根因与证据 → 修复 + 回归测试/监控防复发 → 学到什么、如何推广。不要只说“调了参数就好了”。
- **追问**：怎么确认是根因而不是巧合？→ 对照实验/回滚/加入断言；有没有影响其它指标？→ 全量回归与 slice。
- **常见坑**：编一个“完美失败”；只讲结果不讲过程；没有量化影响；把锅甩给别人；修复后不加防回归。→ [posttraining-rl.md](./posttraining-rl.md)

### Q45. 你的贡献边界是什么？合作者做了什么？ `基础`

- **考察点**：诚信、ownership、协作、证据意识。
- **答题骨架**：先讲项目整体与团队；再明确“我负责/我参与/我未参与”；对每个核心主张给证据（代码、实验、数据、评审）；引用公开工作/他人工具要说明；不清楚的细节明确说不知道/需核实。不要用“我们”掩盖个人贡献，也不要把协作说成单打独斗。
- **追问**：如果面试官问到你没做的那部分？→ 说明边界，讲你理解的接口与协作；不硬答。你怎么保证数字可信？→ 来源、版本、口径、复现记录。
- **常见坑**：把团队产出全说成自己的；把参与说成主导；把别人的论文/开源当自己的；对细节过度自信。→ [posttraining-rl.md](./posttraining-rl.md)

### Q46. 如果重做一次，你会改什么？这个项目怎么扩展到生产/更大规模？ `进阶`

- **考察点**：反思、系统观、可扩展性、约束与风险。
- **答题骨架**：先区分“当时约束下合理的”与“现在会改的”；从数据/评测/训练/系统/成本/安全各说 1 点；给优先级与验证方法（先做什么小实验）。扩展到生产：数据合规、监控、回滚、SLA、成本、租户、长尾、refresh；不要只说“加卡”。
- **追问**：最大的未解决问题？→ 具体、可验证、下一步。你从失败里学到的最重要一条？→ 与行为改变挂钩。
- **常见坑**：把“重做”说成全盘否定；只说技术不说业务/成本；扩展方案没有优先级；没有验证计划。→ [system-design.md](./system-design.md)

---

## G. Behavioral（Q47–Q50）

### Q47. 60–90 秒自我介绍：为什么是这个岗位/这个方向？ `基础`

- **考察点**：沟通、动机、匹配、边界感；不念简历。
- **答题骨架**：现在是谁（1 句）→ 2–3 段关键经历与能力（用问题/结果支撑）→ 为什么这个岗位/方向（能力迁移 + 想补什么）→ 收尾一句。把“过去—现在—未来”串起来；不会的领域承认但说明学习路径。
- **追问**：为什么从原方向转？→ 讲可迁移方法 + 动机 + 已做的准备，不贬低原方向。你还缺什么？→ 具体、可行动。
- **常见坑**：逐条背简历；套话“热爱 AI”；把岗位知识说得太满；超时；没有一句“为什么是这里”。→ [README.md](./README.md)

### Q48. 和研究员/导师/同事意见不一致，你怎么处理？ `基础`

- **考察点**：冲突处理、证据、协作、倾听、决策。
- **答题骨架**：先复述对方目标与担忧 → 找共同目标/约束 → 把分歧拆成定义、数据、假设、可证伪预测 → 设计小实验/盲评/对照来裁决 → 若不能合并，分别维护指标并显式记录取舍 → 执行与复盘；对上级/跨团队说明沟通机制与升级路径。
- **追问**：对方坚持怎么办？→ 尊重决策链、保留证据、做小规模验证；如果涉及安全/合规？→ 明确红线并升级。你错过的例子？→ 承认并说明怎么改。
- **常见坑**：把冲突讲成“我赢了”；只说沟通不说验证；回避红线；情绪化。→ [system-design.md](./system-design.md)

### Q49. 讲一次失败/模糊需求/紧急 deadline 的经历。 `基础`

- **考察点**：ownership、抗压、优先级、复盘、学习。
- **答题骨架**：背景与压力（简短）→ 你的判断与取舍（先保什么、砍什么、和谁对齐）→ 行动与结果（尽量有证据）→ 哪里做得不好/下次怎么改（机制而非口号）。模糊需求要讲如何澄清目标、拆假设、做原型；失败要讲影响与修复。
- **追问**：如果重来？→ 具体行为改变；你怎么避免再次发生？→ checklist/自动化/评审。有没有求助？→ 及时升级与协作不是失败。
- **常见坑**：编“假失败”；把锅推给他人；只有苦劳没有判断；说“我抗压能力强”没有例子。→ [README.md](./README.md)

### Q50. 你最大的缺口是什么？你有什么问题问我们？ `基础`

- **考察点**：自我认知、诚实、成长计划、对岗位的理解。
- **答题骨架**：给一个真实、与岗位相关但不致命的缺口 → 说明已做的补齐（学习/练习/项目）与验证方式 → 如何在不影响交付前提下补；问题环节问团队目标、数据/评测基础设施、成功标准、上线流程、反馈机制、当前最大瓶颈；避免只问薪酬/福利。
- **追问**：我们为什么选你？→ 1–2 个差异化能力 + 具体证据 + 与岗位匹配；不要重复简历。
- **常见坑**：假缺点；说“我太追求完美”；完全否认缺口；问“公司是做什么的”；没有问题。→ [README.md](./README.md)

---

## 自测与复盘建议

- **一轮**：每天 10 题，先口述 60–90 秒再比对；卡住的题回到对应长文补机制。
- **二轮**：只看题号，口述“考察点→骨架→追问→坑”；标记 2 次以上卡壳的题，写进错题本。
- **模拟**：随机抽 3 题，按 45–60 分钟做白板/口述；让同伴只追问、不提示。
- **更新**：每次面试后把真实被问到的题按本结构改写（去掉公司/个人敏感信息），补进自己的题库；不要直接复制公司内部材料。

> 相关长文：[LLM 基础](./llm-fundamentals.md) · [后训练与 RL](./posttraining-rl.md) · [系统设计](./system-design.md) · [语音与音频](./speech-and-audio.md) · [Coding 练习](./coding/README.md) · [知识包首页](./README.md)
