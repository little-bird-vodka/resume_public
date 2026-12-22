# 语音与音频基础：从波形到实时语音 Agent

> **适用**：AI/ML 社招中语音/音频大模型、ASR/TTS、实时语音 agent、全模态基础问答。
> **读法**：§0–§2 建立信号与 token 直觉；§3–§5 是 ASR/TTS/语音 LLM；§6 是实时系统；§7 是 12 道口述题；时间紧时看 §8 速查卡。
> **边界**：只引用公开论文/技术报告；token rate、帧率、时长等具体数字只是设计示例或公开报告中的取值，不是通用常数；不绑定任何公司产品与内部实现。实时系统设计见 [system-design.md](./system-design.md)。
> **配套**：[LLM 基础](./llm-fundamentals.md)、[系统设计](./system-design.md)、[跨主题题库](./interview-qa.md)、[知识包首页](./README.md)。

## 0. 先背两张图

**级联式（cascaded）语音 agent**：

```text
麦克风 / 电话 → PCM 波形 → AEC/降噪 → VAD/endpointing
→ 流式 ASR（audio → text）→ LLM + 状态 + RAG/工具（text → text/action）
→ 流式 TTS（text → 声学/codec token → waveform）→ PCM/电话 codec → 用户
```

优点：模块可替换、可观测、可回退；文本便于审计、RAG 和工具调用。缺点：错误与延迟串联；转成文本会丢情绪、音色、重叠、停顿等副语言信息。

**原生 speech-to-speech（S2S）/全双工**：

```text
用户音频 ─→ audio encoder / neural codec ─┐
                                          ├→ 共享时序模型 / Thinker + Talker
文本、工具、角色条件 ────────────────────┘        ├→ speech codec token
                                                   └→ codec decoder/vocoder → 音频
```

优点：可直接建模韵律、重叠、backchannel、打断，减少中间文本瓶颈。代价：训练更难、行为更不透明、单项指标不够、安全和回退更复杂。

**一句话**：把语音理解为“带时间轴和交互策略的连续多模态序列”，而不是“先转成文字就结束了”。

---

## 1. 信号基础：波形、采样、帧与频谱

### 1.1 波形与采样

声音是压力随时间变化的连续信号，经 ADC 采样为离散序列 $x[n]$：

- **采样率 $f_s$**：每秒采样点数。电话常用 8 kHz，语音识别常用 16 kHz，高质量生成常用 24 kHz 及以上。
- **位深**：每个采样点的量化精度（16-bit PCM 等）。
- **声道**：单声道/立体声；电话常为窄带、带编解码与丢包。
- **Nyquist**：无混叠要求 $f_s\ge2f_{\max}$；实际前端还要抗混叠滤波。
- **码率**：PCM 码率 $=f_s\times\text{bit depth}\times\text{channels}$。例：16 kHz/16-bit/单声道 $=256$ kbps $=32$ kB/s；8 kHz μ-law（G.711）为 64 kbps $=8$ kB/s；Opus 等可更低。

**传输格式 ≠ 表征**：PCM、μ-law、Opus、AAC 是传输/文件编码；log-mel、SSL 向量、codec token 是模型表征。不要把三者混为一谈。

### 1.2 分帧与 STFT

语音短时近似平稳，通常分帧加窗，做短时傅里叶变换：

$$
X(t,f)=\sum_n x[n]\,w[n-tH]\,e^{-j2\pi fn/N}
$$

- 常见 16 kHz、25 ms 窗、10 ms hop → 每秒约 100 帧；窗长 400 点、hop 160 点。
- 取功率谱、mel 滤波、对数，得到 **log-mel**。mel 刻度更接近人耳对频率的分辨率；log 压缩动态范围。
- log-mel 丢掉相位，不是可逆波形表示；生成/重建仍需声码器或 codec decoder。
- 现代模型也可以从原始波形或可学习卷积前端开始，不一定用固定 mel。

### 1.3 音频里有什么

除了“说了什么”，还有：说话人/音色、语言/口音、情绪、语速、停顿、重音、环境声、音乐、重叠说话、回声/噪声、信道/设备失真。不同任务关注不同信息；转写只保留其中一部分。

---

## 2. 音频如何变成 token

### 2.1 四类常见表示

| 表示 | 怎么来 | 适合 | 注意 |
|---|---|---|---|
| log-mel / filter-bank | STFT + mel + log | 传统/轻量 ASR、声学模型 | 不是可逆音频；需声码器 |
| SSL 连续向量 | wav2vec 2.0、HuBERT 等从波形学习帧向量 | ASR、说话人、情绪、跨模态对齐 | 每秒 token 多；不是离散词表 |
| 语义离散 token | HuBERT 聚类、语义 tokenizer 等 | 内容/语言建模 | 可压缩，但可能丢音色/细节 |
| 声学 codec token | encoder + RVQ 多码本 | TTS、语音续写、S2S | 近似可重建；码本数/帧率控制质量与成本 |

**SoundStream、EnCodec、Mimi** 是神经音频 codec 的代表：卷积 encoder/decoder + residual vector quantization（RVQ），可联合或分阶段训练重建/对抗损失。Mimi 也被用于 Moshi 的实时语音建模。

### 2.2 RVQ 在做什么

$$
r_0=z,\qquad q_m=Q_m(r_m),\qquad r_{m+1}=r_m-e_m(q_m)
$$

第一级码本量化粗粒度 latent，后续码本逐级量化残差。码本越多、帧率越高，重建上限通常越高，但 token 吞吐、生成难度与成本也越高。第一码本常承载较多内容/粗结构，后续补音色、噪声、谐波等细节；**具体分工不是硬性规定**，需 probing/消融。

### 2.3 关键算术：token 预算

- 输入音频若 25 Hz，一小时约 $25\times3600=90\text{K}$ 个表示；12.5 Hz 约 45K；6.25 Hz 约 22.5K。降 rate 省 attention/cache/通信，但每 token 聚合更长时间，可能丢瞬态、音素边界和非语音细节；要用 ASR、音频理解、说话人/情绪等联合验证。
- 输出 codec 若 12.5 个时间步/秒、16 个码本：一分钟 $12.5\times60\times16=12{,}000$ 个 token；把 16 层展平给自回归 LM，序列会迅速变长。因此常用分层/多轨预测、并行补码本或轻量残差预测模块。
- 16 kHz 波形一小时有 57.6M 个采样点；相比之下 25 Hz 表示只有 90K token。codec/低帧率表示是让 Transformer 可建模的关键。
- **输入 rate 与输出 codec rate 不是一回事**：输入 encoder 服务理解，输出 codec 要可重建；二者帧率、码本数、目标都不同。不能拿输入 6.25 Hz 推断输出码率。

### 2.4 为什么不用 waveform 直接自回归

16 kHz 波形每秒 16,000 点，自回归序列太长，在 LLM 规模与实时预算下代价难以接受；WaveNet 等波形级 AR 模型证明技术上可行，但通常需要专用架构与较高的推理成本。神经 codec 把波形压成低帧率离散码，再由 decoder 重建，兼顾可预测性与可重建性。代价是量化失真、codec 延迟、码本联合建模难。

### 2.5 常见追问与坑

- **mel 是可逆的吗？** 不是；丢相位和部分频率细节，生成时仍需声码器/codec decoder。
- **token rate 越低越好吗？** 不一定；省计算但可能丢细节。要看任务：ASR 可低，音色/情绪/环境声/音乐可能需要更多信息。
- **codec 码本越多越好吗？** 重建更好但 token 更多、生成更难；需要与延迟、吞吐、质量联合评估。
- **audio encoder 和 codec 能互换吗？** 不是同一目标：理解编码器优先保留语义/事件；codec 优先重建波形。具体设计可能共享部分技术，但用途不同。

---

## 3. ASR：从音频到文字

### 3.1 三类主流结构

| 结构 | 直觉 | 优点 | 代价 |
|---|---|---|---|
| CTC | 每帧输出字符/blank，允许重复和 blank，前向-后向对所有单调对齐求和 | 单调、并行、易做时间戳 | 条件独立假设较强；输出对齐粗 |
| RNN-T / Transducer | 声学 encoder + label predictor + joint network，逐 token 联合建模 | 天然流式、低延迟、支持 endpointing | 实现/训练更复杂；长序列内存与对齐 |
| Encoder–decoder attention (AED) | decoder 用 cross-attention 读声学帧，生成 token | 上下文/语言建模强；适合非流式、翻译、多语种 | 需处理单调性与延迟；流式要分块/对齐 |

真实系统常混合：流式路径用 CTC/RNN-T 或流式 AED，final 路径用更强的非流式模型；再配语言模型/重打分/热词/实体后处理。

### 3.2 指标

- **WER** $=(S+D+I)/N$，$N$ 为参考词数；**CER** 按字符。英文按词、中文常按字/词，口径要说明；标点、大小写、数字规范化会改变 WER。
- **Entity WER / 关键槽位准确率**：数字、专名、金额、地址、订单号、日期；这些对业务比普通词 WER 更重要。
- **WER 低 ≠ 体验好**：可能更慢、更抢话、丢标点/大小写、对专名更差；要按语言/口音/噪声/重叠/codec/设备切片，并看下游任务。
- **时间戳**：CTC/forced alignment 可做单调对齐；ASR timestamp 与音频-LLM embedding 对齐、TTS duration 对齐是不同问题。
- **Forced alignment**：给定音频和正确文本，用固定声学/CTC 模型做 Viterbi/后验分割，得到起止时间；不是“自由生成 transcript”。用于字幕、切片、训练标签与错误定位。

### 3.3 VAD、endpointing 与语义端点

- **VAD**：判断“有没有人在说话”（帧级/片段级）。
- **Endpointing**：判断“这一轮是否说完”；纯静音阈值简单但容易在思考停顿、数字、跨语言上误判。
- **Semantic VAD**：结合语言内容判断句子是否完成；更自然但多一次模型判断和延迟，误判模式不同。
- 过早点：抢话、截断用户；过晚点：沉默、响应慢。按语言/场景/噪声/端点长度做阈值实验；不要只报一个全局阈值。

### 3.4 常见追问与坑

- **WER 已经很低，为什么业务还差？** 看 entity WER、端点、延迟、说话人/重叠、领域词、数字/日期、code-switch；转写不是最终目标。
- **流式 ASR 为什么难？** 需在只有部分音频时输出、修正 interim、决定何时 final；延迟、准确率、稳定性/重复/回退之间权衡。
- **ASR 错误如何定位？** 看错误类型（替换/插入/删除）、切片（口音/噪声/重叠/信道）、热词/语言 ID/数字规范化；用 gold transcript 对照。
- **ASR 的“置信度”能直接当正确率吗？** 通常校准不好；需要按任务校准，且不能替代人工/下游验证。

---

## 4. TTS 与语音生成

### 4.1 链路

```text
文本 → 文本规范化/发音词典/韵律预测
→ 声学模型（mel 或 codec token）→ 声码器/codec decoder → 波形
```

文本侧要处理数字、缩写、专名、多音字、语言切换、停顿、情绪/风格；声学侧要处理音色、韵律、语速、情感、稳定性与长句一致性。

### 4.2 生成方式

- **自回归（AR）**：逐 token 生成，质量/可控性强，首包和长句延迟高；可配合 streaming chunk。
- **非自回归/并行（NAR/masked）**：一次或多次并行补全 token，速度快；需处理全局一致性与重复/漏词。SoundStorm 是并行 codec token 生成的公开代表。
- **diffusion / flow matching**：在连续声学空间逐步去噪/变换，音质/风格控制强；采样步数、流式切块与稳定性要优化。
- **codec language model**：把文本/说话人/风格作为条件，预测语义或声学 codec token，再由并行残差预测、causal ConvNet 或 DiT 还原波形。不同模型在帧率、码本数、解码器上差异很大，以报告为准。

### 4.3 评测：不能只看 MOS

- **MOS / CMOS**：整体听感/成对比较；受响度、内容、评测者偏差影响；要盲听、平衡条件、报告置信区间与样本量。
- **可懂度**：合成音频回译 WER/CER、实体/数字准确率、漏词/重复率；回译是代理，不能替代真人听辨。
- **说话人/音色**：speaker similarity（embedding 余弦等）与人评；embedding 相似不等于听感自然。
- **韵律/情感/风格**：prosody、emotion、停顿、重音；用专项指标 + 人评。
- **信号质量**：PESQ/STOI（侵入式，需要参考信号）、DNSMOS（非侵入式）等客观指标，适合质量/降噪评估；不直接等于 TTS 可懂度或自然度。
- **系统指标**：首包/TTFA、RTF、长句稳定性、并发吞吐、失败/重复/截断率。
- **内容一致**：说出的词是否与目标文本一致（多语言、专名、数字、缩写）。

**为什么低 WER 不够**：慢而机械的语音可能有更低回译 WER，但自然度、音色、情感、延迟都差。需要多维指标 + 人工盲评。

### 4.4 常见追问与坑

- **TTS 的“真实感”由什么决定？** 文本规范化/韵律、声学模型/码本、声码器、数据质量/音色覆盖、训练目标、解码采样；单看模型架构不够。
- **长句为什么容易重复/漏词？** 自回归误差累积、文本-声学对齐不稳、训练长度/数据、解码策略；需要 alignment/分段/重复惩罚等，但要看指标。
- **流式 TTS 的延迟与质量怎么取舍？** chunk 小/首包快但上下文少、可能不自然；chunk 大/质量好但首包慢；可自适应或分档；要测真实首包与 p95。
- **TTS 数据怎么造？** 真实录音 + 文本/说话人/风格标签；合成扩覆盖；注意许可/同意、录音质量、文本规范化、语言/口音覆盖、去重与污染。

---

## 5. 语音 LLM / Omni 的接入与训练

### 5.1 音频如何接入 LLM

常见路径：

```text
audio → mel/可学习前端 → audio encoder → 下采样/投影 → LLM embedding space
      → 与文本/图像 token 一起做指令/多模态任务
```

- **encoder**：Whisper 类强 ASR 先验；也有面向通用音频理解（语音/环境声/音乐）训练的 encoder。
- **projector/重采样**：线性投影、Q-Former/重采样器、cross-attention；决定多少音频 token 进入 LLM、信息压缩多少。
- **冻结策略**：先冻结 LLM 训 encoder/projector，再联合训练；或全参混合。取决于数据规模、稳定性和成本；不是唯一配方。
- **位置/时间**：音频帧要有时间位置；TMRoPE 一类方法让 temporal position 对应真实时间，支持不同帧率的音视频对齐。时间戳也可显式注入文本。
- **输出**：文本 + 语音 codec token；可拆 Thinker（语义/文本/工具）与 Talker（声学/韵律）；或单一模型直接输出语音 token（如 Moshi 的双流）。

### 5.2 输入编码器 token vs 输出 codec token

- 输入 encoder token：目标是理解，保留内容/事件/说话人/情绪等；帧率可低、可用连续向量或离散 token。
- 输出 codec token：目标是可重建声音，必须保留音色/韵律/噪声；通常多码本、帧率较高；再由 decoder 还原。
- 二者不能互相替代，也不能把输入 rate 当输出 rate；中间可共享语义表示，但要有明确接口。

### 5.3 训练与评测要点

1. **阶段**：音频-文本对齐/对比 → 多模态 SFT/指令 → 偏好/可验证后训练；音频输出可加 CPT、偏好、speaker fine-tuning。按任务定，不是固定流水线。
2. **模态干扰**：加音频/视觉后文本能力可能退化；保留文本 replay、控制采样/学习率、分阶段解冻、KL/蒸馏、按能力回归。
3. **成对/反事实评测**：同问题分别输入原音频、gold transcript、ASR transcript；遮掉/替换声音、交换音画，检查模型是否真的用了音频证据。
4. **错误定位**：原音频错、gold transcript 对 → 音频 encoder/对齐/后训练；三者都错 → LLM 知识/推理；文本对但说出的语音错 → Talker/TTS/codec；内容对但音色/韵律差 → 声学生成/voice prompt。
5. **不要只看一个总分**：ASR、音频理解、语音生成、跨模态、交互、安全、延迟/成本分矩阵；按语言/噪声/时长/说话人切片。

### 5.4 常见追问与坑

- **“Omni 就是多个模型拼起来吗？”** 不是；可以是统一模型联合建模，也可保留 Thinker–Talker 或级联。关键是数据流与行为边界，不是名字。
- **“S2S 一定比级联低延迟吗？”** 不一定；encoder、Talker、codec、网络、buffer 都要算；级联流式也可能很快。
- **“音频 token 是音素 token 吗？”** 不是；音素/grapheme 是语言单位，semantic token 偏内容，acoustic codec token 还携带声学细节。
- **“语音 DPO 用 WER 排序就行吗？”** WER 只反映内容可懂度，可能奖励慢而机械的语音；需要自然度、speaker similarity、韵律、内容/安全/延迟多维；用规则/模型预筛 + 人评校准。

---

## 6. 实时语音 Agent：交互、时延与评测

### 6.1 级联 vs 原生 S2S

| 维度 | 级联 | 原生 S2S |
|---|---|---|
| 可观测/可替换 | 高（ASR/LLM/TTS 分开） | 低；需要 shadow transcript/event |
| 文本审计/工具/安全 | 自然 | 需额外设计（文本接口/guardrail） |
| 副语言/重叠/情绪 | 转写后丢失 | 可保留/建模 |
| 错误定位 | 分段清晰 | 难；需对照实验 |
| 延迟 | 分段串联，但可流式/并行 | 少一次文本往返，但 encoder/codec/调度仍占时 |
| 训练难度 | 模块各自成熟 | 数据/目标/稳定性更难 |
| 回退 | 分段 fallback | 需整体/混合策略 |

**结论**：不是二选一；可按场景、语言、成本混合，并保留 transcript shadow、事件 trace、fallback。

### 6.2 四个核心交互机制

- **VAD / endpointing / semantic VAD**：见 §3.3。
- **Barge-in / interruption**：用户开始说话后，尽快检测 → 停止/淡出播放 buffer → 取消未完成 LLM/TTS → 保留已确认状态 → 回到 listening；分别测检测延迟、停止延迟、残留音频、恢复理解时间；避免误打断（噪声/backchannel）与漏打断。
- **Turn-taking / backchannel**：“嗯/对/我在听”是可选反馈，不等于完整回答；需不抢占用户、表达注意力；要与 endpoint、TTS、播放队列协调。
- **Full-duplex**：同时听与说、处理重叠；需要模型/策略/运行时共同支持，不是“流式”自动带来的。Moshi 是公开的全双工语音对话代表之一。

### 6.3 延迟拆解

```text
e2e = 用户停止说话 → 首段可播放音频
    ≈ endpointing + ASR finalization + LLM first speakable chunk
      + RAG/tool wait + TTS first byte + 网络/jitter buffer/调度
```

- 分别记录 TTFT（首文本 token）、TTFC（首 codec frame）、首音频包、e2e；**首 codec frame ≠ 首可播放包**。
- 报 p50/p90/p95/p99 与分段；预取/并行可重叠，但不要在端点确认前抢话。
- RTF = 处理时长 / 音频时长；RTF<1 表示快于实时，但不等于首包低或对话自然。
- 降 buffer 降延迟但增加抖动/断裂；accurate ASR 可能更准但更慢；按任务做 Pareto。

### 6.4 评测矩阵

- **内容**：WER/CER、entity WER、数字/专名、语言 ID、translation；按语言/口音/噪声/重叠/codec。
- **时序/交互**：endpoint FP/FN、barge-in 检测/停止/残留、重复回答、backchannel、用户是否要重复。
- **语音质量**：MOS/CMOS、回译 WER、speaker similarity、prosody/emotion；盲听/人工 adjudication。
- **任务/业务**：任务完成、工具参数/执行、转人工、重复联系、CSAT、解决率。
- **系统**：首包/e2e、错误率、fallback、并发/成本；按租户/语言/设备切片。
- **评测方式**：固定回放集（可复现）+ 模拟对话（长尾/可控）+ 真实通话/灰度（分布与交互）+ 人工听评；自动 judge 只做筛选。
- **数据**：按 speaker/conversation/customer/时间分组切分；真实 vs 合成分桶；PII/同意/保留；避免同脚本泄漏。

### 6.5 常见追问与坑

- **WER 降了，体验为什么变差？** 可能更慢、更抢话、丢副语言、端点变差、TTS 变机械；按 trace 切片，别只看 WER。
- **ASR 还是 LLM 的错？** paired replay（原音频/gold transcript/ASR transcript），再固定 ASR 换 LLM/prompt，查 KB/工具/状态。
- **TTS 与 S2S 怎么比？** 同时看内容（回译/实体）、自然度（MOS/CMOS/人评）、音色/韵律、首包/e2e、打断/失败率、成本；不能只比一个。
- **多语言为什么不能只换 TTS？** ASR/TTS 语言覆盖取交集；语言 ID、口音、code-switch、数字/专名、端点、发音词典、延迟与自然度都要按语言评测。
- **长通话怎么办？** 摘要/状态/检索/最近窗口；保留任务事实与用户偏好；测有效上下文与时间定位，不只测最大长度。

---

## 7. 十二道口述题（遮住答案）

1. **级联与原生 S2S 怎么选？S2S 一定更低延迟吗？**
   级联可观测、可替换、易接 RAG/工具/审计，但错误/延迟串联、丢副语言；S2S 保留韵律/重叠，可能更自然，但训练/调试/安全/评测更难。S2S 不一定更低延迟（encoder、Talker、codec、网络、buffer 都占时）；可按场景混合，保留 transcript shadow 与 fallback。

2. **VAD、endpointing、semantic VAD 的区别？**
   VAD 判有没有说话；endpointing 判这一轮是否说完；semantic VAD 结合内容判断语义是否完成。纯静音阈值易在停顿/数字/跨语言误判；semantic 更自然但多一次模型判断与延迟；按语言/噪声/场景调。

3. **用户插话时系统要做什么？怎么测？**
   检测 barge-in → 停/淡出播放 → 取消未完成生成/TTS → 旧 generation 失效 → 保留已确认状态 → 回到 listening。分别测检测、停止、残留播放、恢复理解、重复回答、误打断/漏打断；不要只测总延迟。

4. **TTFT、TTFC、TTFA、RTF 分别是什么？**
   TTFT=首文本 token；TTFC=首 codec frame；TTFA/首音频包=用户可播放第一包；RTF=处理时长/音频时长。RTF<1 只表示快于实时；用户感知的是首包与 e2e p95；还要看 p50/p99、分段和并发。

5. **RVQ 是什么？为什么语音生成要多码本？**
   逐级量化残差：第一码本粗粒度，后续补细节；码本越多/帧率越高，重建上限越高，但 token 与建模成本也越高。12.5 Hz × 16 码本 × 60 s = 12,000 token/分钟；全展平给 AR 会很长，因此用多轨/并行/MTP 等。码本“语义/声学分工”需验证，不是硬性。

6. **音频 encoder token 与 speech codec token 有什么区别？**
   输入 encoder 服务理解（内容/事件/说话人/情绪），可低帧率；输出 codec 服务重建声音（音色/韵律/噪声），通常多码本。两者目标、信息瓶颈、帧率不同；不能拿输入 rate 推断输出码率。

7. **CTC、RNN-T、attention encoder-decoder 怎么选？**
   CTC 单调、并行、易时间戳，但条件独立较强；RNN-T 联合声学与 label，天然流式/低延迟；AED 上下文强，适合非流式/翻译，但需处理单调性与延迟。实际系统常混合流式与 final 路径。

8. **TTS 评测为什么不能只看 MOS？**
   MOS 反映整体听感但不告诉字词正确、时机、业务完成度；受响度/内容/评测者偏差。需回译 WER/实体、speaker similarity、韵律/情感、首包/e2e、打断/任务成功 + 盲听/CMOS；按语言/噪声/设备切片。低 WER 也可能来自慢而机械的语音。

9. **为什么降低音频 token rate 重要？会丢什么？**
   长音频的 attention/cache/通信成本随 token 线性或二次增长；25 Hz 一小时约 90K，6.25 Hz 约 22.5K。但每 token 聚合更长时间，可能丢瞬态、音素边界、非语音细节；用 ASR、音频理解、speaker/emotion、长音频检索联合验证，不只看长度。

10. **模型答错音频题，怎么定位是 encoder、LLM 还是 TTS？**
     paired replay：同一问题分别给原音频、gold transcript、ASR transcript。gold 对而 audio/ASR 错 → 音频 encoder/ASR；三者都错 → LLM 知识/推理；Thinker 文本对但说出内容错 → Talker/TTS/codec；内容对但音色/韵律差 → 声学/voice。还要查时间对齐/位置编码/上下文长度。

11. **语音偏好数据怎么构造？**
    同 prompt/上下文采样多个语音候选；rubric 分内容可懂度、漏词/重复、停顿/自然度、speaker similarity、情感、安全、延迟等；允许 tie/both-bad；双人盲标+仲裁；用规则/模型预筛后加人评校准；控长度/语速；按语言/说话人/噪声切片；保留 provenance。

12. **多语言/代码切换为什么不能只换 TTS？**
     ASR 与 TTS 的语言覆盖是交集；语言 ID/路由、口音、code-switch、数字/专名、端点、发音词典、延迟、自然度都要处理；按语言/口音切片评测；合成/真实回放混合，不只用合成评测；低资源语言需要迁移/定向标注。

---

## 8. 术语与公式速查

| 术语 | 一句话 |
|---|---|
| PCM | 未压缩脉冲编码调制；16 kHz/16-bit/单声道=256 kbps |
| μ-law / G.711 | 电话窄带常见压缩；8 kHz、64 kbps |
| Opus / AAC | 通用音频编码；码率可变 |
| STFT | 短时傅里叶变换；帧+hop+窗 |
| log-mel | mel 滤波+对数；常用声学特征，非可逆 |
| SSL | 自监督语音表示（wav2vec 2.0、HuBERT 等） |
| codec | 神经音频编解码器；encoder + RVQ + decoder |
| RVQ | 残差向量量化；多码本逐级补误差 |
| CTC | 帧级分类 + blank；单调对齐；可做时间戳 |
| RNN-T | 声学 encoder + label predictor + joint；流式 |
| AED | encoder-decoder cross-attention；上下文强 |
| VAD / endpointing | 有没有说话 / 这一轮是否结束 |
| barge-in | 用户打断；停播、取消、保留状态、重新听 |
| backchannel | “嗯/对”等反馈，不等于完整回答 |
| TTFT / TTFC / TTFA | 首文本 token / 首 codec frame / 首可播放音频 |
| RTF | 处理时长 ÷ 音频时长；<1 表示快于实时 |
| WER / CER | 词/字符错误率；(S+D+I)/N |
| MOS / CMOS | 平均意见分 / 成对比较偏好 |
| speaker similarity | 音色/说话人相似度；embedding 相似≠听感自然 |
| full-duplex | 同时听与说、处理重叠；不是“流式”自动带来 |

**公式卡**：

```text
PCM 码率 = fs × bit_depth × channels
16k/16bit/mono = 256 kbps = 32 kB/s
WER = (S + D + I) / N
token/hour = rate_Hz × 3600
25 Hz → 90K/h；12.5 Hz → 45K/h；6.25 Hz → 22.5K/h
codec tokens/min = frame_rate_Hz × codebooks × 60
12.5 × 16 × 60 = 12,000
```

**三条最容易被追问的边界**：

1. 输入 encoder token ≠ 输出 codec token；token rate 不能互推。
2. 流式 ≠ 全双工；原生 S2S ≠ 必然低延迟。
3. WER/MOS 都只是指标；实时语音的好坏是内容、时机、自然度、打断、任务成功与成本的联合函数。

---

## 9. 来源与延伸阅读

**语音识别与表征**

- [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)（Radford et al., 2022，Whisper）
- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477)（Baevski et al., 2020）
- [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units](https://arxiv.org/abs/2106.07447)（Hsu et al., 2021）
- [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711)（Graves, 2012，RNN-T）
- [Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks](https://doi.org/10.1145/1143844.1143891)（Graves et al., ICML 2006，CTC；DOI 链接）

**音频 codec、TTS 与语音对话**

- [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312)（Zeghidour et al., 2021）
- [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)（Défossez et al., 2022，EnCodec）
- [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037)（Défossez et al., 2024，Mimi/全双工）
- [Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215)（Xu et al., 2025，Thinker–Talker/TMRoPE 的公开示例）
- [Qwen3-Omni Technical Report](https://arxiv.org/abs/2509.17765)（Xu et al., 2025，多码本流式语音；具体数字以报告为准）
- [Qwen3-TTS Technical Report](https://arxiv.org/abs/2601.15621)（Hu et al., 2026，双轨 TTS/双 tokenizer 的公开示例）
- [Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337)（Shi et al., 2026，ASR/forced alignment 的公开示例）

**长上下文、交互与评测**

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)（Liu et al., 2023）
- [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)（Hsieh et al., 2024）
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)（Zheng et al., 2023，judge 偏差与人工校准）
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)（Lewis et al., 2020，RAG）
- 语音系统设计与容量/降级/评测见 [system-design.md](./system-design.md)。
