# Draft-and-Revise：端侧同传中的轻量修订模型

> 工作标题（备选）：*Commit Fast, Fix Small: Decoupling Drafting and Revision for On-Device Simultaneous Translation*
>
> 版本：2026-11-11 初稿。文献依据见文末；标"假设"的地方都需要用 pilot 实验验证。

---

## 0. 一句话

主翻译模型（drafter）只管低延迟地往前写，另一个很小的修订模型（reviser）只看"新到的源文是否推翻了已显示的译文末尾"，必要时做局部编辑。它比每步整句重译省算力，也比 append-only 更不容易把早期错误一直留着。

---

## 0.5 核心定位：低延迟、低资源占用（2026-11-14 确定）

**主张（论文标题和摘要都围绕这一句）：** 在相同的最终翻译质量下，Draft-and-Revise 的**计算感知延迟**（computation-aware latency，含模型计算时间的真实延迟）和**端侧资源占用**（内存、能耗）都低于重译类方法（含 SSBD）和非自回归重译（FReTNA）；同时它的延迟低于为了保证质量而必须"多等"的 append-only 方法。

**为什么修订能降低延迟（论证主线）：** 同传延迟有两个来源。

| 来源 | Append-only（wait-k、stable-prefix） | 重译（re-translation、SSBD） | **Draft-and-Revise** |
|---|---|---|---|
| 策略延迟（等源文） | **高**：写出去就不能改，只能多等，避免早期出错 | 低：可以大胆先写 | **低**：drafter 用激进策略（小 k）大胆先写 |
| 计算延迟（模型算） | 低：每步只追加 | **高**：每步都要整句重新解码，或用 drafter 做一次完整的验证前向；端侧算力弱时会被放大 | **低**：多数步被门控跳过；需要修订时，小 reviser 对约 40 个 token 的窗口做 1–2 次并行前向，前缀 KV 可以缓存 |

即：**用一个便宜的修订，换取 drafter 不必等**。如果修订不够便宜，就退化成重译；如果不修订，就只能靠多等来保证质量。

**pilot 已有的支持（V100，batch=1，每次调用；还不是端侧实测）：**
- 扩散 reviser（对齐画布）每次调用 54–126 ms，平均 1–2.4 次前向；同骨干（Qwen3-0.6B）的自回归 reviser 是 1021–1033 ms，约 18 步串行。**快 8–19 倍。**
- 大数据下，扩散 reviser 的残余编辑比为 1.06–1.08，自回归是 1.23。修订质量不比自回归差，但两者都还没有超过"不修改"（见 reviser/RESULTS_pilot.md）。

**要让主张站住，还缺什么：**
1. **修订必须有净收益。** 门槛是：激进 drafter + reviser 的最终质量 ≥ 保守 drafter（大 k）的质量。否则"省下的等待"没有意义。这依赖 §3.4 的干净标签。
2. **reviser 要真正小。** 从 0.6B 蒸馏或截层到 ≤150M，并与 drafter 共享词表和 embedding。要报告相对 drafter 的额外内存占比。
3. **系统级、端侧实测。** 要测含 drafter 和 reviser 的端到端计算感知延迟（P50/P95）、峰值内存、单位源语音时长的能耗，而不是只比较 reviser 单次调用。
4. **与 FReTNA 的区分**（它同样主打低资源，见 novelty_check.md）：FReTNA 用非自回归模型替代整个翻译模型，质量受限于 NAR；我们保留自回归 drafter 的翻译质量，只把"修订"交给并行模型。实验上要在相同延迟和资源下比较质量。

---

## 1. 问题定义（把边界说清楚，审稿人一定会问）

**场景：** 流式**文字**输出（实时字幕、会议转写翻译、AR 眼镜字幕）。语音输出（TTS）说出的内容收不回来，不在本文范围，在问题定义里直接写明。

**输入：** 源文流 x₁, x₂, …（文本 SiMT；第二阶段扩展到 ASR 级联，此时源文前缀本身也会被 ASR 改写）。

**输出：** 每一步 t 显示一个译文 ŷᵗ，分成两部分：
- **已提交区（committed）**：确定不再修改，正常显示；
- **可修订区（revisable tail）**：最后 W 个 token，界面上用浅色显示，可能被 reviser 改写。

**目标：** 主打**延迟**和**资源**两个维度（见 §0.5）；质量和稳定性作为约束（不低于基线），而不是主要卖点。

| 维度 | 指标 | 角色 |
|---|---|---|
| **延迟** | **计算感知**的 LAAL / LongYAAL、RAL（按 token 达到最终形态的时间计算，含模型计算时间）；端侧每步耗时 P50 / P95 | **主指标** |
| **端侧资源** | 峰值内存（以及相对 drafter 的额外占比）、单位源语音时长的能耗（J/s）、reviser 参数量、每秒 reviser 调用次数 | **主指标** |
| 最终质量 | 句末 COMET / BLEU / chrF | 约束：不低于同延迟下的基线 |
| 稳定性 | normalized erasure (NE)、修订率 | 约束：不高于 re-translation + mask-k |

---

## 2. 核心假设（先验证，再写方法）

- **H1 局部性（2026-11-11 pilot 后修订）：** 原表述是"修订集中在末尾"。WMT18 zh-en 上用零样本 Qwen 1.5B 测得，只有 56% 的修订从最后 8 个 token 内开始，原表述不成立。但 79% 的修订实际只改了不超过 8 个 token，94% 的修订起点落在最后 32 个 token 内。因此改写为：**修订是"大窗口内的稀疏小编辑"**（详见 h1/RESULTS_wmt18_qwen1.5b.md）。这个结论还需要用经过前缀训练的 drafter 确认。下面是原表述：绝大多数必要修订发生在已显示译文的最后几个 token 内，并且是少量的替换、插入或删除，而不是整句重写。
  *验证方法：* 拿一个现成的 drafter 跑 re-translation，统计相邻两步之间的 diff：修改位置离末尾多远、修改了多少个 token。如果大约 90% 的修订都落在最后 8 个 token 内，H1 成立。**这个统计本身就可以作为论文的动机分析（Section 3）。**
- **H2 小模型够用：** 判断并修复"新源文推翻了旧译文"这种局部错误，所需容量远小于完整翻译。reviser 的算力不到 drafter 的 10%，就能补回 append-only 与 re-translation 之间大部分的质量差距。
- **H3 可插拔：** 独立的 reviser 在 drafter A 上训练后，迁移到 drafter B 仍然有效，甚至可以用在闭源 API 上。
- **H4 难例收益大：** 在"后文改变前文含义"的样本上（日语句末否定、汉英语序差异、后置定语、多义词消歧、ASR 专名纠错），收益明显大于平均水平。

**止损标准：** pilot 中如果 H1 不成立（修订分散、需要大段重写），这个框架的效率论点就站不住，应转向 SSBD 一类的思路。

---

## 3. 方法

### 3.1 整体流程

```
新源文片段到达
   │
   ├─► Drafter（流式、append-only，可以是任意 SiMT：wait-k / AlignAtt / LLM）
   │        └─ 决定 READ / WRITE，追加新 token
   │
   └─► Gate（极小分类头）：可修订区是否需要修改？
            ├─ 否（多数步）→ 不调用 reviser，零额外开销
            └─ 是 → Reviser 对可修订区输出编辑操作 → 更新显示 → drafter 以修订后的前缀继续解码
```

关键点：drafter 继续解码时以**修订后**的前缀为条件，否则错误会传播到后面的输出。

### 3.2 Reviser 的两种实现（建议都做，作为一组对照）

| 版本 | 输入 | 优点 | 缺点 |
|---|---|---|---|
| **A. 独立版（plug-and-play）** | 源文前缀（新片段用特殊标记标出）＋ 当前显示译文 | 可以接在任意 drafter 甚至 API 后面，支撑 H3 | 需要自己编码源文，开销稍大 |
| **B. 附着版（attached）** | 直接读取 drafter 的最后若干层 hidden states / KV cache | 几乎不需要额外编码，端侧最省 | 与 drafter 绑定 |

**输出形式：** 推荐用**标注加小插入解码器**（类似 GECToR / LaserTagger / EdiT5）：
1. 对可修订区的每个 token 打标签：KEEP / DELETE / REPLACE / INSERT-after；
2. 只对 REPLACE / INSERT 的位置调用一个 1–2 层的小解码器生成内容。

这样多数步只需要一次非自回归前向，比 SSBD 的整段验证更便宜。

**规模：** 30M–80M 参数。可以共享 drafter 的词表和 embedding（端侧内存不翻倍），主体用 4–6 层小 Transformer，或者从 drafter 截取若干层后蒸馏。

### 3.3 稳定性控制

- **修订窗口 W：** 只允许改最后 W 个 token，超出部分自动提交。W 是"质量 vs 稳定性"的第一个旋钮。
- **门控阈值 τ：** gate 的置信度高于 τ 才修订，是第二个旋钮。扫描 τ 可以画出完整的"质量-NE"曲线，和 re-translation + mask-k 的曲线直接对比。
- **防反复（anti-flip-flop）：** 同一个位置被改回原样时惩罚；推理时对同一位置限制修订次数（例如最多 2 次）。

### 3.4 训练数据构造（最容易被审稿人质疑的环节，要做扎实）

1. **用真实 drafter 生成草稿：** 在平行语料上用实际 drafter 逐前缀运行，记录每一步的显示译文。必须用真实 drafter，合成噪声的错误分布和真实情况不一致。
2. **构造"应有的显示前缀"：**
   - 用强教师模型（大 LLM）生成全句译文；
   - 用词对齐判断，在当前源文前缀下，全句译文中哪一段已经"有依据"；
   - 目标 = 草稿朝这一段做的**最小编辑**。
3. **避免把"另一种正确译法"当错误（关键）：** drafter 的草稿可能和教师译文不同但同样正确，直接做 diff 会产生大量伪修订，导致修订率虚高。处理办法：
   - 让教师 LLM 做"**仅在错误时修改**"的最小修订标注（给它完整源文前缀和草稿，指令是"没有错就原样输出"）；
   - 再用 COMET-QE 过滤：只有修订后 QE 提升超过 δ 才保留为正例，否则标为 KEEP。
4. **类别不平衡：** KEEP 会占绝大多数，所以 gate 用 focal loss 或重采样。

### 3.5 训练目标

```
L = L_gate (BCE / focal) + L_tag (token 级 CE) + λ · L_insert (生成 CE)
```

可选的第二阶段：用"最终 COMET − α·NE"作为奖励，对 gate 做轻量 RL 或 DPO，直接优化质量-稳定性权衡。时间不够可以不做，放进 future work。

### 3.6 主推方案：用扩散语言模型做修订（Diffusion Reviser）

**思路：** 不再让 reviser 从第一个分歧点开始逐 token 重写，而是把最近的一段译文（修订窗口）当作"带噪声的草稿"，用掩码扩散语言模型（MDLM）**同时修订整个窗口**：只把低置信的位置重新 mask，然后并行去噪几步。

**H1 pilot 数据给出的依据**（WMT18 zh-en，零样本 Qwen 1.5B，15569 次修订，有效修订 4538 次）：

| 现象 | 全部 | 有效修订 | 对设计的含义 |
|---|---|---|---|
| 自回归修订需要逐个重写的 token 数（从分歧点到旧译文末尾） | 均值 12.0，p50 7，p90 26 | 均值 15.4，p50 10，p90 32 | 自回归需要串行解码十几步；扩散只需固定的 K 步（1–4） |
| 一次修订包含 ≥2 处互不相连的改动 | 57.7% | 66.7% | 多处稀疏改动正适合并行修订 |
| 一次修订平均有几处改动 | 2.30 | 2.72 | 同上 |
| 修订起点在最后 32 个 token 内 | 93.9% | — | 窗口 W=32 就够用 |
| 修订需要改变长度（有插入或删除） | **83.8%** | **85.7%** | **必须支持变长，不能只做等长替换** |

最后一行很关键：标准 MDLM 只能在固定位置上替换 token，而八成以上的修订都需要插入或删除。所以变长机制是这个方案的核心，不是可有可无的细节。

#### 3.6.1 流程：打分 → 重新 mask → 去噪

```
输入布局： [源文前缀 | 新到片段] [已提交译文 C] [修订窗口 R（最后 W≈32 个 token）] [S 个空位]
                └──── 块因果，可缓存 KV ────┘   └────── 窗口内双向注意力 ──────┘

1. 打分：对 R 做一次前向，得到每个 token 的"保留概率" p_keep（类似 ELECTRA 的替换检测头）。
   所有 p_keep > τ  → 不修订（这一步同时起到 gate 的作用）
2. 重新 mask：把 p_keep < τ 的位置及其相邻 1 个位置换成 [MASK]
3. 去噪：做 K 步并行去噪（K=1–4），允许已解码的低置信 token 再被 mask（ReMDM 式 remasking）
4. 输出新窗口；drafter 以修订后的前缀继续解码
```

**这个设计的好处：**
- 一个模型同时完成"要不要改"（gate）、"改哪里"（定位）和"怎么改"（编辑），不需要三个模块；
- 窗口内是双向注意力，修改中间的 token 时能看到右侧的内容，保持后文一致。自回归 reviser 在分歧点之后只能重写；
- 去噪步数 K 和阈值 τ 都是端侧的算力旋钮：K 小省算力，τ 高更稳定；
- 用块因果布局（参考 block diffusion / BD3-LM）：源文和已提交译文的 KV 可以缓存，只有窗口加空位（约 40 个 token）需要重新计算，每步代价和源文长度基本无关。

#### 3.6.2 变长：三个层次（从易到难，逐个做消融）

| 方案 | 做法 | 优缺点 |
|---|---|---|
| **a. 空位 + [DEL]** | 窗口内每个位置可以预测 [DEL]；窗口末尾和每个 token 之间预留空位，空位可以预测为 [PAD] | 实现最简单，可以直接在现成 MDLM 上微调；插入能力受空位数限制 |
| **b. 插入数预测** | 先为每个间隙预测要插入几个 token（类似 Levenshtein Transformer 的占位符预测），再对插入的 [MASK] 去噪 | 插入更灵活；多一个预测头 |
| **c. 原生编辑扩散** | 采用 Edit Flows（基于编辑操作的 flow matching）或 DID（删除-插入扩散） | 理论上最干净，适合作为主打方法；需要从头实现，训练成本更高 |

建议主线用 a 或 b 快速出结果，c 作为加分项或后续工作。

#### 3.6.3 模型与初始化

- **首选：** `dllm-hub/Qwen3-0.6B-diffusion-mdlm`（由 Qwen3-0.6B 转成的 MDLM）。它和 Qwen 系 drafter 共用词表，可以共享 embedding；这是现成的初始化，不必从头训扩散模型。
- **端侧小模型版本：** 从上面的模型截层或蒸馏到 100–150M；或者用多语 MLM 编码器初始化。MLM 本质上就是只走一步的掩码扩散，可以作为最小对照。
- **端侧推理：** 已有 llada.cpp 这类手机端扩散 LLM 推理框架，以及面向移动 NPU 的 dLLM 推理工作，可以参考或直接复用。

#### 3.6.4 训练

在 §3.4 构造的三元组（源文前缀、草稿窗口、目标窗口）上训练，混合三种"噪声"：
1. **真实错误（主要）：** 草稿 → 目标的真实修订，教模型学会改 drafter 实际会犯的错；
2. **随机 mask：** 对目标窗口按不同比例随机 mask，使用标准 MDLM 目标，保留去噪能力；
3. **合成破坏：** 对目标窗口做替换、删除、插入、交换，扩充"需要变长"的样本。

损失函数：

```
L = L_MDLM（被 mask 位置的去噪）+ α·L_RTD（每个草稿 token 是否需要改，供打分和 gate 使用）
    + β·L_len（[DEL]/[PAD] 或插入数）+ γ·L_copy（目标保留的 token 上鼓励直接复制，抑制无谓修改）
```

`L_copy` 直接对应 pilot 中观察到的问题：59% 的修订属于"换一种说法"（neutral），12% 擦掉了正确内容。

#### 3.6.5 必须回答的审稿问题

| 质疑 | 回应方式 |
|---|---|
| "K=1–4 步的掩码扩散就是 Mask-Predict / CMLM 吧？" | 主表加入 CMLM 基线（同参数量、同数据）。要证明多比例掩码训练、remasking 和变长机制带来实际收益，而不只是换了个名字 |
| "和 Han et al. 的非自回归 re-translation 有什么区别？" | 他们是用 NAR 模型**整句重新生成**；本方法在**自回归草稿之上做局部编辑**，并且用置信度决定改哪里。实验上对比两者在相同 NE 下的质量和算力 |
| "小扩散模型的翻译质量不如自回归模型" | 扩散模型只负责修订，不负责从零翻译；主要的翻译质量由 drafter 保证。对照组用同参数量的自回归 reviser |
| "端侧扩散推理不成熟" | 窗口很小（约 40 个 token）、步数固定，且源文 KV 可以缓存；在真机上报告每次调用的耗时 |

**关键对照组（加入 §5.2）：** 同参数量的自回归 reviser、CMLM/Mask-Predict reviser、Levenshtein Transformer reviser、扩散 reviser（a/b/c 三种变长方案），以及去噪步数 K ∈ {1, 2, 4, 8}。

#### 3.6.6 最小验证（约 2 周，接在 H1 之后）

1. 用 H1 已有的 `events.csv` 构造约 1.5 万条（草稿窗口 → 目标窗口）样本，先只用 toward_final 部分，目标取最终译文中对应的片段；
2. 用 Qwen3-0.6B-diffusion-mdlm 加方案 a 做 LoRA 微调；对照组为同样数据上的 Qwen2.5-0.5B 自回归 reviser；
3. 在留出集上比较三项：修订后窗口与最终译文的编辑距离、无谓修改率（目标保留的 token 被改掉的比例）、每次调用的前向次数和耗时。

**止损标准：** 如果扩散 reviser 在编辑准确率上明显落后于自回归 reviser，而且 K=4 时也没有速度优势，就退回 §3.2 的标注式方案。

---

## 4. 评测集：Late-Disambiguation Benchmark（建议作为独立贡献）

**为什么需要：** 在通用测试集上，需要修订的情况比较稀疏，平均指标会掩盖修订的价值。

**构造方法（半自动）：**
1. 在 zh-en、ja-en（可加 de-en 的动词后置）语料上，找出 drafter 的前缀译文与最终译文**语义冲突**的位置（用 NLI 或 LLM 判断）；
2. 按现象分类：句末否定/情态、后置修饰、多义词、数字和单位、专名（ASR 场景）、反讽或转折；
3. 人工核验约 500–1000 条，每类至少 80 条。

**报告方式：** 每类单独报告质量和修订率，并检查修订是否**发生在正确的时刻**（消歧信息到达后的 k 个 token 之内）。

---

## 5. 实验设计

### 5.1 设置

- **语言对：** zh→en（主）、ja→en（主，语序差异最大）、en→de（对照，和已有工作可比）。
- **数据：** 训练用 WMT / CWMT 等平行语料加 IWSLT TED；测试用 IWSLT 同传测试集、上面的 benchmark，以及长篇无切分输入（LongYAAL 场景）。
- **Drafter：** 一个约 0.5–1.7B 的 LLM 型 SiMT（AlignAtt 或 wait-k 微调），外加一个传统 Transformer SiMT，用于验证 H3。
- **端侧平台（2026-11-14 确定）：** iPhone（A19 Pro）、MacBook Pro（基础款 M4：带宽 120 GB/s，GPU 约 4.3 TFLOPS，ANE 约 38 TOPS）、iPad Pro（M2），三台都是统一内存，带宽在 75–120 GB/s。
  - **框架：** 统一用 MLX（Mac 上用 Python MLX，iPhone 和 iPad 上用 MLX Swift）。drafter、reviser 和所有基线（wait-k、重译、SSBD、自回归 reviser）都在同一框架下、带 KV cache 测量。drafter 用 4-bit 量化，规模不超过 1.5B。
  - **加分项：** 扩散 reviser 用 Core ML 跑在 ANE 上。画布按 64/128/192 分桶，固定形状。
  - **指标：** 内存用进程占用（phys_footprint），因为是统一内存，没有单独的"显存"。能耗在 Mac 上用 powermetrics，在 iPhone 和 iPad 上用 Instruments Power Profiler，做 10 分钟以上的持续测试，报告降频后的稳态数据。源文按真实语速回放，报告计算感知延迟的 P50/P95。
  - **补充：** 同时报告服务器 GPU 上的数字，弥补只有单一厂商设备的不足。
  - **公平实现（必须做到）：** 所有方法都用优化过的推理实现来比较（静态 KV cache、CUDA Graph 或 torch.compile，或者用 vLLM/SGLang）。pilot 中"扩散快 8–19 倍"主要来自 HF generate 的逐 token 开销：自回归每个 token 实测约 57 ms，按带宽算理论值约 1.3 ms。按带宽和算力粗估，在 M4 GPU 上扩散相对自回归大概只有 2–4 倍优势；真正能拉开差距的是门控跳过和 ANE。所以方法里必须包含两项：块因果布局加 prompt KV 缓存（每次前向只算画布），以及缩小画布。
  - **流程：** 主线要先在服务器上赢下所有基线，再做端侧测试。做端侧测试之前要先通知用户，由用户安排设备。

### 5.2 基线

| 类别 | 方法 |
|---|---|
| Append-only | wait-k（多个 k）、AlignAtt / AlignAtt4LLM、stable-prefix 训练（Dynamic Lagging, 2026）、Drafter 单独运行 |
| 隐藏缓冲 | re-translation + mask-k、prefix-to-prefix + hidden editable buffer（2026） |
| 重译加速 | SSBD（含显示层 mask）、biased beam search |
| 非自回归修订 | **FReTNA**（NAR re-translation，同样主打低资源，**最关键的对比**）、Levenshtein 式 reviser |
| 修订类 | opportunistic decoding with timely correction、revision-controllable decoding |
| 自家对照 | 同骨干自回归 reviser；ME-DLM 式（每个间隙只插 1 个 token）编辑表示 |
| 上限 | 离线全句翻译（质量上限） |

### 5.3 主要结果的呈现方式（围绕低延迟、低资源）

- **主图 1：** 质量 vs **计算感知延迟**的帕累托曲线，在真机上测量。本方法扫描 drafter 的 k 和 reviser 的 τ、K；基线扫描各自的旋钮。
- **主图 2：** 质量 vs 峰值内存，或质量 vs 能耗。
- **主表：** 固定一个质量档位（例如 COMET 不低于 wait-5 的水平），比较计算感知延迟 P50/P95、峰值内存、能耗、NE。
- **拆解表：** 本方法的延迟拆成"策略延迟"和"计算延迟"两部分，直接对应 §0.5 的论证；同时报告门控跳过率和平均前向次数。
- **Benchmark 表：** 按现象分类报告（次要）。

### 5.4 消融实验

- 窗口 W ∈ {4, 8, 16, ∞}；
- Reviser 规模 20M / 60M / 150M；
- 独立版 vs 附着版；
- 有无 QE 过滤（预期：去掉后修订率显著上升）；
- 有无"drafter 以修订后前缀继续解码"；
- 跨 drafter 迁移（H3）；
- ASR 级联噪声（第二阶段）。

### 5.5 用户研究（强烈建议，冲 main 会议的关键加分项）

找 12–20 名被试观看带字幕的视频，比较 append-only、re-translation、本文方法三种条件。测量理解测验得分、主观舒适度（Likert 量表）和 NASA-TLX 负荷。NE 指标和真实阅读体验之间的关系一直缺少证据，补上这一点很有说服力。

---

## 6. 贡献点（论文里可以这样写）

（2026-11-14 按"低延迟、低资源"重排）

1. **框架与主结果：** Draft-and-Revise 把"翻译"和"修订"解耦：激进的 drafter 负责低策略延迟，带门控的小型扩散 reviser 以 1–2 次并行前向修订最近的窗口，负责低计算延迟。在真机上，相同质量下的计算感知延迟、峰值内存和能耗都低于重译类（含 SSBD）和非自回归重译（FReTNA），延迟也低于 append-only。
2. **分析：** 首次量化同传前缀修订的形态：修订是"大窗口内的稀疏小编辑"，94% 的修订起点落在最后 32 个 token 内，79% 的修订只改了不超过 8 个 token，而不是集中在尾部（H1）。这说明并行编辑比自回归重写更适合修订，为低计算延迟提供依据。
3. **端侧评测协议与资源：** 一套包含计算感知延迟、内存和能耗的端侧同传评测协议，开源测量脚本；附带 Late-Disambiguation 评测集。

注意：扩散模型的编辑表示（token 位 + 插入空位）与 ME-DLM（ICML 2026）相近，不作为创新点主张，只作为实现选择并引用。

---

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| "为什么不直接用 SSBD + 显示层 mask？" | 主表在相同 NE 下比较端侧耗时；强调 SSBD 需要 drafter 本身做验证前向，而 reviser 在多数步被 gate 跳过 |
| 伪修订导致修订率反而升高 | §3.4 的最小修订标注 + QE 过滤；gate 阈值可调 |
| Reviser 看不懂复杂语义，修错 | 窗口限制 + 置信度门控；在 benchmark 上报告错误修订率 |
| 端侧数据不扎实 | 至少两种硬件，报告中位数和 P95，开源测量脚本 |
| "FReTNA 早就做了低资源的非自回归修订" | 在相同计算感知延迟和内存下比较质量：FReTNA 的翻译质量受限于 NAR，我们保留了自回归 drafter 的质量 |
| "修订本身要额外计算，append-only 更省" | 用拆解表说明：append-only 的计算省，但必须多等（策略延迟高）；在相同质量下比较总延迟 |
| "低延迟是靠牺牲质量换来的" | 质量作为硬约束：主表固定质量档位再比延迟和资源 |
| 时间不够 | 文本 SiMT 先行；ASR 级联和 RL 放进第二阶段或 future work |

---

## 8. 变体方向（可写进讨论，或作为后续工作）

- **端云协同：** 端侧小 drafter 负责即时输出，云端大模型异步当 reviser，网络延迟被"可修订区"吸收。这个设定实用性很强，但和端侧纯本地的故事不同，建议不要混进第一篇。
- **ASR 联合修订：** reviser 同时看 ASR 的修订，处理"源文本身被改"的情况，适合投 Interspeech。

---

## 9. 时间线（以 ACL 2027 / ARR 1 月 4 日为目标，截止日期待官网确认）

| 时间 | 任务 | 里程碑 |
|---|---|---|
| 11/11–11/24 | 跑通 drafter + re-translation，做 H1 统计；搭建数据构造流水线 | **11/24 决策点：H1 是否成立** |
| 11/25–12/08 | 训练 reviser（独立版），完成主实验 zh-en | 初版帕累托曲线 |
| 12/09–12/20 | 补齐基线、ja-en、附着版、端侧测量；benchmark 人工核验 | 主表定稿 |
| 12/21–01/04 | 消融实验，写作，内部审阅 | 投稿 |

**备选路线：** 如果 11/24 的结果一般，或者 12 月中旬主实验还没有明显优势，就转投 **Interspeech 2027（2/9）**。届时把 ASR 级联做成主线，篇幅为 4 页，工作量更可控。之后再扩展成长文，投 EMNLP 2027。

---

## 10. 下一步可以立刻开始的事

1. 选定 drafter（建议直接用 IWSLT 2026 开源的 AlignAtt 系统或 Simulstream 基线，省去复现时间）；
2. 写 diff 统计脚本，回答 H1；
3. 准备 zh-en、ja-en 各约 1M 句对，以及教师 LLM 的最小修订 prompt。

---

## 参考文献

- Arivazhagan et al. *Re-translation versus Streaming for Simultaneous Translation.* https://arxiv.org/abs/2004.03643
- Zheng et al. *Opportunistic Decoding with Timely Correction for Simultaneous Translation.* ACL 2020.
- Han et al. *Faster Re-translation Using Non-Autoregressive Model for Simultaneous NMT.* https://arxiv.org/abs/2012.14681
- Chen et al. *Revision-Controllable Decoding.* https://arxiv.org/abs/2310.04399
- *Self-Speculative Biased Decoding for Faster Re-Translation.* https://arxiv.org/abs/2509.21740
- Guo et al. *SiLLM* https://arxiv.org/abs/2402.13036 ；*Agent-SiMT* https://arxiv.org/abs/2406.06910
- *SimulTron* https://arxiv.org/abs/2406.02133 ；Kyutai *Hibiki*
- CUNI IWSLT 2026 https://arxiv.org/abs/2606.03948 ；*AlignAtt4LLM*, IWSLT 2026
- 扩散/编辑生成：Edit Flows https://arxiv.org/abs/2506.09018 ；DID (Deletion-Insertion Diffusion, ICLR 2026) https://iclr.cc/virtual/2026/poster/10009122 ；Qwen3-0.6B-diffusion-mdlm https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 ；Mask-Predict/CMLM (Ghazvininejad et al. 2019)；Levenshtein Transformer (Gu et al. 2019)；MDLM (Sahoo et al. 2024)；BD3-LM block diffusion (Arriola et al. 2025)；ReMDM remasking (Wang et al. 2025)
- 编辑式模型参考：GECToR (Omelianchuk et al. 2020)、LaserTagger (Malmi et al. 2019)、EdiT5 (Mallinson et al. 2022)
