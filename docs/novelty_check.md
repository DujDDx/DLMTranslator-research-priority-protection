# 查新报告：扩散 reviser 用于端侧同传修订（2026-11-14）

**结论：没有查到与本研究直接冲突的论文**，即"用独立的扩散/编辑模型修订自回归 drafter 的流式译文"。但每个组成部分都有相当接近的先例，而且 2026 年下半年这个方向明显升温。检索并不穷尽，投稿前建议再查一轮，尤其是 ARR 匿名稿和 IWSLT 2026 系统论文。

## 风险分级

| 风险 | 论文 | 与本研究的重合点 | 关键区别 / 应对 |
|---|---|---|---|
| **高** | **FReTNA**：Faster Re-translation Using Non-Autoregressive Model（Han et al., arXiv 2012.14681） | 用非自回归模型的插入/删除操作编辑已有译文；明确面向资源受限设备；用位置偏置把编辑集中在句尾 | 他们用 NAR 模型**替代**翻译模型来做重译；我们保留 AR drafter，只用小模型修订一个窗口；另外有扩散预训练初始化、门控、LLM 时代的 drafter。**必须作为基线并正面区分** |
| **高** | **ME-DLM**：Edit-Based Refinement for Parallel Masked Diffusion LMs（Ren et al., ICML 2026, arXiv 2605.09603） | 每个位置预测（替换或 [DEL]，后接插入 token），对草稿做并行编辑，训练目标取最小编辑距离。**和我们"对齐画布"（token 位 + 插入空位）几乎是同一种表示** | ME-DLM 修的是扩散模型**自己**的草稿，任务是数学和代码，没有翻译、流式或端侧；我们修的是外部 AR drafter 的流式译文。**对齐画布不能当作方法创新来主张，要引用 ME-DLM 并说明我们的变体**（每个间隙 G 个空位、末尾留空位、保留原词的偏置） |
| **高** | **SSBD**：Self-Speculative Biased Decoding（arXiv 2509.21740，v2 2026 年 1 月） | 把上一步输出当推测草稿，一次前向验证，只从分歧点重新解码；配合 mask-k 闪烁减少 80% | 它是"重译加速"的最强基线；我们必须在相同 NE 下证明质量或耗时更优 |
| 中 | **PDO**：Persistent Delivery Optimization for Streaming S2TT with Revisions（北大深圳 / 时空壶，2026-09，arXiv 2609.26427） | 可修订的流式翻译；对"后来被撤回的内容"给奖励惩罚；报告 erasure | 由**同一个** 2.35B 模型每 2 秒整段重写，没有独立 reviser、没有扩散、没有端侧。说明"可修订流式"是活跃方向，可以作为相关工作和指标参考 |
| 中 | **Dynamic Lagging / Stable-Prefix Training**（Microsoft, 2026-09, arXiv 2609.05799） | 让 LLM 在稳定前缀上训练，"按构造无闪烁" | 与修订路线相反（append-only）。审稿人会问"为什么不直接用它"，所以必须放进帕累托对比 |
| 中 | **Prefix-to-Prefix + hidden editable buffer**（Microsoft, 2026-07, arXiv 2607.13158） | 最后 k 个 token 作为不显示的可编辑缓冲，由同一模型下一步重生成 | 本质上就是 mask-k 的训练版；它是对"可修订区"设计最直接的竞争，必须作为基线 |
| 低 | Quality-Aware Self-Correcting ST on an Edge Device（Surrey, 2026-10, arXiv 2610.07545） | 端侧 + 自纠错 | 非流式；用同一 MT 模型 N-best 重排，不编辑已输出内容。引用即可 |
| 低 | Length-Adaptive Decoding for Masked Diffusion MT（EMNLP 2026, arXiv 2608.22274） | 掩码扩散做 MT，处理长度问题 | 整句翻译，长度在解码前定死，不涉及流式或修订。可以作为"扩散 MT 的长度问题"的佐证 |
| 低 | PURL：When Should DLMs Reconsider Their Commitments?（arXiv 2611.11551，已撤稿） | 扩散模型学习何时修订已解码 token | 任务是推理和代码，没有翻译；已撤稿 |
| 低 | Opportunistic Decoding with Timely Correction（ACL 2020）、Revision-controllable decoding（2023）、Hikari（2026-03） | 同一模型的修订机制 | 经典基线 / 相关工作 |

## 对 ACL main 投稿的影响

1. **组合是新的，但每个部件都有先例。** 审稿人很可能概括为"FReTNA 的思路 + ME-DLM 的编辑表示 + SSBD 的设定"。所以论文的贡献不能只靠"提出一个扩散 reviser"，需要至少两条站得住的东西：
   - **实证上的帕累托优势：** 在质量、稳定性（NE）、端侧耗时三项上同时优于 SSBD + mask-k、hidden buffer、FReTNA / LevT reviser 和同规模自回归 reviser。**这是目前最大的缺口：pilot 中所有 reviser 都还没超过"不修改"。**
   - **分析或资源类贡献：** H1 的发现（修订是大窗口内的稀疏小编辑，而不是尾部修改）、Late-Disambiguation 评测集、带人工核验的最小修订标注数据。
2. **这个方向在快速升温。** 2026 年 7–10 月已经出现三篇来自 Microsoft 和北大/时空壶的相关工作。建议主实验一旦成立就尽早挂 arXiv 占位。
3. **相对 proposal，新增的必比基线：**
   - FReTNA 或 LevT 式 NAR reviser；
   - hidden editable buffer（prefix-to-prefix）；
   - stable-prefix（Dynamic Lagging）；
   - ME-DLM 式单 token 插入编辑（作为对齐画布的消融）。
4. **需要调整的创新点表述：** 把"对齐画布"从方法创新改为实现选择，引用 ME-DLM。主打的创新点应该是：
   - 草稿条件下的流式修订问题定义；
   - 门控 + K 步的算力-稳定性旋钮；
   - 端侧实测；
   - 修订局部性分析和评测集。

## 来源

- FReTNA https://arxiv.org/abs/2012.14681
- ME-DLM https://arxiv.org/abs/2605.09603
- SSBD https://arxiv.org/abs/2509.21740
- PDO https://arxiv.org/abs/2609.26427
- Dynamic Lagging https://arxiv.org/abs/2609.05799
- Prefix-to-Prefix https://arxiv.org/abs/2607.13158
- Edge self-correcting ST https://arxiv.org/abs/2610.07545
- Length-Adaptive Masked Diffusion MT https://arxiv.org/abs/2608.22274
- PURL https://arxiv.org/abs/2611.11551
- Hikari https://arxiv.org/abs/2603.11578
- Self-training reduces flicker (EACL 2023) https://aclanthology.org/2023.eacl-main.270.pdf
