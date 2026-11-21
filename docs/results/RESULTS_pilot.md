# 最小验证：扩散 reviser vs 自回归 reviser（2026-11-14，进行中）

## 设置

- **数据：** 在 WMT zh→en 上，用 Qwen2.5-1.5B 零样本做前缀重译得到修订日志，再构造（源文前缀、已提交译文、草稿窗口 24 词）→ 目标窗口。
  - 小数据：newstest2018 的 1000 句 → 7040 条训练样本；
  - 大数据：再加 WMT19 训练集 6000 句 → 46587 条训练样本；
  - 测试集：newstest2018 中按句子划出的 707 条（revise 360、keep 229、keep_hard 118）。
- **骨干：** 两个 reviser 都基于 Qwen3-0.6B。自回归 reviser 用原版 Qwen3-0.6B；扩散 reviser 用 Qwen3-0.6B-diffusion-mdlm。两者都做全参数微调，wmt18 数据训 3 个 epoch，大数据训 2 个 epoch。
- **扩散画布：**
  - flat（平铺）：目标 token 依次排开，末尾留空位；
  - aligned（对齐）：每个草稿 token 固定占一个位置，后面跟 2 个插入空位，最后一个 token 后面跟 8 个。
- **指标：** 先归一化大小写和标点，再按词计算编辑距离。残余编辑比 = Σed(pred, target) / Σed(draft, target)，**小于 1 才说明比"不修改"更好**。耗时为 V100、batch=1 下每条样本的时间。

## 结果（归一化后）

| 系统 | 修订类：变好 / 变差 | keep 不改 | keep_hard 不改 | 残余编辑比 | 新增重复词 | 前向次数 | ms/条 |
|---|---|---|---|---|---|---|---|
| 自回归，wmt18 | 11.7% / 9.7% | 91.7% | 78.0% | 1.130 | 0% | 18.3 | 1033 |
| 扩散 flat，wmt18，K=4 | 8.9% / 48.1% | 58.5% | 33.9% | 1.517 | 36.2% | 3.2 | 169 |
| 扩散 aligned，wmt18，K=2 | 8.1% / 13.1% | 89.1% | 70.3% | 1.062 | 0.6% | 1.6 | 82 |
| 扩散 aligned，wmt18，K=4 | 7.5% / 10.8% | 90.0% | 78.0% | **1.047** | 0.3% | 2.7 | 143 |
| 扩散 aligned，大数据，K=1 | **17.8%** / 19.2% | 86.9% | 56.8% | 1.064 | — | 1 | **54** |
| 扩散 aligned，大数据，K=2 | 11.9% / 15.6% | 93.9% | 76.3% | 1.082 | — | 1.5 | 78 |
| 扩散 aligned，大数据，K=4 | 10.8% / 18.3% | 93.0% | 78.0% | 1.072 | — | 2.4 | 126 |
| 扩散 aligned，大数据，从全 mask 开始，K=8 | 10.8% / 9.4% | 91.7% | 79.7% | 1.067 | — | 8 | 426 |
| 自回归，大数据* | 16.9% / 17.7% | 87.3% | 71.6% | 1.232 | — | 18.1 | 1021 |

\* 自回归大数据模型只评测了 693/707 条（运行被中断），比例按这 693 条计算。

## 结论

1. **平铺画布不可行：** 插入一个词后，后面所有位置都要后移；各位置并行独立预测，移不移各猜各的，导致 36% 的样本出现新增重复词，比如 "will will"、"computer computer"。这印证了 proposal 中"变长是核心问题"的判断。
2. **对齐画布解决了这个问题：** 重复词降到 0.3%。扩散 reviser 在保留类样本上和自回归一样稳定（不改率 90–94%），整体残余编辑比与自回归持平或略好，**速度快 7–19 倍**：1–2.4 次前向，54–126 ms，自回归是 1033 ms。
3. **用草稿初始化优于从全 mask 开始；** 大约 2 步之后，再增加步数基本没有收益。
4. **所有系统都还没有超过"不修改"**（残余编辑比都大于 1），数据扩大 6.6 倍后也是如此。主要瓶颈是训练和评测目标本身：目标窗口来自 drafter 的重译，混有大量随意的换说法。从样例看，模型常常能改对真正的错误（比如 "higher" 改成 "less"、"Provincial" 改成 "The provincial"），但这类修改在带噪目标上得不到体现。

## 下一步（按优先级）

1. **改善标签：** 按 proposal §3.4，让大 LLM 做"只在出错时修改"的最小修订标注，并用 COMET-QE 过滤，替代"drafter 重译窗口"作为目标。这是能否得出可信结论的前提。
2. **改善评测：** 引入语义指标（如 COMET 或 LLM 评判），或在人工核验的子集上评测，避免把"换个说法"算作错误。
3. **换 drafter：** 用经过前缀训练的 drafter 重新生成数据，减少 neutral 类修订（目前占 59%）。

## De-risk: clean LLM minimal-edit labels (Qwen3-8B annotator), 2026-11-14

Train 14,982 windows (5,706 fix / 9,276 keep), test 1,510 (534 fix / 976 keep), raw word-level metrics
(normalized residual in brackets).

| reviser | residual edit ratio | fix: error red. | fix: improved / worsened | keep unchanged | ms/call |
|---|---|---|---|---|---|
| no change | 1.000 | 0 | 0 / 0 | 100% | 0 |
| diffA_clean K=1 | 1.020 (1.083) | 5.7% | 17.2% / 6.9% | 90.2% | 54 |
| diffA_clean K=2 | 0.958 (1.013) | 7.0% | 14.4% / 3.2% | 96.2% | 63 |
| diffA_clean K=4 | 0.956 (1.013) | 6.9% | 14.0% / 2.8% | 96.6% | 78 |
| ar_clean | 0.944 (1.003) | 10.8% | 25.5% / 6.6% | 96.4% | 1084 |

First net gain below 1 (raw) for both revisers; diffusion K=2 reaches ~the AR quality at 17x lower latency
(HF implementations, not yet optimized). Gains are small: fix windows are mostly source-fidelity errors
(wrong names/numbers, dropped words; median edit distance 2), which a 0.6B model with 15k examples rarely
catches. Next: more labelled data (train12 72k + drafter windows), data-scaling check (half data), tau sweep.

### 2026-11-14 evening
- tau sweep (diffA_clean K=4, dev): 0.7 1.149 / 0.8 1.083 / 0.9 1.091 / 0.95 1.124 / 0.99 1.369 residual -> keep 0.9.
- data scaling (test, K=4): half data (7.5k) 0.971, full (15k) 0.956 -> more data helps; next: 87k (wmt18 + train12 clean).
- drafter v4 (LoRA on Qwen3-8B KD targets, chat prompt): offline BLEU 19.85 on dev100 (v2 15.5, v3-chat 14.3,
  zero-shot 20.7, teacher 29.3); streaming k=4/8/16: 17.1 / 20.0 / 20.1. Noisy WMT references were the drafter's problem.
