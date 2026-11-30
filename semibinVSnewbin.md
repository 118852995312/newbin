# SemiBin2 vs NewBin 全流程、输入与输出对比

> 本文档对照上游原版 **SemiBin2**（[`SemiBin/`](../SemiBin/)）与重构后的 **NewBin**（[`newbin/`](./)）真实代码，从**整体流程与步骤差异**、**输入数据**、**输出数据**三个维度进行系统对比。

---

## 一、整体流程对比（核心步骤差异）

两者本质上都是 **`Contigs → 特征表示 → 深度嵌入 → 聚类分箱（Bins / MAGs）`** 的过程，但 NewBin 在特征工程、网络结构、图聚类以及评测闭环上做了全面重构。

### 1.1 端到端流程总览

```text
【SemiBin2 原版流程】
  contigs.fa + BAM / 丰度表
        │
        ▼  1. 特征生成 (generate_sequence_features_*)
  data.csv (136+2N 或 136+N 维) + data_split.csv
        │
        ▼  2. 模型训练 (train_self / 12种单样本预训练模型)
  model.pt (M<5 只吃 136 维 k-mer；M>=5 动态 136+N 维)
        │
        ▼  3. 嵌入 + 图/密度聚类 (bin_short / bin_long)
  嵌入空间 ∩ k-mer 空间双 k-NN 图 → Infomap (短读长) / DBSCAN (长读长)
        │
        ▼  4. 重聚类与过滤 (recluster + write_bins)
  output_bins/*.fa.gz + bins_info.tsv + contig_bins.tsv


【NewBin 重构流程】
  contigs.fa + BAM / 丰度表 / (或联调数据 ctg2genome + coverage + links)
        │
        ▼  1. 统一特征与物理边提取 (prepare_for_newbin.py / generate_sequence_features_*)
  data.csv (固定 148 维：136 kmer + 11 cov slots + 1 length) + pe_links.csv
        │
        ▼  2. 统一架构联合/独立训练 (train_self，支持 --train-from-many)
  model.pt (NewBinModel 双流解耦 + g(L)门控 + 动态损失隔离，全场景权重通用)
        │
        ▼  3. 双轨增强图构建与聚类 (newbin bin)
  嵌入空间 k-NN 图 + PE 物理连接边融合 → Leiden 社区划分 (+ 可选 recluster)
        │
        ▼  4. 分箱输出与内置基准评测 (newbin evaluate)
  output_bins/*.fa + contig_bins.tsv + eval/ (HQ/MQ、ARI/NMI、短序列拯救率)
```

---

### 1.2 四大核心步骤逐一对比

| 阶段 | SemiBin2（原版） | NewBin（重构版） | 核心改进点 |
| :--- | :--- | :--- | :--- |
| **Step 1：特征生成** | • 仅提取 `136` 维 4-mer + 原始 coverage 均值/方差<br>• **`M < 5` 时训练阶段直接切掉 coverage**（`train_data[:, :136]`）<br>• `M >= 5` 时按 `136 + N` 动态拼接，维度随样本数变化 | • 统一提取 **固定 148 维**：`136` 维 4-mer + `11` 维物理三解耦 Coverage 槽位（`1 Level + 5 Shape + 5 Log_ID`）+ `1` 维 `length`<br>• **`M < 5` 保留自身覆盖度**并零填充对齐至 11 维槽位<br>• 新增 **PE 双端测序物理连接边**提取/聚合（`pe_links.csv`） | 消除 `M < 5` 信息浪费与 `M >= 5` 维度漂移；引入 PE 物理桥接边专门拉回短序列/质粒 |
| **Step 2：模型训练** | • 单流全连接网络（`Semi_encoding_single/multiple`），输入维度不固定<br>• NT-Xent 对比损失，多样本场景无法跨数据集通用预训练<br>• 内置 12 套单样本环境预训练权重 | • **双流解耦网络 `NewBinModel`**（`K-mer Encoder` 136→256→64 + 长度自适应门控 `g(L)` + `Coverage Encoder` 11→64→32 → `Linear(96→100)`）<br>• 支持 `--train-from-many` 多样本联合训练单个全局权重<br>• **动态损失隔离**：`InfoNCE / Hinge` 主损失 + 仅在 `M >= 5` 时启用共丰度辅助损失 `L_co` | 网络参数维度 100% 恒定，单套模型同时兼容单样本与多样本，支持 L2 超球面余弦度量与欧氏度量 |
| **Step 3：建图与聚类** | • 短读长：构建“嵌入空间 ∩ k-mer 空间”双 k-NN 交集图（单样本乘 coverage KL 散度边权），运行 **Infomap** 聚类<br>• 长读长：12 组 `eps` 的 **ensemble DBSCAN** + 标记基因 F1 贪心选 bin | • 构建**双轨增强图**：以嵌入空间 k-NN 为语义骨架，叠加 **PE 物理直连边权**（`pe_alpha * tanh(count / pe_theta)`）并切断 `cannot-link` 边<br>• 使用 **Leiden** 算法进行社区切分（节点按 contig 长度加权），同时保留 `bin_long` 长读长路径与 `HDBSCAN` 消融基线 | 用 Leiden + PE 物理连通替代纯嵌入/k-mer 交集与 Infomap，提高复杂菌群与短序列召回 |
| **Step 4：重聚类与评估** | • 短读长默认开启基于 `marker.hmm` 的 `recluster`（K-Means 拆分混合 bin），最后 `write_bins` 按 `minfasta`（默认 200 kb）输出<br>• **无内置基准评测模块**，需外部工具（CheckM2 / AMBER）评估 | • 支持 `recluster`，在无 `hmmsearch` 环境（`RECLUSTER="auto"`）时自动跳过避免报错<br>• **内置 `newbin evaluate` 基准评测模块**，直接输出 MIMAGS 分级（HQ/MQ/LQ）和按长度分层的短序列/质粒拯救率 | 增加无 `hmmsearch` 降级保护，并将分箱与科研评测（含短序列拯救能力）打通为一体化流水线 |

---

## 二、模型训练深度对比（核心模块详述）

本节对照原版 [`SemiBin/self_supervised_model.py`](../SemiBin/SemiBin/self_supervised_model.py) / [`SemiBin/semi_supervised_model.py`](../SemiBin/SemiBin/semi_supervised_model.py) 与重构版 [`newbin/model.py`](./newbin/model.py) / [`newbin/loss.py`](./newbin/loss.py)，从 5 个维度展开模型训练细节差异。

### 2.1 模型训练全维度对比表

| 对比维度 | SemiBin2（原版） | NewBin（重构版） |
| :--- | :--- | :--- |
| **网络架构** | **无独立丰度分支**，单流孪生 MLP（`Semi_encoding_single` / `Semi_encoding_multiple`）：<br>`Linear(n_features → 512) → BN → LeakyReLU → Dropout(0.2) → Linear(512 → 512) → BN → LeakyReLU → Dropout(0.2) → Linear(512 → 100)`<br>• `M < 5`：`n_features = 136`（丢弃丰度，不进网络）<br>• `M ≥ 5`：`n_features = 136 + N`（丰度直接拼接到 k-mer 后混合输入） | **双流解耦网络 `NewBinModel`**（含独立丰度分支）：<br>• `K-mer Encoder`：`Linear(136 → 256) → BN → LeakyReLU(0.01) → Dropout(0.2) → Linear(256 → 64)`，输出 `z_K`<br>• **长度自适应门控 `g(L)`**：`log(1+L) → Linear(1 → 1) → Sigmoid`，计算 `z_K_gated = g(L) * z_K`<br>• `Coverage Encoder`：`Linear(11 → 64) → BN → LeakyReLU(0.01) → Dropout(0.2) → Linear(64 → 32)`，输出 `z_C`<br>• `Fusion`：拼接 `[z_K_gated, z_C]` → `Linear(96 → 100)` |
| **嵌入空间度量** | 自由欧氏空间（100 维向量无归一化） | 默认 **L2 单位超球面**（`l2_norm=True`，余弦度量），同时支持切换欧氏度量做消融对比 |
| **训练样本对构造** | • **正对**：仅依赖 `data_split.csv`（长 contig 切半）<br>• **负对**：每轮全库随机采样，上限 `min(n_must_link*500, 4,000,000)` | • **正对**：支持外部 `data_split` / `must_link`；若缺失则利用 `Dropout(0.2)` 扰动生成同序列双视图（SimCLR/SimCSE 范式）<br>• **负对**：每轮按 `neg_ratio` 均衡重采样（`sample_balanced_pairs`），防止负样本淹没正样本 |
| **损失函数** | 单一**欧氏对比铰链损失**：<br>`y * d² + (1-y) * max(0, 1-d)²`（margin=1.0） | **多任务联合损失 `MetagenomicPipelineLoss`**：<br>• 主损失 `L_main`：默认 **InfoNCE (`SupConLoss`)**，兼容 `ContrastiveHingeLoss`<br>• 辅助损失 `L_co`：仅在 `M ≥ 5` 时约束 `z_C` 对齐原始 `Shape` 相关系数（`M < 5` 自动置 0 隔离） |
| **优化器与调度** | `Adam(lr=1e-3)` + `StepLR(step_size=1, gamma=0.9)`，无梯度裁剪 | `AdamW(lr=1e-3)` + `CosineAnnealingLR(eta_min=1e-5)` + **梯度裁剪**（`max_norm=5.0`） |
| **跨样本通用性** | `M < 5` 丢弃 coverage；`M ≥ 5` 维度随样本数 `136+N` 变化，多样本无法复用预训练权重 | 固定 148 维输入槽位，支持 `--train-from-many` 多样本联合训练出通用 `model.pt` |

### 2.2 前向输出与损失计算流转对比（拿到 `[B, 100]` 之后怎么算 Loss？）

训练时，两者均采用**孪生网络成对输入**（一个 batch 包含 `B` 对特征 `x1, x2` 及正负标签 `labels`），但前向输出的产物与后续计算 Loss 的路径截然不同：

| 流转步骤 | SemiBin2（原版） | NewBin（重构版） |
| :--- | :--- | :--- |
| **1. 特征拆解与前向输出** | 整条 `x1, x2` 直接过同一单流 MLP，仅返回最终嵌入：<br>• `emb1, emb2`：**`[B, 100]`** | `x1, x2`（`[B, 148]`）拆为 `x_kmer`(136) + `x_cov`(11) + `len_val`(1)，`forward(..., return_zc=True)` 同时返回两路输出：<br>• `z1, z2`：**`[B, 100]`**（`z_K_gated` 与 `z_C` 拼接融合并 L2 归一化）<br>• `zc1, zc2`：**`[B, 32]`**（`cov_encoder` 在拼接前吐出的中间丰度表征） |
| **2. 主损失计算（基于 `[B, 100]`）** | 仅在同一对 `(emb1[i], emb2[i])` 之间算欧氏距离 $d_i = \lVert \text{emb}_{1,i} - \text{emb}_{2,i} \rVert_2$，按 `labels`（$y_i \in \{1,0\}$）求逐对 Hinge 平方均值：<br>$\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B}\big[ y_i d_i^2 + (1 - y_i)\max(0, 1 - d_i)^2 \big]$ | `z1, z2` 先算 **`[B, B]` 全批次余弦相似度矩阵** $S_{ij} = \frac{\hat{z}_{1,i} \cdot \hat{z}_{2,j}}{\tau}$（$\tau=0.1$），再在正样本行（$\text{Pos}=\{i \mid y_i > 0.5\}$）上算双向对称交叉熵：<br>$\mathcal{L}_{12} = -\frac{1}{\lvert \text{Pos} \rvert}\sum_{i\in\text{Pos}}\log\frac{\exp(S_{ii})}{\sum_{j=1}^B\exp(S_{ij})}$<br>$\mathcal{L}_{21} = -\frac{1}{\lvert \text{Pos} \rvert}\sum_{i\in\text{Pos}}\log\frac{\exp(S_{ii})}{\sum_{j=1}^B\exp(S_{ji})}$<br>$\mathcal{L}_{\text{main}} = \frac{1}{2}(\mathcal{L}_{12} + \mathcal{L}_{21})$<br>*(注：若整批无正样本，则退化为 $\frac{1}{B}\sum_i \max(0, S_{ii})$；切换 `hinge` 消融时则同左式)* |
| **3. 辅助损失计算（基于 `[B, 32]`）** | ❌ **无**（没有独立丰度向量，也不单独约束丰度分支） | ✅ **专门监督 `zc1, zc2`（`[B, 32]`）**：从 `x1, x2` 提取原始对数相对丰度 `d_shape1, d_shape2`，计算 `MSE(cos(zc1, zc2), cos(d_shape1, d_shape2))` 得到 `co_loss`（`M < 5` 时自动置 0 隔离） |
| **4. 汇总与反向传播** | `loss.backward()` → `Adam.step()` | `total_loss = main_loss + 0.1 * co_loss` → `loss.backward()` → 梯度裁剪（`max_norm=5.0`）→ `AdamW.step()` |

* **从“单一欧氏 Hinge Loss”升级为“超球面 InfoNCE + 共丰度辅助约束 `L_co`”**：
  * SemiBin2 只优化成对欧氏距离与固定 `margin=1.0`，高维自由空间容易出现尺度漂移。
  * NewBin 默认在 L2 归一化超球面上使用 InfoNCE 对比损失（批次内同时与多个负样本拉远、同源正样本拉近），并在多样本场景（`M ≥ 5`）额外叠加 `CoAbundanceAuxiliaryLoss`，强制 Coverage 分支忠实保留跨样本共丰度相关性。
* **关键设计意图**：分箱推理阶段（`return_zc=False`）只需 `[N, 100]` 用于建图；仅在训练阶段通过 `return_zc=True` 把拼接前的 **`zc1, zc2` (`[B, 32]`)** 单独交出来给 `CoAbundanceAuxiliaryLoss`，从而在不干扰 `K-mer Encoder` 和 `g(L)` 的前提下，精准保住 Coverage 分支的跨样本共丰度相关性。

---

## 三、输入数据对比

### 3.1 原始输入文件对比

| 输入类别 | SemiBin2（原版） | NewBin（重构版） |
| :--- | :--- | :--- |
| **组装序列（必需）** | `-i contigs.fa`（支持 `.gz/.bz2/.xz`） | `-i contigs.fa`（保持兼容） |
| **丰度 / 比对文件** | `-b *.sorted.bam`（由 `bedtools genomecov` 计算）或 `-a` (`strobealign-aemb` 丰度表，$\ge 5$ 个) | 支持 `-b *.sorted.bam` / `--abundances`；联调流水线中也可通过 `prepare_for_newbin.py` 直接读取 `.coverage` 深度表 |
| **PE 物理连接边（新增）** | ❌ 不支持 | ✅ 支持 `--pe-links pe_links.csv`（3 列：`ctg1, ctg2, pairs_bothMQ20`），未传文件时也可从 BAM 直接流式解析跨 contig 配对读段 |
| **参考真值（评测用）** | ❌ 命令行不接收真值标签 | ✅ `newbin evaluate` 支持 `-g ground_truth.tsv`（`ctg_id, genome_id`）进行基准评测 |
| **联调适配器输入** | ❌ 无 | ✅ `prepare_for_newbin.py` 读取 `ctg2genome/*.tsv`、`coverage/*.coverage`、`links/*.contig_links.highconf.tsv` |

### 3.2 中间特征矩阵 `data.csv` 结构对比

| 对比项 | SemiBin2（原版） | NewBin（重构版） |
| :--- | :--- | :--- |
| **列数与维度** | 动态变化：`136 + 2N`（`M<5`）或 `136 + N`（`M>=5`） | **固定 148 列**：`136`（4-mer）+ `11`（Coverage 槽位）+ `1`（`length`） |
| **k-mer 特征** | 136 维正反向互补合并 4-mer 频率（`min_len` 默认按短序列比例自动取 1000 或 2500 bp） | 136 维 4-mer 频率（与原版一致；联调脚本 `prepare_for_newbin.py` 默认过滤 `min_len = 1000`） |
| **Coverage 特征** | 原始均值 / 方差；`M < 5` 时训练阶段直接丢弃 | 物理三解耦：`cov_level`(1) + `cov_shape_0..4`(5) + `cov_log_id_0..4`(5)，`M < 5` 时做零填充 |
| **序列长度列** | 不在 `data.csv` 中作为特征输入网络 | 新增 `length` 列，作为门控网络 `g(L)` 的输入以自适应调节短/长 contig 权重 |

**为什么 NewBin 要把输入拆成 `k-mer(136) + Coverage(11) + length(1)`？**
* **SemiBin2 的做法**：把所有输入特征直接送入同一组 `512→512→100` 全连接层，短 contig 的 4-mer 统计噪音会直接污染整体表征，且缺少序列长度信号。
* **NewBin 的设计原因**：将序列组成（`z_K`）与丰度特征（`z_C`）拆开独立编码，并引入长度门控 `g(L) = Sigmoid(Linear(log(1 + L)))` **专门对 k-mer 分支做乘法调制**（`z_K_gated = g(L) * z_K`，再与 `z_C` 拼接融合）：
  * **长 contig**：4-mer 频率统计稳定，`g(L)` 给出高权重，充分保留序列组成特征；
  * **短 contig / 质粒**：4-mer 统计波动大（或质粒自身组成偏离宿主），`g(L)` 自动压低不可靠的 `z_K` 权重，让模型更多依赖稳定的丰度分支 `z_C`（配合后续建图阶段的 PE 物理连接边），避免被短序列 k-mer 噪音带偏。

---

## 四、输出数据对比

### 4.1 分箱产物对比（两者共有，细节有升级）

| 输出文件 / 目录 | SemiBin2（原版） | NewBin（重构版） | 说明 |
| :--- | :--- | :--- | :--- |
| **`contig_bins.tsv`** | 2 列：`contig`, `bin` | 2 列：`contig`, `bin` | 每条参与聚类的 contig 对应的最终分箱编号 |
| **`output_bins/`** | `SemiBin_*.fa.gz`（或 `.fa`） | `bin.<id>.fa`（或按 `--output-tag` 命名） | 仅保留总碱基 $\ge$ `minfasta`（默认 `200 kb`）的分箱 FASTA |
| **`bins_info.tsv` / `recluster_bins_info.tsv`** | 各保留 Bin 的 `filename, nbps, nr_contigs, N50, L50` | 同左（支持重聚类前后对照输出） | 用于检查生成了多少个合格 Bin 及大小分布 |
| **`model.pt`** | 单样本或当前运行独立生成的模型权重 | 支持多样本联合训练输出的通用权重（如 `newbin_run/joint_model/model.pt`） | NewBin 的模型可直接跨样本、跨 $M$ 规模复用 |

### 4.2 NewBin 新增的基准评测与日志产物

当运行 `newbin evaluate`（或通过 `run_pipeline.sh` 自动化流水线）时，额外在 `eval/` 目录下生成 4 份结构化报告（SemiBin2 原版无此产出）：

1. **`evaluation_report.txt`**：终端格式化评测看板，一眼查看全局质量与短序列拯救效果。
2. **`evaluation_summary.tsv`**：全局汇总指标表，包含：
   * `High_Quality_MAGs (HQ)`（完整度 $\ge 90\%$ 且污染度 $< 5\%$）、`Medium_Quality_MAGs (MQ)`、`Low_Quality_MAGs (LQ)`、`Over_Contaminated`
   * `Mean_Completeness`、`Mean_Contamination`、`Mean_F1_Score`、`ARI`、`NMI`、`Binned_BP_Rate`
   * 短序列核心指标：`Short_Rescue_Rate_Count`、`Short_Rescue_Rate_BP`、`Short_Binned_Rate_Count`
3. **`evaluation_details.tsv`**：逐基因组明细表，记录每个参考物种的最佳匹配 `Best_Bin`、完整度、污染度、F1 与短序列（`< 2000 bp`）归入比例。
4. **`evaluation_strata.tsv`**：长度分层对照表，分别统计 **`< 2000 bp`（短序列/质粒）**、**`2000 - 5000 bp`**、**`>= 5000 bp`** 三个区间的总条数、成功归入数、条数/碱基拯救率与分箱率。
5. **流水线运行日志**：`run_pipeline.sh` 会输出各样本独立日志 `newbin_run/<样本>/pipeline.log` 与全局汇总日志（如 `bin_and_eval.log`）。
