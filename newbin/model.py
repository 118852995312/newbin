"""
NewBin 模型定义文件（待实现）
===========================

本文件是 NewBin 的模型搭建入口，用于替代 SemiBin 中的：
  - semi_supervised_model.py  (孪生网络架构 + 半监督训练)
  - self_supervised_model.py  (自监督对比学习训练循环)

需要实现的接口
--------------
所有模型类必须满足以下接口，才能被 cluster.py / long_read_cluster.py 使用：

    model.eval()                        # 切换推理模式
    model.embedding(x: torch.Tensor)    # 返回嵌入向量，shape [batch, embed_dim]
    model.save_with_params_to(path)     # 保存模型到磁盘

同时，训练函数 train_model() 需要返回满足上述接口的模型对象。

data.csv 的特征维度
------------------
    - is_combined=False（BAM < 5）：只用前 136 列 k-mer，输入维度为 136
    - is_combined=True （BAM ≥ 5）：k-mer + coverage 全表，输入维度为 136 + N

参考 SemiBin 原架构（可保留或完全替换）
----------------------------------------
    encoder: Linear(num -> 512) -> BatchNorm1d -> LeakyReLU -> Dropout(0.2)
             Linear(512 -> 512) -> BatchNorm1d -> LeakyReLU -> Dropout(0.2)
             Linear(512 -> 100)   # 100 维嵌入
"""

import os
import logging
from typing import Optional, List, Tuple, Union, Dict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .loss import (
    extract_shape_features,
    CoAbundanceAuxiliaryLoss,
    ContrastiveHingeLoss,
    SupConLoss,
    MetagenomicPipelineLoss,
)

logger = logging.getLogger('NewBin')


# ===========================================================================
#  TODO: 在这里实现你自己的模型架构
# ===========================================================================

PRETRAINED_M: int = 5
FIXED_COV_DIM: int = 2 * PRETRAINED_M + 1  # 11 维 (1 level + 5 shape + 5 log_id)
PRETRAINED_NUM_FEATURES: int = 136 + FIXED_COV_DIM + 1  # 148 维


class NewBinModel(nn.Module):
    """
    NewBin 双分支特征编码模型（k-mer 门控编码 + Coverage 编码 + Linear 融合网络）。

    预训练模型架构特性：
    1. 固定超参 M = 5：Coverage 输入层固定为 2M + 1 = 11 维。
    2. 当样本数 M < 5 时：由自身样本 BAM 计算 coverage 得到 level 与 log_id 真实特征，经零填充对齐 11 维后由 Coverage 编码器正常提取特征；若完全无 Coverage 输入（纯 k-mer 模式）则平滑置零降级。
    3. 当样本数 M >= 5 时：优选 5 个高置信代表性样本，提取 11 维多样本共丰度特征并由 Coverage 编码器提取 32 维特征。
    4. 融合网络：固定拼接 64 维 k-mer 嵌入与 32 维 Coverage 嵌入得到 96 维，
       通过固定的 Linear(96 -> 100) 输出最终嵌入向量。神经网络结构和权重维度 100% 恒定。
    5. 超球面归一化：支持可选的 L2 归一化开关（l2_norm=True，投影到单位超球面上）。

    Parameters
    ----------
    num_features : int, optional
        输入特征维度，默认为预训练规范 148 维（136 维 k-mer + 11 维 Coverage + 1 维 length）。
    kmer_hidden_dim : int, optional
        k-mer MLP 隐层维度，默认为 256。
    cov_hidden_dim : int, optional
        Coverage MLP 隐层维度，默认为 64。
    embed_dim : int, optional
        最终输出嵌入向量维度，默认 100。
    l2_norm : bool, optional
        是否在融合输出端应用 L2 超球面归一化（默认 True，用于 cos/InfoNCE 体系；为 False 时用于欧氏 Hinge 体系）。
    cov_input_dim : int, optional
        Coverage 编码器输入维度，固定为 11 维（对应 M=5）。
    """

    def __init__(
        self,
        num_features: int = PRETRAINED_NUM_FEATURES,
        kmer_hidden_dim: int = 256,
        cov_hidden_dim: int = 64,
        embed_dim: int = 100,
        l2_norm: bool = True,
        cov_input_dim: int = FIXED_COV_DIM
    ):
        super().__init__()
        self.num_features = num_features
        self.kmer_hidden_dim = kmer_hidden_dim
        self.cov_hidden_dim = cov_hidden_dim
        self.embed_dim = embed_dim
        self.l2_norm = l2_norm
        self.cov_input_dim = cov_input_dim

        # ---------------------------------------------------------------
        # 1. k-mer 编码器分支 (输入 136 维 -> 隐层 -> 64 维 z_embedding)
        # ---------------------------------------------------------------
        self.kmer_encoder = nn.Sequential(
            nn.Linear(136, kmer_hidden_dim),
            nn.BatchNorm1d(kmer_hidden_dim),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(p=0.2),
            nn.Linear(kmer_hidden_dim, 64),
        )

        # ---------------------------------------------------------------
        # 2. 长度自适应门控网络 g(L)
        #    输入: log(1 + L) -> Linear(1, 1) -> Sigmoid -> 权重 g
        # ---------------------------------------------------------------
        self.gate = nn.Sequential(
            nn.Linear(1, 1),
            nn.Sigmoid(),
        )

        # ---------------------------------------------------------------
        # 3. Coverage 编码器分支 (输入固定 11 维 -> 隐层 -> 32 维 z_C)
        # ---------------------------------------------------------------
        self.cov_encoder = nn.Sequential(
            nn.Linear(self.cov_input_dim, cov_hidden_dim),
            nn.BatchNorm1d(cov_hidden_dim),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(p=0.2),
            nn.Linear(cov_hidden_dim, 32),
        )

        # ---------------------------------------------------------------
        # 4. 融合网络 (固定 Linear(96 -> 100)，恒定结构保证预训练权重通用)
        # ---------------------------------------------------------------
        self.fusion = nn.Linear(64 + 32, embed_dim)

    def embedding(self, x: torch.Tensor, length: torch.Tensor = None, return_zc: bool = False, l2_norm: bool = None):
        """
        生成嵌入向量（cluster.py / 推理使用，或训练时同时提取 Coverage 嵌入）。

        Parameters
        ----------
        x : torch.Tensor, shape [batch_size, num_features]
            特征张量。前 136 列为 k-mer，最后一列为 contig 长度 length，中间为 coverage（可选）。
        length : torch.Tensor, optional, shape [batch_size, 1]
            若单独传入长度张量，则优先使用该参数。
        return_zc : bool, optional
            是否同时返回 Coverage 分支输出 z_c (32 维)。默认为 False。
        l2_norm : bool, optional
            是否在最终输出端应用 L2 超球面归一化。若为 None 则使用实例属性 self.l2_norm。

        Returns
        -------
        out : torch.Tensor, shape [batch_size, embed_dim] (固定为 100 维)
            如果 return_zc=True，则返回元组 (out, z_c)
        """
        # 1. 解析 k-mer、Coverage 与 length 切片
        if length is not None:
            x_kmer = x[:, :136]
            x_cov = x[:, 136:]
            len_val = length.view(-1, 1).float()
        elif x.shape[1] > 136:
            x_kmer = x[:, :136]
            x_cov = x[:, 136:-1]
            len_val = x[:, -1:].float()
        else:
            x_kmer = x
            x_cov = torch.empty(x.size(0), 0, device=x.device)
            len_val = torch.full((x.size(0), 1), 1000.0, device=x.device, dtype=torch.float32)

        # 2. k-mer MLP 编码得到 64 维 z_embedding
        z_kmer = self.kmer_encoder(x_kmer)

        # 3. 门控网络：log(1 + L) -> Linear -> Sigmoid -> g(1)
        log_l = torch.log1p(torch.clamp(len_val, min=0.0))
        g = self.gate(log_l)

        # 4. 门控调制：g(1) * z_embedding(64)
        z_kmer_gated = z_kmer * g

        # 5. Coverage 编码与自适应补齐 / 置零降级
        batch_size = x.size(0)
        if x_cov.shape[1] == self.cov_input_dim:
            z_c = self.cov_encoder(x_cov)
        elif x_cov.shape[1] > self.cov_input_dim:
            # 若输入列数多于 11 维，截取前 11 维保持兼容
            z_c = self.cov_encoder(x_cov[:, :self.cov_input_dim])
        elif x_cov.shape[1] > 0:
            # 当样本数 M < 5 且未预先补齐时 (如输入 3 维单样本 Coverage):
            # 自动在右侧填充 0 至 11 维，正常由 Coverage 编码器提取 32 维特征，不丢失自身丰度信息！
            pad = torch.zeros((batch_size, self.cov_input_dim - x_cov.shape[1]),
                              device=x.device, dtype=x.dtype)
            x_cov_padded = torch.cat([x_cov, pad], dim=-1)
            z_c = self.cov_encoder(x_cov_padded)
        else:
            # 纯 k-mer 模式 (完全无 Coverage 输入，列数为 0): 平滑置零降级
            z_c = torch.zeros((batch_size, 32), device=x.device, dtype=x.dtype)

        z_concat = torch.cat([z_kmer_gated, z_c], dim=-1)  # 恒定 64 + 32 = 96 维
        out = self.fusion(z_concat)                        # 恒定 96 -> 100 维

        # 6. 超球面投影 (L2 归一化)
        apply_norm = self.l2_norm if l2_norm is None else l2_norm
        if apply_norm:
            out = F.normalize(out, p=2, dim=-1)

        if return_zc:
            return out, z_c
        return out

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        len1: torch.Tensor = None,
        len2: torch.Tensor = None,
        return_zc: bool = False
    ):
        """
        孪生前向传播（训练对比学习时使用）

        Parameters
        ----------
        x1, x2 : torch.Tensor
        len1, len2 : torch.Tensor, optional
        return_zc : bool, optional
            若为 True，返回 ((emb1, emb2), (zc1, zc2))，供联合损失函数使用。
        """
        if return_zc:
            emb1, zc1 = self.embedding(x1, len1, return_zc=True)
            emb2, zc2 = self.embedding(x2, len2, return_zc=True)
            return (emb1, emb2), (zc1, zc2)
        return self.embedding(x1, len1), self.embedding(x2, len2)

    def save_with_params_to(self, path: str):
        """保存模型到磁盘（同时保存构建参数，方便重新加载）"""
        torch.save({
            'model_name': self.__class__.__name__,
            'model_state_dict': self.state_dict(),
            'params': (self.num_features, self.kmer_hidden_dim, self.cov_hidden_dim, self.embed_dim, self.l2_norm),
        }, path)
        logger.info(f'Model saved to {path}')


def model_load(path: str, device: torch.device) -> NewBinModel:
    """
    从磁盘加载模型

    Parameters
    ----------
    path : str
        模型文件路径（.pt）
    device : torch.device

    Returns
    -------
    NewBinModel（已移到 device 并切换为 eval 模式）
    """
    data = torch.load(path, map_location=device, weights_only=True)
    params = data['params']
    if len(params) == 2:
        num_features, embed_dim = params
        model = NewBinModel(num_features=num_features, embed_dim=embed_dim)
    elif len(params) == 3:
        num_features, kmer_hidden_dim, embed_dim = params
        model = NewBinModel(num_features=num_features, kmer_hidden_dim=kmer_hidden_dim, embed_dim=embed_dim)
    elif len(params) == 4:
        num_features, kmer_hidden_dim, cov_hidden_dim, embed_dim = params
        model = NewBinModel(num_features=num_features, kmer_hidden_dim=kmer_hidden_dim, cov_hidden_dim=cov_hidden_dim, embed_dim=embed_dim)
    else:
        num_features, kmer_hidden_dim, cov_hidden_dim, embed_dim, l2_norm = params
        model = NewBinModel(num_features=num_features, kmer_hidden_dim=kmer_hidden_dim, cov_hidden_dim=cov_hidden_dim, embed_dim=embed_dim, l2_norm=l2_norm)

    model.load_state_dict(data['model_state_dict'])
    model.to(device)
    model.eval()
    return model


# ===========================================================================
#  Dataset, 采样器与训练循环实现
# ===========================================================================

class PairwiseContigDataset(Dataset):
    """
    成对 Contig 训练数据集（延迟索引加载，节省显存与内存）。

    Parameters
    ----------
    features : np.ndarray, shape (N, D)
        全量 contig 特征矩阵（存放于 CPU 内存中）
    pairs : np.ndarray, shape (P, 2)
        成对索引数组 [[idx_a, idx_b], ...]
    labels : np.ndarray, shape (P,)
        标签数组 (1.0 为 must-link, 0.0 为 cannot-link)
    """
    def __init__(self, features: np.ndarray, pairs: np.ndarray, labels: np.ndarray):
        self.features = features
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i, j = self.pairs[idx]
        x1 = torch.from_numpy(self.features[i])
        x2 = torch.from_numpy(self.features[j])
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x1, x2, label


def sample_balanced_pairs(
    num_contigs: int,
    must_pairs: List[Tuple[int, int]],
    cannot_pairs: List[Tuple[int, int]],
    neg_ratio: int = 2,
    rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    负采样平衡器：以正样本数量 `n_pos` 为基准，控制每个 Epoch 的正负对比例维持在 `1 : neg_ratio`
    （例如设 `neg_ratio=1` 即为 1:1，默认 `neg_ratio=2` 即为 1:2）。

    一、样本生成的三步流程：
    ------------------------
    第一步：确定正样本对 `pos_pairs`（标签 = 1.0）
      - 情况 A（有外部 `must_pairs` 先验）：直接保留全部 `must_pairs` 作为正样本，数量记为 `n_pos`；
      - 情况 B（无外部 `must_pairs` 先验）：触发自监督兜底，将每条 Contig 与自身配对 `[[0,0], [1,1], ..., [N-1,N-1]]`。
        在训练模式 `model.train()` 下，`Dropout(0.2)` 会对同一条 Contig 产生两个随机丢弃 20% 神经元的扰动视图，
        迫使网络学习将该 Contig 的两个不同扰动视图拉近（SimCLR / SimCSE 范式）。
      - 随后根据比例计算出目标负样本数量：`n_neg_target = n_pos * neg_ratio`。

    第二步：按目标数量 `n_neg_target` 产生负样本对 `neg_pairs`（标签 = 0.0）
      - 情况 1（已有 `cannot_pairs` 先验充足，`>= n_neg_target`）：
        直接从 `cannot_pairs` 中无放回地随机抽取 `n_neg_target` 对；
      - 情况 2（已有 `cannot_pairs` 不足或为空，`< n_neg_target`）：
        先把已有的 `cannot_pairs` 全部收下，剩余差额 `needed = n_neg_target - len(cannot_pairs)`
        通过从全库 N 条 Contig 中随机抽取两条不同的 Contig 补齐。

    第三步：合并正负样本并随机洗牌（Shuffle）
      - 将正样本对（标签 1.0）与负样本对（标签 0.0）上下拼接，并用 `rng.permutation` 打乱顺序后返回。

    二、核心原理解析：为什么“从全库随机盲抓两条 Contig 当负样本”能生效？
    ----------------------------------------------------------------------
    1. 防止模型坍塌（Model Collapse）：
       如果只有正样本（只教模型把相似 Contig 拉近到距离为 0）而缺少负样本，神经网络会“偷懒”把所有 Contig
       都映射成同一个点（如全 0 向量），使 Loss 直接归零但完全丧失区分能力。必须有充足的负样本向外推，才能撑开特征空间。
    2. 概率优势（98% 以上是真负样本）：
       真实宏基因组样本中通常包含几十到几百种不同微生物（Bins）。假设有 50 个菌种，随机盲抓两条 Contig，
       它们属于不同菌种（真负样本）的概率高达 98%，碰巧属于同一菌种（假负样本噪声）的概率仅约 2%。
    3. 三道防线抵消 2% 的偶发假负样本误伤：
       - 防线一（每轮动态重采样稀释）：在 `train_model` 中，每个 Epoch 都会重新调用本函数摇号生成随机负样本。
         正样本（Must-link）每轮固定不变、持续将同物种 Contig 拉近；而偶发抽错的假负样本在下一轮就会消失，单次误推会被持续拉力抵消。
       - 防线二（群体梯度主导）：同物种 Contig 的 k-mer 和丰度天然相似，98% 的真负样本梯度决定了网络权重更新的主方向，
         极少数假负样本的反向噪声梯度在 Batch 平均时会被直接淹没。
       - 防线三（双轨共丰度辅助损失兜底）：`MetagenomicPipelineLoss` 中的 `CoAbundanceAuxiliaryLoss` 不依赖此处的 0/1 标签，
         而是直接计算两条 Contig 跨样本丰度趋势（shape）的余弦相似度，若随机抽到的两条 Contig 丰度高度一致，辅助损失会保护它们不被推远。

    三、代码技巧解析：为什么用“圆盘走步法” `(idx1 + offset) % num_contigs` 抽样？
    -------------------------------------------------------------------------------
    为了一次性批量随机抽出两条不同的 Contig，且 100% 保证 `idx1 != idx2`（绝不抽到自己和自己当负样本），
    避免写低效的 `while idx1 == idx2` 循环重抽：
      1. 将 `0 ~ N-1` 共 N 条 Contig 想象成一个 N 格的圆形表盘（走到 `N-1` 再走 1 步就回到 `0`，即 `% N` 取余数）；
      2. `idx1`：先在表盘上随机选一个起点（`0 ~ N-1`）；
      3. `offset`：随机产生 `1 ~ N-1` 步的顺时针偏移步数（最少走 1 步，最多走 `N-1` 步，绝不原地踏步走 0 步，也绝不走满一圈 N 步）；
      4. `idx2 = (idx1 + offset) % N`：从起点 `idx1` 走 `offset` 步停下。因为没走满一圈，停下的位置 `idx2` 绝对不等于 `idx1`，
         且其余 `N-1` 条 Contig 被抽中的概率完全均等（各为 `1 / (N - 1)`）。

    Parameters
    ----------
    num_contigs : int
        特征表中的 contig 总数 N
    must_pairs : list of (int, int)
        清洗后的先验正对（Must-link）索引列表
    cannot_pairs : list of (int, int)
        清洗后的先验负对（Cannot-link）索引列表
    neg_ratio : int
        每个正样本对对应的负样本对数量（默认 2 即 1:2；若设为 1 即为 1:1）
    rng : np.random.Generator, optional
        随机数生成器

    Returns
    -------
    balanced_pairs : np.ndarray, shape (P, 2)
        配对的 contig 索引数组
    balanced_labels : np.ndarray, shape (P,)
        对应的二分类标签 (1.0 为正对，0.0 为负对)
    """
    if rng is None:
        rng = np.random.default_rng()

    if num_contigs < 2:
        raise ValueError(f"contig 总数必须大于等于 2 才能进行成对训练，当前为 {num_contigs}。")

    # -----------------------------------------------------------------------
    # 第一步: 确定正样本对 pos_pairs (标签 = 1.0)
    # -----------------------------------------------------------------------
    # 总 contig 数在 20 亿以内时使用 int32 索引，内存占用减半
    idx_dtype = np.int32 if num_contigs < 2_000_000_000 else np.int64

    # 无论是否有外部 Must-link 先验，始终保留所有 contig 与自身的配对 [[0,0], [1,1], ...]
    # 在模型训练模式 (model.train) 下，Dropout(0.2) 会对同一特征生成两个不同的扰动视图 (SimCLR/SimCSE 范式)。
    self_idx = np.arange(num_contigs, dtype=idx_dtype)
    self_pairs = np.stack([self_idx, self_idx], axis=1)

    if len(must_pairs) > 0:
        # 若有外部 Must-link 先验正样本，与自身配对合并作为正样本
        must_arr = np.asarray(must_pairs, dtype=idx_dtype)
        pos_pairs = np.concatenate([self_pairs, must_arr], axis=0)
    else:
        pos_pairs = self_pairs

    # 以正样本数 n_pos 为基准，按 1 : neg_ratio 算出需要凑齐的目标负样本数量 n_neg_target
    n_pos = len(pos_pairs)
    n_neg_target = max(1, n_pos * max(1, neg_ratio))

    # -----------------------------------------------------------------------
    # 第二步: 负样本对采样与平衡 neg_pairs (标签 = 0.0)
    # -----------------------------------------------------------------------
    cannot_arr = np.asarray(cannot_pairs, dtype=idx_dtype).reshape(-1, 2) if len(cannot_pairs) > 0 else np.empty((0, 2), dtype=idx_dtype)
    if len(cannot_arr) >= n_neg_target:
        # 情况 1: 先验负对 (cannot_pairs) 数量充足，直接从中无放回地随机抽取 n_neg_target 对
        chosen_idx = rng.choice(len(cannot_arr), size=n_neg_target, replace=False)
        neg_pairs = cannot_arr[chosen_idx]
    else:
        # 情况 2: 先验负对不足或为空 -> 先全盘收下已有的 cannot_pairs，差额部分用全库随机配对补齐
        needed = n_neg_target - len(cannot_arr)  # 还需要随机补齐的负样本对数

        # 圆盘走步法随机抽取 needed 对不同的 Contig，100% 保证 idx1 != idx2：
        # 1) 在 0 ~ num_contigs-1 中随机抽取第一条 Contig 起点 idx1
        idx1 = rng.choice(num_contigs, size=needed, replace=True).astype(idx_dtype, copy=False)
        # 2) 随机生成 1 ~ num_contigs-1 的顺时针走步偏移量 offset（绝不走 0 步或满圈 num_contigs 步）
        offset = (1 + rng.choice(num_contigs - 1, size=needed, replace=True)).astype(idx_dtype, copy=False)
        # 3) 起点加偏移量对总数取模，得到绝对不与 idx1 重合的第二条 Contig idx2
        idx2 = (idx1 + offset) % num_contigs

        rand_neg = np.stack([idx1, idx2], axis=1)
        neg_pairs = np.concatenate([cannot_arr, rand_neg], axis=0) if len(cannot_arr) > 0 else rand_neg

    # -----------------------------------------------------------------------
    # 第三步: 组合正负样本对，打上 1.0 / 0.0 标签并原地洗牌打乱 (避免翻倍内存拷贝)
    # -----------------------------------------------------------------------
    n_neg = len(neg_pairs)
    total_pairs = n_pos + n_neg
    all_pairs = np.empty((total_pairs, 2), dtype=idx_dtype)
    all_pairs[:n_pos] = pos_pairs
    all_pairs[n_pos:] = neg_pairs
    del pos_pairs, neg_pairs

    all_labels = np.empty(total_pairs, dtype=np.float32)
    all_labels[:n_pos] = 1.0
    all_labels[n_pos:] = 0.0

    rng_state = rng.bit_generator.state
    rng.shuffle(all_pairs, axis=0)
    rng.bit_generator.state = rng_state
    rng.shuffle(all_labels)
    return all_pairs, all_labels


def _load_constraint_pairs(
    constraint_files: Optional[Union[str, List[str]]],
    sample_maps: List[Tuple[dict, int]],
    global_map: dict,
    logger: logging.Logger,
    label_name: str,
) -> np.ndarray:
    """向量化读取约束文件 (must_link / cannot_link)，支持按样本偏移量独立映射与无向去重。"""
    total_contigs = sum(len(m[0]) for m in sample_maps)
    idx_dtype = np.int32 if total_contigs < 2_000_000_000 else np.int64

    if not constraint_files:
        return np.empty((0, 2), dtype=idx_dtype)

    files = [constraint_files] if isinstance(constraint_files, str) else list(constraint_files)
    use_per_sample = len(sample_maps) > 1 and len(files) == len(sample_maps)
    chunks = []

    for idx, cf in enumerate(files):
        if not cf or not isinstance(cf, str) or not os.path.exists(cf):
            continue
        cmap, offset = sample_maps[idx] if use_per_sample else (global_map, 0)
        try:
            df_c = pd.read_csv(cf, header=None, usecols=[0, 1], dtype=str)
        except pd.errors.EmptyDataError:
            continue
        except Exception as e:
            logger.warning(f"读取 {label_name} 文件 {cf} 出错: {e}")
            continue

        if df_c.empty:
            continue

        idx1 = df_c[0].str.strip().map(cmap)
        idx2 = df_c[1].str.strip().map(cmap)
        valid = idx1.notna() & idx2.notna() & (idx1 != idx2)
        if valid.any():
            arr1 = idx1[valid].to_numpy(dtype=idx_dtype) + offset
            arr2 = idx2[valid].to_numpy(dtype=idx_dtype) + offset
            chunks.append(np.column_stack([np.minimum(arr1, arr2), np.maximum(arr1, arr2)]))

    if not chunks:
        return np.empty((0, 2), dtype=idx_dtype)

    all_pairs = np.concatenate(chunks, axis=0)
    del chunks
    return np.unique(all_pairs, axis=0)


def train_model(
    logger,
    data: Union[str, List[str]],
    must_link: Optional[Union[str, List[str]]] = None,
    cannot_link: Optional[Union[str, List[str]]] = None,
    batchsize: int = 2048,
    epochs: int = 15,
    device: Optional[torch.device] = None,
    num_process: int = 1,
    mode: str = 'single',
    main_loss_type: str = 'hinge',
    lambda_co: float = 0.1,
    neg_ratio: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    margin: float = 1.0,
    temperature: float = 0.1,
    save_path: Optional[str] = None,
    **kwargs
) -> NewBinModel:
    """
    NewBin 模型训练主函数。

    Parameters
    ----------
    logger : logging.Logger
        日志记录器
    data : str or list[str]
        data.csv 特征文件路径或路径列表
    must_link : str or list[str], optional
        must_link.csv 约束文件路径（正对）
    cannot_link : str or list[str], optional
        cannot_link.csv 约束文件路径（负对）
    batchsize : int, default 2048
        批次大小
    epochs : int, default 15
        训练轮数
    device : torch.device, optional
        计算设备 (CPU / CUDA)
    num_process : int, default 1
        PyTorch 线程数
    mode : str, default 'single'
        训练模式 ('single' 或 'several')
    main_loss_type : str, default 'hinge'
        主损失函数类型 ('hinge' 或 'supcon')
    lambda_co : float, default 0.1
        共丰度辅助损失权重 λ
    neg_ratio : int, default 2
        正负样本对比例 (1 : neg_ratio)
    lr : float, default 1e-3
        初始学习率
    weight_decay : float, default 1e-4
        权重衰减
    margin : float, default 1.0
        Hinge 损失间隔阈值
    temperature : float, default 0.1
        SupCon 损失温度超参数
    save_path : str, optional
        训练完成后权重保存目标路径 (.pt)
    **kwargs : dict
        兼容遗留参数 (例如 is_combined, data_split 等)

    Returns
    -------
    NewBinModel
        训练完毕的模型实例
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 兼容处理：若第 4 个位置参数传入了布尔值 (遗留的 is_combined)
    if isinstance(cannot_link, bool):
        kwargs['is_combined'] = cannot_link
        cannot_link = kwargs.get('cannot_link_file', None)

    if must_link is None and 'must_link' in kwargs:
        must_link = kwargs['must_link']
    if cannot_link is None and 'cannot_link' in kwargs:
        cannot_link = kwargs['cannot_link']

    # ---------------------------------------------------------------
    # 1. 读取训练特征数据与先验约束
    # ---------------------------------------------------------------
    if isinstance(data, str):
        data = [data]

    data_files = [data[0]] if mode == 'single' else list(data)
    must_files = [must_link] if isinstance(must_link, str) else (list(must_link) if must_link else [])
    cannot_files = [cannot_link] if isinstance(cannot_link, str) else (list(cannot_link) if cannot_link else [])

    can_per_sample = (
        len(data_files) == 1
        or (len(must_files) in (0, len(data_files)) and len(cannot_files) in (0, len(data_files)))
    )

    train_groups = []
    total_contigs = 0
    total_must = 0
    total_cannot = 0
    num_features = None

    if can_per_sample:
        for i, f in enumerate(data_files):
            df_i = pd.read_csv(f, index_col=0)
            df_i.index = df_i.index.astype(str).str.strip()
            feats_i = df_i.values.astype(np.float32)
            if num_features is None:
                num_features = feats_i.shape[1]
            if len(feats_i) < 2:
                logger.warning(f"样本 {f} 的 contig 数量不足 2 ({len(feats_i)})，已跳过。")
                continue
            local_map_i = {name: idx for idx, name in enumerate(df_i.index)}
            must_i = _load_constraint_pairs(
                [must_files[i]] if must_files else None, [(local_map_i, 0)], local_map_i, logger, "must_link"
            )
            cannot_i = _load_constraint_pairs(
                [cannot_files[i]] if cannot_files else None, [(local_map_i, 0)], local_map_i, logger, "cannot_link"
            )
            train_groups.append((feats_i, must_i, cannot_i))
            total_contigs += len(feats_i)
            total_must += len(must_i)
            total_cannot += len(cannot_i)
    else:
        dfs = []
        sample_maps = []
        offset = 0
        for f in data_files:
            df_i = pd.read_csv(f, index_col=0)
            df_i.index = df_i.index.astype(str).str.strip()
            local_map = {name: idx for idx, name in enumerate(df_i.index)}
            sample_maps.append((local_map, offset))
            offset += len(df_i)
            dfs.append(df_i)

        train_df = dfs[0] if len(dfs) == 1 else pd.concat(dfs)
        train_data = train_df.values.astype(np.float32)
        contig2idx = {name: idx for idx, name in enumerate(train_df.index)}
        num_features = train_data.shape[1]

        must_pairs = _load_constraint_pairs(must_link, sample_maps, contig2idx, logger, "must_link")
        cannot_pairs = _load_constraint_pairs(cannot_link, sample_maps, contig2idx, logger, "cannot_link")
        train_groups.append((train_data, must_pairs, cannot_pairs))
        total_contigs = len(train_data)
        total_must = len(must_pairs)
        total_cannot = len(cannot_pairs)

    if total_contigs < 2 or not train_groups:
        raise ValueError(f"特征表中的 contig 数量必须大于等于 2，当前仅为 {total_contigs}。")

    logger.info(
        f"特征矩阵加载完成: 样本组数={len(train_groups)}, contig总数={total_contigs}, 特征维度={num_features}"
    )
    if total_must > 0:
        logger.info(f"先验约束解析完成: 有效Must-link对数={total_must}, 有效Cannot-link对数={total_cannot}")
    else:
        logger.info(f"未检测到外部 Must-link 先验，启用自监督扰动对构建正样本。有效Cannot-link对数={total_cannot}")

    # ---------------------------------------------------------------
    # 2. 初始化网络、联合损失与优化器
    # ---------------------------------------------------------------
    torch.set_num_threads(max(1, num_process))
    l2_norm = kwargs.get('l2_norm', main_loss_type.lower() in ['infonce', 'supcon'])
    model = NewBinModel(num_features=num_features, l2_norm=l2_norm).to(device)

    criterion = MetagenomicPipelineLoss(
        main_loss_type=main_loss_type,
        lambda_co=lambda_co,
        margin=margin,
        temperature=temperature
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    rng = np.random.default_rng(42)

    logger.info(f"开始训练模型: 轮数={epochs}, 批大小={batchsize}, 损失类型={main_loss_type}, 设备={device}")

    # ---------------------------------------------------------------
    # 3. 训练主循环 (Epoch 内逐样本轮流采样训练，控制峰值内存)
    # ---------------------------------------------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss_accum = 0.0
        main_loss_accum = 0.0
        co_loss_accum = 0.0
        num_batches = 0

        group_order = rng.permutation(len(train_groups))
        for step_idx, g_idx in enumerate(group_order, start=1):
            g_feats, g_must, g_cannot = train_groups[g_idx]
            epoch_pairs, epoch_labels = sample_balanced_pairs(
                num_contigs=len(g_feats),
                must_pairs=g_must,
                cannot_pairs=g_cannot,
                neg_ratio=neg_ratio,
                rng=rng
            )

            # 将当前样本特征整块放入目标设备，直接按 Batch 切片向量化索引，跳过 DataLoader 逐条开销
            g_feats_t = torch.from_numpy(g_feats).to(device=device, dtype=torch.float32)
            n_total = len(epoch_pairs)
            actual_batch_size = max(1, min(batchsize, n_total))
            drop_last = n_total > actual_batch_size
            limit = (n_total // actual_batch_size) * actual_batch_size if drop_last else n_total

            group_loss_accum = 0.0
            group_batches = 0

            for start in range(0, limit, actual_batch_size):
                end = min(start + actual_batch_size, limit)
                batch_idx = torch.from_numpy(epoch_pairs[start:end]).to(device=device, dtype=torch.long)
                x1 = g_feats_t[batch_idx[:, 0]]
                x2 = g_feats_t[batch_idx[:, 1]]
                labels = torch.from_numpy(epoch_labels[start:end]).to(device=device, dtype=torch.float32)

                (z1, z2), (zc1, zc2) = model(x1, x2, return_zc=True)
                d_shape1 = extract_shape_features(x1)
                d_shape2 = extract_shape_features(x2)

                loss_dict = criterion.forward_pairwise(
                    z1=z1, z2=z2,
                    zc1=zc1, zc2=zc2,
                    d_shape1=d_shape1, d_shape2=d_shape2,
                    labels=labels
                )

                loss = loss_dict['total_loss']
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                loss_val = loss.item()
                total_loss_accum += loss_val
                group_loss_accum += loss_val
                m_loss = loss_dict['main_loss']
                c_loss = loss_dict['co_loss']
                main_loss_accum += m_loss.item() if isinstance(m_loss, torch.Tensor) else m_loss
                co_loss_accum += c_loss.item() if isinstance(c_loss, torch.Tensor) else c_loss
                num_batches += 1
                group_batches += 1

            if group_batches > 0:
                n_pos_g = len(g_feats) + len(g_must)
                n_neg_g = n_total - n_pos_g
                logger.info(
                    f"  Epoch [{epoch:02d}/{epochs:02d}] 样本 [{step_idx}/{len(train_groups)}] "
                    f"训练条数={n_total:,} (正={n_pos_g:,}, 负={n_neg_g:,}) - "
                    f"{group_batches} batches, avg_loss={group_loss_accum / group_batches:.4f}"
                )

            del g_feats_t, epoch_pairs, epoch_labels

        scheduler.step()

        if num_batches > 0:
            avg_total = total_loss_accum / num_batches
            avg_main = main_loss_accum / num_batches
            avg_co = co_loss_accum / num_batches
            cur_lr = scheduler.get_last_lr()[0]
            logger.info(
                f"Epoch [{epoch:02d}/{epochs:02d}] - "
                f"Total Loss: {avg_total:.4f} (Main: {avg_main:.4f}, Co: {avg_co:.4f}) - "
                f"LR: {cur_lr:.6f}"
            )

    model.eval()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        model.save_with_params_to(save_path)
        logger.info(f"模型权重已保存至: {save_path}")

    logger.info("模型训练完成。")
    return model
