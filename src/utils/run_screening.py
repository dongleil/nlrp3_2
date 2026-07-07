#!/usr/bin/env python3
"""
two_stage_screening.py  (v2)
============================
两阶段虚拟筛选完整实现

架构：
  Stage 0 : Lipinski / ADMET 预过滤           (RDKit, 极快)
  Stage 1 : 1D+2D 快速粗筛                    (无需3D构象, 快)
  Stage 2 : 1D+2D+3D 融合模型精筛             (完整融合模型, 准)
  Post    : 全量排名 → 多样性去冗余 → 特异性软评分 → 结果导出

v2 改动说明 (基于最新版本)
--------------------------
[FIX-1] top_k_ratio 默认 0.05 → 0.15，top_k_min 200 → 500
        Stage1→Stage2 的截断改为纯按排名，不依赖 active==1 硬阈值

[FIX-2] Post 处理：移除 active==1 硬截断
        新流程：Stage2 全量结果 → diversity_filter(pool=diversity_pool)
                → structural_specificity_score() 软评分
                → composite_score 排名 → 取 final_top_n
        active 列保留但仅作参考

[FIX-3] 新增 structural_specificity_score() / batch_specificity_scores()
        基于文献已知 NLRP3 选择性配体结构特征打 0~1 软分
        作为排序辅助，不做硬过滤，避免错杀新骨架

依赖：
  pip install rdkit torch torch_geometric pandas numpy joblib tqdm pyyaml
  (mol2vec / gensim 可选，若 fusion_mode 包含 1D)

用法：
  python two_stage_screening.py --config screening_config.yaml
  python two_stage_screening.py --database zinc.csv \\
         --stage1_model results/1D+2D_none.pt \\
         --stage2_model results/1D+2D+3D_self_attention.pt \\
         --top_k_ratio 0.15 --output screening_out
"""

# ============================================================
# 标准库
# ============================================================
import os
import sys
import time
import math
import json
import pickle
import hashlib
import argparse
import warnings
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict
from rdkit import RDLogger

# ============================================================
# 第三方库
# ============================================================
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torch_geometric.data import Data, Batch
from torch_geometric.nn import (global_mean_pool, global_max_pool,
                                 global_add_pool, radius_graph)

from rdkit import Chem
from rdkit.Chem import (AllChem, Descriptors, rdMolDescriptors,
                         QED, DataStructs)
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect

from sklearn.metrics import roc_auc_score, f1_score

try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    print("[WARN] joblib not available, parallel conformer gen disabled")

try:
    from mol2vec.features import mol2alt_sentence, sentences2vec
    from gensim.models import word2vec as gensim_w2v
    MOL2VEC_AVAILABLE = True
except ImportError:
    MOL2VEC_AVAILABLE = False

warnings.filterwarnings('ignore')

# ============================================================
# 日志
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger(__name__)


# ============================================================================
# Part 1: 原子/键特征（与训练代码保持完全一致）
# ============================================================================

# ============================================================================
# Part 1: 原子/键特征 (严格恢复为训练时的 39维 / 12维)
# ============================================================================
def generate_atom_features(atom) -> List[float]:
    features = []
    try:
        symbol = atom.GetSymbol()
        for s in ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']:
            features.append(float(symbol == s))
        features.append(float(symbol not in ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']))
        deg = min(atom.GetDegree(), 4)
        for d in range(5):
            features.append(float(deg == d))
        features.append(float(atom.GetFormalCharge()) / 2.0)
        hyb_map = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1,
                   Chem.HybridizationType.SP3: 2, Chem.HybridizationType.SP3D: 3}
        hyb_idx = hyb_map.get(atom.GetHybridization(), 4)
        for h in range(5):
            features.append(float(hyb_idx == h))
        features.append(float(atom.GetIsAromatic()))
        features.append(float(atom.GetTotalNumHs()) / 4.0)
        features.append(float(atom.IsInRing()))
        in_ring = atom.IsInRing()
        for size in [5, 6, 7]:
            features.append(float(in_ring and atom.IsInRingSize(size)))
        features.append(float(in_ring and not any(atom.IsInRingSize(s) for s in [5, 6, 7])))
        features.append(float(not in_ring))
        en = {'C': 2.55, 'N': 3.04, 'O': 3.44, 'S': 2.58, 'F': 3.98,
              'Cl': 3.16, 'Br': 2.96, 'I': 2.66, 'P': 2.19}
        features.append((en.get(symbol, 2.5) - 2.0) / 2.0)
        features.append(atom.GetMass() / 100.0)
    except:
        features = [0.0] * 39
    return features[:39] if len(features) >= 39 else features + [0.0] * (39 - len(features))

def generate_bond_features(bond) -> List[float]:
    features = []
    try:
        bt = bond.GetBondType()
        features.extend([
            float(bt == Chem.BondType.SINGLE), float(bt == Chem.BondType.DOUBLE),
            float(bt == Chem.BondType.TRIPLE), float(bt == Chem.BondType.AROMATIC)
        ])
        features.append(float(bond.GetIsConjugated()))
        features.append(float(bond.IsInRing()))
        st = bond.GetStereo()
        features.extend([
            float(st == Chem.BondStereo.STEREOZ), float(st == Chem.BondStereo.STEREOE),
            float(st in [Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS]),
            float(st == Chem.BondStereo.STEREONONE)
        ])
        bond_order = {'SINGLE': 1.0, 'DOUBLE': 2.0, 'TRIPLE': 3.0, 'AROMATIC': 1.5}
        features.append(bond_order.get(str(bt).split('.')[-1], 1.0) / 3.0)
        features.append(float(not bond.IsInRing() and bt == Chem.BondType.SINGLE))
    except:
        features = [0.0] * 12
    return features[:12]

# ============================================================================
# Part 2: 3D 构象生成器（与训练代码一致）
# ============================================================================

class EnhancedConformerGenerator:
    def __init__(self, num_confs: int = 5, optimize: bool = True,
                 max_iters: int = 300, select_by_energy: bool = True):
        self.num_confs = num_confs
        self.optimize = optimize
        self.max_iters = max_iters
        self.select_by_energy = select_by_energy
        self.params = AllChem.ETKDGv3()
        self.params.randomSeed = 42
        self.params.useSmallRingTorsions = True
        self.params.useMacrocycleTorsions = True
        self.params.numThreads = 0

    def generate(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        if mol is None:
            return None
        try:
            mol = Chem.AddHs(mol)
            try:
                AllChem.ComputeGasteigerCharges(mol)
            except:
                pass
            conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=self.num_confs,
                                                   params=self.params)
            if len(conf_ids) == 0:
                result = AllChem.EmbedMolecule(mol, self.params)
                if result == -1:
                    AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
                if mol.GetNumConformers() == 0:
                    return None
                conf_ids = [0]
            if self.optimize and mol.GetNumConformers() > 0:
                results = AllChem.MMFFOptimizeMoleculeConfs(
                    mol, mmffVariant='MMFF94s', maxIters=self.max_iters, numThreads=0)
                if self.select_by_energy and len(results) > 0:
                    energies = [(i, e if c == 0 else float('inf'))
                                for i, (c, e) in enumerate(results)]
                    best_idx = min(energies, key=lambda x: x[1])[0]
                    new_mol = Chem.RWMol(mol)
                    for i in sorted(range(mol.GetNumConformers()), reverse=True):
                        if i != best_idx:
                            new_mol.RemoveConformer(i)
                    mol = new_mol.GetMol()
            mol = Chem.RemoveHs(mol)
            return mol
        except Exception:
            return None


# ============================================================================
# Part 3: 图构建函数 (严格恢复为训练时的逻辑)
# ============================================================================
def mol_to_2d_graph(smiles: str) -> Optional[Data]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    x = torch.tensor([generate_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    if x.size(0) == 0: return None

    edge_indices, edge_attrs, edge_to_idx = [], [], {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf   = generate_bond_features(bond)
        idx1 = len(edge_indices)
        edge_indices.append([i, j])
        edge_attrs.append(bf)
        edge_to_idx[(i, j)] = idx1
        idx2 = len(edge_indices)
        edge_indices.append([j, i])
        edge_attrs.append(bf)
        edge_to_idx[(j, i)] = idx2

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attrs, dtype=torch.float)
        num_edges = len(edge_indices)
        reverse_edge_idx = torch.zeros(num_edges, dtype=torch.long)
        for idx, (i, j) in enumerate(edge_indices):
            reverse_edge_idx[idx] = edge_to_idx.get((j, i), idx)
    else:
        edge_index       = torch.empty((2, 0), dtype=torch.long)
        edge_attr        = torch.empty((0, 12), dtype=torch.float)
        reverse_edge_idx = torch.empty(0, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, reverse_edge_idx=reverse_edge_idx)

def mol_to_3d_graph(smiles: str, cutoff: float = 8.0, conformer_gen=None) -> Tuple[Optional[Data], str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None, "invalid_smiles"
    if conformer_gen is None: conformer_gen = EnhancedConformerGenerator()
    mol_3d = conformer_gen.generate(mol)
    if mol_3d is None or mol_3d.GetNumConformers() == 0: return None, "conformer_failed"

    conf = mol_3d.GetConformer()
    positions = [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                 for i in range(mol_3d.GetNumAtoms())]
    pos = torch.tensor(positions, dtype=torch.float)

    atom_features, atomic_numbers = [], []
    for atom in mol_3d.GetAtoms():
        atom_features.append(generate_atom_features(atom))
        atomic_numbers.append(atom.GetAtomicNum())

    x = torch.tensor(atom_features, dtype=torch.float)
    z = torch.tensor(atomic_numbers, dtype=torch.long)
    if x.size(0) == 0: return None, "empty_atoms"

    edge_index = radius_graph(pos, r=cutoff, loop=False)
    if edge_index.size(1) == 0: return None, "no_edges"

    row, col = edge_index
    edge_weight = torch.norm(pos[row] - pos[col], dim=-1)
    # 这里为了兼容筛选代码的 tuple 返回值格式做了适配
    return Data(x=x, z=z, pos=pos, edge_index=edge_index, edge_weight=edge_weight), "ok"


# ============================================================================
# Part 4: 神经网络模块 (严格恢复为训练时的架构)
# ============================================================================
class Mol2VecEncoder(nn.Module):
    def __init__(self, input_dim: int = 300, hidden_dim: int = 256, output_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim)
        )
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class DMPNN(nn.Module):
    def __init__(self, in_channels: int = 39, edge_dim: int = 12, hidden_channels: int = 128, output_dim: int = 128,
                 num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.hidden_channels = hidden_channels
        self.output_dim = output_dim
        self.W_i = nn.Linear(in_channels + edge_dim, hidden_channels)
        self.W_h = nn.Linear(hidden_channels, hidden_channels)
        self.W_o = nn.Linear(in_channels + hidden_channels, hidden_channels)
        self.bn_layers = nn.ModuleList([nn.BatchNorm1d(hidden_channels) for _ in range(num_layers)])
        self.bn_out = nn.BatchNorm1d(hidden_channels)
        self.output_proj = nn.Sequential(nn.Linear(hidden_channels, output_dim), nn.LayerNorm(output_dim))

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        row, col = edge_index
        num_edges = edge_index.size(1)
        edge_input = torch.cat([x[row], edge_attr], dim=-1)
        edge_hidden = F.relu(self.W_i(edge_input))

        if hasattr(data, 'reverse_edge_idx') and data.reverse_edge_idx is not None:
            reverse_edge_idx = data.reverse_edge_idx
        else:
            reverse_edge_idx = self._get_reverse_edge_indices(edge_index, num_edges)

        for layer_idx in range(self.num_layers):
            node_messages = torch.zeros(x.size(0), self.hidden_channels, device=x.device)
            node_messages.scatter_add_(0, col.unsqueeze(-1).expand_as(edge_hidden), edge_hidden)
            edge_msg = node_messages[row]
            if reverse_edge_idx is not None and len(reverse_edge_idx) > 0:
                valid_mask = reverse_edge_idx >= 0
                if valid_mask.any():
                    edge_msg[valid_mask] -= edge_hidden[reverse_edge_idx[valid_mask]]
            edge_hidden_new = self.W_h(edge_msg)
            edge_hidden_new = self.bn_layers[layer_idx](edge_hidden_new)
            edge_hidden_new = F.relu(edge_hidden_new)
            edge_hidden = edge_hidden + F.dropout(edge_hidden_new, p=self.dropout, training=self.training)

        node_hidden = torch.zeros(x.size(0), self.hidden_channels, device=x.device)
        node_hidden.scatter_add_(0, col.unsqueeze(-1).expand_as(edge_hidden), edge_hidden)
        node_output = torch.cat([x, node_hidden], dim=-1)
        node_output = F.relu(self.bn_out(self.W_o(node_output)))
        node_output = F.dropout(node_output, p=self.dropout, training=self.training)
        graph_repr = global_mean_pool(node_output, batch) + global_max_pool(node_output, batch)
        return self.output_proj(graph_repr)

    def _get_reverse_edge_indices(self, edge_index, num_edges):
        if num_edges == 0: return None
        row, col = edge_index
        device = edge_index.device
        max_nodes = max(row.max().item(), col.max().item()) + 1
        edge_hash = row * max_nodes + col
        reverse_hash = col * max_nodes + row
        sorted_hash, sorted_indices = torch.sort(edge_hash)
        positions = torch.searchsorted(sorted_hash, reverse_hash).clamp(max=num_edges - 1)
        found_mask = sorted_hash[positions] == reverse_hash
        return torch.where(found_mask, sorted_indices[positions], torch.tensor(-1, device=device))


class RBFExpansion(nn.Module):
    def __init__(self, num_rbf: int = 64, cutoff: float = 5.0):
        super().__init__()
        self.register_buffer('centers', torch.linspace(0, cutoff, num_rbf))
        self.register_buffer('widths', torch.ones(num_rbf) * (cutoff / num_rbf))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((distances.unsqueeze(-1) - self.centers) ** 2) / (self.widths ** 2))


class SphericalBasisLayer(nn.Module):
    def __init__(self, num_spherical: int = 7, num_radial: int = 6, cutoff: float = 5.0):
        super().__init__()
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = cutoff
        self.register_buffer('bessel_weights', torch.tensor([(i + 1) * math.pi for i in range(num_radial)]))

    def forward(self, dist: torch.Tensor, angle: Optional[torch.Tensor] = None) -> torch.Tensor:
        d_scaled = dist / self.cutoff
        radial = (torch.sin(self.bessel_weights * d_scaled.unsqueeze(-1)) / (dist.unsqueeze(-1) + 1e-8))
        cutoff_vals = (0.5 * (torch.cos(dist * math.pi / self.cutoff) + 1.0) * (dist < self.cutoff).float())
        radial = radial * cutoff_vals.unsqueeze(-1)
        if angle is None: return radial
        cos_angle = torch.cos(angle)
        spherical = [torch.ones_like(cos_angle) * 0.5 * math.sqrt(1.0 / math.pi)]
        if self.num_spherical > 1: spherical.append(0.5 * math.sqrt(3.0 / math.pi) * cos_angle)
        if self.num_spherical > 2: spherical.append(0.25 * math.sqrt(5.0 / math.pi) * (3 * cos_angle ** 2 - 1))
        for l in range(3, self.num_spherical): spherical.append(cos_angle ** l)
        spherical = torch.stack(spherical, dim=-1)
        basis = radial.unsqueeze(-1) * spherical.unsqueeze(-2)
        return basis.view(dist.size(0), -1)


from torch_geometric.nn import MessagePassing


class SphereNetInteraction(MessagePassing):
    def __init__(self, hidden_channels: int, num_spherical: int, num_radial: int, cutoff: float):
        super().__init__(aggr='add', flow='target_to_source')
        self.sbf = SphericalBasisLayer(num_spherical, num_radial, cutoff)
        basis_dim = num_spherical * num_radial
        self.mlp_msg = nn.Sequential(nn.Linear(hidden_channels + basis_dim, hidden_channels), nn.SiLU(),
                                     nn.Linear(hidden_channels, hidden_channels), nn.SiLU())
        self.mlp_update = nn.Sequential(nn.Linear(2 * hidden_channels, hidden_channels), nn.SiLU(),
                                        nn.Linear(hidden_channels, hidden_channels))
        self.layer_norm = nn.LayerNorm(hidden_channels)

    def forward(self, x, edge_index, dist, angle):
        basis = self.sbf(dist, angle)
        out = self.propagate(edge_index, x=x, basis=basis)
        out = self.mlp_update(torch.cat([x, out], dim=-1))
        return self.layer_norm(out + x)

    def message(self, x_j, basis):
        return self.mlp_msg(torch.cat([x_j, basis], dim=-1))


class SphereNetEncoder(nn.Module):
    def __init__(self, in_channels: int = 39, hidden_channels: int = 128, output_dim: int = 128, num_layers: int = 4,
                 num_spherical: int = 7, num_radial: int = 6, cutoff: float = 5.0, dropout: float = 0.2):
        super().__init__()
        self.cutoff = cutoff
        self.output_dim = output_dim
        self.atom_embed = nn.Sequential(nn.Linear(in_channels, hidden_channels), nn.SiLU(),
                                        nn.Linear(hidden_channels, hidden_channels))
        self.z_embed = nn.Embedding(100, hidden_channels)
        self.rbf = RBFExpansion(num_rbf=num_radial * 8, cutoff=cutoff)
        self.dist_embed = nn.Sequential(nn.Linear(num_radial * 8, hidden_channels), nn.SiLU())
        self.interactions = nn.ModuleList(
            [SphereNetInteraction(hidden_channels, num_spherical, num_radial, cutoff) for _ in range(num_layers)])
        self.output_blocks = nn.ModuleList([nn.Sequential(nn.Linear(hidden_channels, hidden_channels // 2), nn.SiLU(),
                                                          nn.Dropout(dropout),
                                                          nn.Linear(hidden_channels // 2, hidden_channels // 4)) for _
                                            in range(num_layers)])
        final_dim = hidden_channels // 4 * num_layers + hidden_channels
        self.final_proj = nn.Sequential(nn.Linear(final_dim, hidden_channels), nn.SiLU(), nn.Dropout(dropout),
                                        nn.Linear(hidden_channels, output_dim), nn.LayerNorm(output_dim))

    def forward(self, data: Data) -> torch.Tensor:
        x, z, pos, edge_index, batch = data.x, data.z, data.pos, data.edge_index, data.batch
        h = self.atom_embed(x) + self.z_embed(z)
        row, col = edge_index
        dist = torch.norm(pos[row] - pos[col], dim=-1)
        angle = self._compute_angles(pos, edge_index, dist)
        outputs = []
        for i, interaction in enumerate(self.interactions):
            h = interaction(h, edge_index, dist, angle)
            outputs.append(self.output_blocks[i](h))
        h_global = (global_mean_pool(h, batch) + global_max_pool(h, batch))
        out_global = [global_mean_pool(o, batch) + global_max_pool(o, batch) for o in outputs]
        combined = torch.cat([h_global] + out_global, dim=-1)
        return self.final_proj(combined)

    def _compute_angles(self, pos, edge_index, dist):
        row, col = edge_index
        vec = (pos[row] - pos[col]) / (dist.unsqueeze(-1) + 1e-8)
        z_axis = torch.tensor([0., 0., 1.], device=pos.device)
        cos_angle = torch.sum(vec * z_axis, dim=-1)
        return torch.acos(torch.clamp(cos_angle, -1.0, 1.0))


class CrossModalAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.W_q1 = nn.Linear(dim, dim)
        self.W_k1 = nn.Linear(dim, dim)
        self.W_v1 = nn.Linear(dim, dim)
        self.W_q2 = nn.Linear(dim, dim)
        self.W_k2 = nn.Linear(dim, dim)
        self.W_v2 = nn.Linear(dim, dim)
        self.out_proj1 = nn.Linear(dim, dim)
        self.out_proj2 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x1, x2):
        batch_size = x1.size(0)
        q1 = self.W_q1(x1).view(batch_size, self.num_heads, self.head_dim)
        k2 = self.W_k1(x2).view(batch_size, self.num_heads, self.head_dim)
        v2 = self.W_v1(x2).view(batch_size, self.num_heads, self.head_dim)
        attn1 = F.softmax(torch.einsum('bhd,bhd->bh', q1, k2) * self.scale, dim=-1)
        out1 = self.out_proj1(torch.einsum('bh,bhd->bhd', self.dropout(attn1), v2).reshape(batch_size, self.dim))
        enh_x1 = self.norm1(x1 + self.dropout(out1))

        q2 = self.W_q2(x2).view(batch_size, self.num_heads, self.head_dim)
        k1 = self.W_k2(x1).view(batch_size, self.num_heads, self.head_dim)
        v1 = self.W_v2(x1).view(batch_size, self.num_heads, self.head_dim)
        attn2 = F.softmax(torch.einsum('bhd,bhd->bh', q2, k1) * self.scale, dim=-1)
        out2 = self.out_proj2(torch.einsum('bh,bhd->bhd', self.dropout(attn2), v1).reshape(batch_size, self.dim))
        enh_x2 = self.norm2(x2 + self.dropout(out2))
        return enh_x1, enh_x2


class GatedFusionUnit(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(dim, dim), nn.Sigmoid())
        self.transform = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Dropout(dropout),
                                       nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x1, x2):
        concat = torch.cat([x1, x2], dim=-1)
        gate = self.gate(concat)
        gated = gate * x1 + (1 - gate) * x2
        fused = self.transform(concat)
        return self.norm(gated + fused)


class LowRankBilinearFusion(nn.Module):
    def __init__(self, dim1: int, dim2: int, output_dim: int, rank: int = 16, dropout: float = 0.1):
        super().__init__()
        self.rank = rank
        self.output_dim = output_dim
        self.U = nn.Linear(dim1, rank * output_dim, bias=False)
        self.V = nn.Linear(dim2, rank * output_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x1, x2):
        batch_size = x1.size(0)
        u = self.U(x1).view(batch_size, self.output_dim, self.rank)
        v = self.V(x2).view(batch_size, self.output_dim, self.rank)
        z = torch.sum(u * v, dim=-1) + self.bias
        z = self.dropout(z)
        z = torch.sign(z) * torch.sqrt(torch.abs(z) + 1e-8)
        z = F.normalize(z, p=2, dim=-1)
        return self.norm(z)


class HierarchicalTrimodalFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn_12 = CrossModalAttention(dim, num_heads=4, dropout=dropout)
        self.cross_attn_13 = CrossModalAttention(dim, num_heads=4, dropout=dropout)
        self.cross_attn_23 = CrossModalAttention(dim, num_heads=4, dropout=dropout)
        self.gate_12 = GatedFusionUnit(dim, dropout)
        self.gate_13 = GatedFusionUnit(dim, dropout)
        self.gate_23 = GatedFusionUnit(dim, dropout)
        self.bilinear_final = LowRankBilinearFusion(dim, dim * 2, dim, rank=16, dropout=dropout)
        self.final_fusion = nn.Sequential(nn.Linear(dim * 4, dim * 2), nn.LayerNorm(dim * 2), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.LayerNorm(dim))
        self.importance_net = nn.Sequential(nn.Linear(dim * 3, dim), nn.ReLU(), nn.Linear(dim, 3), nn.Softmax(dim=-1))

    def forward(self, x1, x2, x3):
        x1_12, x2_12 = self.cross_attn_12(x1, x2)
        x1_13, x3_13 = self.cross_attn_13(x1, x3)
        x2_23, x3_23 = self.cross_attn_23(x2, x3)
        x1_enh = (x1_12 + x1_13) / 2
        x2_enh = (x2_12 + x2_23) / 2
        x3_enh = (x3_13 + x3_23) / 2
        f_12 = self.gate_12(x1_enh, x2_enh)
        f_13 = self.gate_13(x1_enh, x3_enh)
        f_23 = self.gate_23(x2_enh, x3_enh)
        concat_orig = torch.cat([x1, x2, x3], dim=-1)
        importance = self.importance_net(concat_orig)
        weighted_orig = (importance[:, 0:1] * x1 + importance[:, 1:2] * x2 + importance[:, 2:3] * x3)
        pair_concat = torch.cat([f_12, f_23], dim=-1)
        bilinear_out = self.bilinear_final(f_13, pair_concat)
        final_concat = torch.cat([f_12, f_13, f_23, bilinear_out], dim=-1)
        fused = self.final_fusion(final_concat)
        return fused + weighted_orig, importance


class BimodalFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = CrossModalAttention(dim, num_heads=4, dropout=dropout)
        self.gated_fusion = GatedFusionUnit(dim, dropout)
        self.bilinear = LowRankBilinearFusion(dim, dim, dim, rank=16, dropout=dropout)
        self.combine = nn.Sequential(nn.Linear(dim * 3, dim * 2), nn.LayerNorm(dim * 2), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(dim * 2, dim), nn.LayerNorm(dim))

    def forward(self, x1, x2):
        x1_attn, x2_attn = self.cross_attn(x1, x2)
        gated = self.gated_fusion(x1_attn, x2_attn)
        bilinear = self.bilinear(x1_attn, x2_attn)
        concat = torch.cat([gated, bilinear, (x1_attn + x2_attn) / 2], dim=-1)
        return self.combine(concat), None


class MultiModalFusionNet(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.fusion_mode = config.get('fusion_mode', '1D+2D+3D')
        hidden_dim = config.get('hidden_dim', 128)
        dropout = config.get('dropout', 0.2)

        if '1D' in self.fusion_mode:
            self.encoder_1d = Mol2VecEncoder(input_dim=config.get('mol2vec_dim', 300), hidden_dim=hidden_dim * 2,
                                             output_dim=hidden_dim, dropout=dropout)
        if '2D' in self.fusion_mode:
            self.encoder_2d = DMPNN(in_channels=39, edge_dim=12, hidden_channels=hidden_dim, output_dim=hidden_dim,
                                    num_layers=config.get('dmpnn_layers', 3), dropout=dropout)
        if '3D' in self.fusion_mode:
            self.encoder_3d = SphereNetEncoder(in_channels=39, hidden_channels=hidden_dim, output_dim=hidden_dim,
                                               num_layers=config.get('spherenet_layers', 4),
                                               num_spherical=config.get('num_spherical', 7),
                                               num_radial=config.get('num_radial', 6), cutoff=config.get('cutoff', 8.0),
                                               dropout=config.get('spherenet_dropout', dropout))

        if self.fusion_mode == '1D+2D+3D':
            self.fusion = HierarchicalTrimodalFusion(hidden_dim, dropout)
        else:
            self.fusion = BimodalFusion(hidden_dim, dropout)

        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2),
                                        nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 2))

    def forward(self, mol2vec_feat: Optional[torch.Tensor] = None, graph_2d: Optional[Data] = None,
                graph_3d: Optional[Data] = None) -> Dict:
        encodings = {}
        if '1D' in self.fusion_mode: encodings['1D'] = self.encoder_1d(mol2vec_feat)
        if '2D' in self.fusion_mode: encodings['2D'] = self.encoder_2d(graph_2d)
        if '3D' in self.fusion_mode: encodings['3D'] = self.encoder_3d(graph_3d)

        if self.fusion_mode == '1D+2D':
            fused, weights = self.fusion(encodings['1D'], encodings['2D'])
        elif self.fusion_mode == '1D+3D':
            fused, weights = self.fusion(encodings['1D'], encodings['3D'])
        elif self.fusion_mode == '2D+3D':
            fused, weights = self.fusion(encodings['2D'], encodings['3D'])
        else:
            fused, weights = self.fusion(encodings['1D'], encodings['2D'], encodings['3D'])
        logits = self.classifier(fused)
        return {'logits': logits, 'features': fused, 'weights': weights}

# ============================================================================
# Part 5: Mol2Vec 特征化（Stage1 需要 1D 时使用）
# ============================================================================

class Mol2VecFeaturizer:
    def __init__(self, model_path: Optional[str] = None,
                 embedding_dim: int = 300, radius: int = 1):
        if not MOL2VEC_AVAILABLE:
            raise ImportError("请先安装: pip install mol2vec gensim")
        self.radius = radius
        self.embedding_dim = embedding_dim
        self.model = None
        if model_path and Path(model_path).exists():
            self.model = gensim_w2v.Word2Vec.load(model_path)
            self.embedding_dim = self.model.wv.vector_size
            log.info(f"Mol2vec 模型加载完成，向量维度: {self.embedding_dim}")

    def _mol_to_sentence(self, mol):
        try:
            return mol2alt_sentence(mol, self.radius)
        except Exception:
            return None

    def train(self, smiles_list: List[str], save_path: Optional[str] = None):
        log.info(f"训练 Mol2vec，语料: {len(smiles_list)} 个分子...")
        sentences = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                sent = self._mol_to_sentence(mol)
                if sent:
                    sentences.append(sent)
        self.model = gensim_w2v.Word2Vec(
            sentences, vector_size=self.embedding_dim,
            window=5, min_count=1, sg=1, workers=4, epochs=10)
        if save_path:
            self.model.save(save_path)
            log.info(f"Mol2vec 模型已保存: {save_path}")

    def featurize(self, smiles_list: List[str]) -> np.ndarray:
        features = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                features.append(np.zeros(self.embedding_dim))
                continue
            sent = self._mol_to_sentence(mol)
            if not sent:
                features.append(np.zeros(self.embedding_dim))
                continue
            try:
                result = sentences2vec([sent], self.model, unseen='UNK')
                features.append(result[0] if result.shape[0] > 0
                                 else np.zeros(self.embedding_dim))
            except Exception:
                vecs = [self.model.wv[w] for w in sent if w in self.model.wv]
                features.append(np.mean(vecs, axis=0) if vecs
                                 else np.zeros(self.embedding_dim))
        return np.array(features)


# ============================================================================
# Part 6: Stage 0 —— 药性预过滤
# ============================================================================

def drug_like_filter(smiles: str,
                     strict: bool = False,
                     nlrp3_mode: bool = False) -> Tuple[bool, Dict]:
    """
    三级过滤：
      Level 1 (always)    : 基础 Lipinski Ro5
      Level 2 (strict)    : 更严格的口服药标准
      Level 3 (nlrp3_mode): 基于训练集统计的 NLRP3 靶向结构过滤
                            排除糖类/硼酸盐/极性小片段等假阳性
                            ⚠️  不建议在全库上开启，会损失含新骨架的真阳性
                            更好的做法：全量排名后用 structural_specificity_score() 软评分

    数据依据（来自训练集统计）：
      正样本均值: MW=393, LogP=3.37, TPSA=83.7, HA=27.5
      正样本范围: MW 170~700, LogP 0.07~7.33, TPSA 12~195, HA 12~47

    Returns: (通过?, 属性字典)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, {}

    props = {
        'MW':            Descriptors.MolWt(mol),
        'LogP':          Descriptors.MolLogP(mol),
        'HBD':           rdMolDescriptors.CalcNumHBD(mol),
        'HBA':           rdMolDescriptors.CalcNumHBA(mol),
        'TPSA':          Descriptors.TPSA(mol),
        'RotBonds':      rdMolDescriptors.CalcNumRotatableBonds(mol),
        'Rings':         rdMolDescriptors.CalcNumRings(mol),
        'QED':           QED.qed(mol),
        'HeavyAtoms':    mol.GetNumHeavyAtoms(),
        'AromaticRings': rdMolDescriptors.CalcNumAromaticRings(mol),
    }

    # ── Level 1: 基础 Ro5 ───────────────────────────────────────────
    ro5_violations = sum([
        props['MW']   > 500,
        props['LogP'] > 5,
        props['HBD']  > 5,
        props['HBA']  > 10,
    ])
    basic_pass = (
        ro5_violations    <= 1  and
        props['TPSA']     <= 140 and
        props['RotBonds'] <= 10  and
        props['HeavyAtoms'] >= 10 and
        props['QED']      >= 0.25
    )
    if not basic_pass:
        return False, props

    # ── Level 2: 严格口服药标准 ─────────────────────────────────────
    if strict:
        strict_pass = (
            200 <= props['MW'] <= 450 and
            props['LogP'] <= 4         and
            props['TPSA'] <= 90
        )
        if not strict_pass:
            return False, props

    # ── Level 3: NLRP3 靶向结构过滤 ────────────────────────────────
    # 依据：训练集正样本统计 + 已知NLRP3抑制剂结构特征
    # 目的：排除糖类、硼酸盐、极性小片段等假阳性
    # ⚠️  不建议全库开启，推荐在 Stage2 后用 structural_specificity_score() 软评分代替
    if nlrp3_mode:
        nlrp3_pass = (
            250 <= props['MW'] <= 650          and
            props['HeavyAtoms'] >= 18          and
            props['Rings'] >= 1                and
            props['AromaticRings'] >= 1        and
            props['LogP'] >= 0.5               and
            props['TPSA'] <= 160               and
            props['HBD'] <= 5
        )
        if not nlrp3_pass:
            return False, props

    return True, props


# ============================================================================
# Part 7: [NEW v2] NLRP3 特异性软评分
# ============================================================================

def structural_specificity_score(smiles: str) -> float:
    """
    基于文献已知 NLRP3 选择性配体结构特征的软评分（0.0 ~ 1.0）

    重要说明
    --------
    - 这是"辅助排序"工具，不是硬过滤器
    - 返回值越高代表结构上越接近已知 NLRP3 选择性配体
    - 分值为 0 不代表无活性，只代表结构特征匹配度低
    - 不应设置截断阈值做硬过滤（会错杀含新骨架的真阳性）

    评分依据（来自文献：MCC950, CY-09, Oridonin 衍生物,
              CMPD-10, Inzomelid, Somalix 等）
    --------
    特征 1: 含磺酰基 [S](=O)(=O)          +0.25  (MCC950 类)
    特征 2: 含脲键 [NH]C(=O)[NH]           +0.20  (CY-09 类，NACHT P-loop 结合偏好)
    特征 3: 含酰胺 C(=O)[NH]（非脲）       +0.10  (普遍性配体特征)
    特征 4: 含杂芳环（吡啶/嘧啶/吡唑等）   +0.15  (提升配体效率)
    特征 5: MW 300-550 且 LogP 1.5-4.5     +0.15  (训练集高活性化合物集中区间)
    特征 6: 含氟原子                         +0.10  (提升代谢稳定性，NLRP3 文献常见)
    特征 7: 含酯/内酯（oridonin 类）        +0.05  (天然产物类 NLRP3 抑制剂)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0

    score = 0.0
    mw   = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)

    # 特征 1: 磺酰基 (MCC950, CMPD-10, Inzomelid 等共同骨架)
    sulfonyl = Chem.MolFromSmarts('[S](=O)(=O)')
    if sulfonyl and mol.HasSubstructMatch(sulfonyl):
        score += 0.25

    # 特征 2: 脲键 (CY-09 骨架，直接作用于 NACHT domain P-loop)
    urea = Chem.MolFromSmarts('[NH]C(=O)[NH]')
    if urea and mol.HasSubstructMatch(urea):
        score += 0.20
    # 特征 3: 酰胺（不含脲）
    elif Chem.MolFromSmarts('C(=O)[NH]') and mol.HasSubstructMatch(
            Chem.MolFromSmarts('C(=O)[NH]')):
        score += 0.10

    # 特征 4: 含氮杂芳环 (吡啶/嘧啶/吡唑/咪唑/三唑)
    heteroarom_smarts = [
        'n1ccccc1',    # 吡啶
        'n1ccncc1',    # 嘧啶
        'c1cn[nH]c1',  # 吡唑
        'c1cnc[nH]1',  # 咪唑
        'c1nnn[nH]1',  # 四唑
    ]
    for smarts in heteroarom_smarts:
        pat = Chem.MolFromSmarts(smarts)
        if pat and mol.HasSubstructMatch(pat):
            score += 0.15
            break   # 每个分子只加一次

    # 特征 5: 分子量 + LogP 在训练集高活性化合物集中区间
    if 300 <= mw <= 550 and 1.5 <= logp <= 4.5:
        score += 0.15
    elif 250 <= mw <= 600 and 0.5 <= logp <= 5.5:
        score += 0.05  # 边界区间给一半分

    # 特征 6: 含氟原子（提升代谢稳定性，NLRP3 文献中非常普遍）
    if mol.HasSubstructMatch(Chem.MolFromSmarts('[F]')):
        score += 0.10

    # 特征 7: 酯/内酯 (天然产物衍生类 NLRP3 抑制剂，如 oridonin 类)
    ester = Chem.MolFromSmarts('C(=O)OC')
    if ester and mol.HasSubstructMatch(ester):
        score += 0.05

    return min(score, 1.0)


def batch_specificity_scores(smiles_list: List[str],
                              show_progress: bool = True) -> np.ndarray:
    """批量计算特异性软分，返回与 smiles_list 等长的 numpy array"""
    iter_obj = (tqdm(smiles_list, desc="特异性评分", unit="mol")
                if show_progress else smiles_list)
    return np.array([structural_specificity_score(smi) for smi in iter_obj])


# ============================================================================
# Part 8: 并行构象生成（用于 Stage2 预处理加速）
# ============================================================================

def _generate_3d_one(smiles: str, cutoff: float,
                     num_confs: int) -> Tuple[str, Optional[Dict], str]:
    """
    单进程任务：生成一个分子的3D图，返回可序列化的字典
    Returns: (smiles, feature_dict_or_None, status)
    """
    try:
        gen = EnhancedConformerGenerator(num_confs=num_confs, select_by_energy=True)
        graph, status = mol_to_3d_graph(smiles, cutoff, gen)
        if graph is None:
            return smiles, None, status
        feat = {
            'x':           graph.x.numpy(),
            'z':           graph.z.numpy(),
            'pos':         graph.pos.numpy(),
            'edge_index':  graph.edge_index.numpy(),
            'edge_weight': graph.edge_weight.numpy(),
        }
        return smiles, feat, "ok"
    except Exception as e:
        return smiles, None, str(e)


def parallel_conformer_cache(smiles_list: List[str],
                              cache_path: str,
                              cutoff: float = 8.0,
                              num_confs: int = 5,
                              n_jobs: int = -1,
                              batch_size: int = 500) -> Dict[str, Any]:
    """
    并行生成 3D 构象并缓存到磁盘
    返回: smiles -> feature_dict 的字典
    """
    cache_path = Path(cache_path)

    if cache_path.exists():
        log.info(f"加载已有构象缓存: {cache_path}")
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        log.info(f"  缓存命中: {len(cache)} 个分子")
        return cache

    log.info(f"并行生成 3D 构象 (n_jobs={n_jobs}, 总计 {len(smiles_list):,} 个)...")
    t0 = time.time()
    cache = {}

    if JOBLIB_AVAILABLE and n_jobs != 1:
        results = Parallel(n_jobs=n_jobs, verbose=0, batch_size=batch_size)(
            delayed(_generate_3d_one)(smi, cutoff, num_confs)
            for smi in tqdm(smiles_list, desc="构象生成", unit="mol")
        )
    else:
        results = []
        for smi in tqdm(smiles_list, desc="构象生成（串行）", unit="mol"):
            results.append(_generate_3d_one(smi, cutoff, num_confs))

    ok_count = 0
    for smi, feat, status in results:
        if feat is not None:
            cache[smi] = feat
            ok_count += 1

    elapsed = time.time() - t0
    log.info(f"构象生成完成: {ok_count}/{len(smiles_list)} 成功, "
             f"耗时 {elapsed:.1f}s ({len(smiles_list)/elapsed:.0f} mol/s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    log.info(f"构象缓存已保存: {cache_path}")
    return cache


# ============================================================================
# Part 9: Dataset（支持缓存预加载 3D 特征）
# ============================================================================

def collate_multimodal(batch: List[Dict]) -> Optional[Dict]:
    batch = [s for s in batch if s is not None]
    if not batch: return None
    result = {}

    if 'mol2vec' in batch[0] and batch[0].get('mol2vec') is not None:
        result['mol2vec'] = torch.stack([torch.as_tensor(s['mol2vec'], dtype=torch.float) for s in batch])

    if 'graph_2d' in batch[0]:
        graphs_2d = [s['graph_2d'] for s in batch if isinstance(s.get('graph_2d'), Data)]
        all_rev_idx = []
        edge_offset = 0
        for g in graphs_2d:
            if hasattr(g, 'reverse_edge_idx') and g.reverse_edge_idx is not None:
                all_rev_idx.append(g.reverse_edge_idx + edge_offset)
            edge_offset += g.edge_index.size(1)

        if graphs_2d:
            batched_graph = Batch.from_data_list(graphs_2d)
            if all_rev_idx:
                batched_graph.reverse_edge_idx = torch.cat(all_rev_idx, dim=0)
            result['graph_2d'] = batched_graph

    if 'graph_3d' in batch[0]:
        g3d_list = [s['graph_3d'] for s in batch if isinstance(s.get('graph_3d'), Data) and hasattr(s['graph_3d'], 'pos')]
        if g3d_list:
            result['graph_3d'] = Batch.from_data_list(g3d_list)

    y_list = [s[k] for s in batch for k in ['label', 'y', 'labels'] if k in s]
    result['labels'] = torch.tensor(y_list[:len(batch)], dtype=torch.long) if y_list else torch.zeros(len(batch), dtype=torch.long)
    result['smiles_list'] = [s['smiles'] for s in batch]
    result['props_list']  = [s.get('props', {}) for s in batch]
    result['orig_idx']    = [s.get('orig_idx', -1) for s in batch]
    return result


class ScreeningDataset(Dataset):
    """
    筛选专用 Dataset
    - Stage1: 只生成 2D 图（可选 1D），跳过耗时的 3D 构象
    - Stage2: 从磁盘缓存加载预计算的 3D 特征，或实时生成
    """

    def __init__(self,
                 smiles_list:       List[str],
                 fusion_mode:       str = '1D+2D+3D',
                 cutoff:            float = 8.0,
                 mol2vec_features:  Optional[np.ndarray] = None,
                 conformer_cache:   Optional[Dict] = None,
                 apply_filter:      bool = True,
                 strict_filter:     bool = False,
                 nlrp3_filter:      bool = False,
                 show_progress:     bool = True):

        self.fusion_mode = fusion_mode
        self.valid_data  = []
        self.failed      = []

        filter_stats = {'ro5': 0, 'nlrp3': 0, '2d_fail': 0, '3d_fail': 0}

        conformer_gen = (EnhancedConformerGenerator(num_confs=5)
                         if ('3D' in fusion_mode and conformer_cache is None)
                         else None)

        iter_obj = (tqdm(enumerate(smiles_list), total=len(smiles_list),
                         desc="构建数据集", unit="mol")
                    if show_progress else enumerate(smiles_list))

        for i, smi in iter_obj:
            if apply_filter:
                ok, props = drug_like_filter(
                    smi, strict=strict_filter, nlrp3_mode=nlrp3_filter)
                if not ok:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        ar = rdMolDescriptors.CalcNumAromaticRings(mol)
                        ha = mol.GetNumHeavyAtoms()
                        if nlrp3_filter and (ar < 1 or ha < 18):
                            filter_stats['nlrp3'] += 1
                            reason = 'nlrp3_structural_filter'
                        else:
                            filter_stats['ro5'] += 1
                            reason = 'drug_like_filter'
                    else:
                        reason = 'invalid_smiles'
                    self.failed.append({'smiles': smi, 'reason': reason})
                    continue
            else:
                props = {}

            sample = {'smiles': smi, 'props': props, 'orig_idx': i, 'label': 0}

            if '1D' in fusion_mode and mol2vec_features is not None:
                sample['mol2vec'] = mol2vec_features[i]

            if '2D' in fusion_mode:
                g2d = mol_to_2d_graph(smi)
                if g2d is None:
                    filter_stats['2d_fail'] += 1
                    self.failed.append({'smiles': smi, 'reason': '2d_failed'})
                    continue
                sample['graph_2d'] = g2d

            if '3D' in fusion_mode:
                if conformer_cache is not None and smi in conformer_cache:
                    feat = conformer_cache[smi]
                    sample['graph_3d'] = Data(
                        x=torch.tensor(feat['x'], dtype=torch.float),
                        z=torch.tensor(feat['z'], dtype=torch.long),
                        pos=torch.tensor(feat['pos'], dtype=torch.float),
                        edge_index=torch.tensor(feat['edge_index'], dtype=torch.long),
                        edge_weight=torch.tensor(feat['edge_weight'], dtype=torch.float))
                else:
                    g3d, status = mol_to_3d_graph(smi, cutoff, conformer_gen)
                    if g3d is None:
                        filter_stats['3d_fail'] += 1
                        self.failed.append({'smiles': smi, 'reason': f'3d_{status}'})
                        continue
                    sample['graph_3d'] = g3d

            self.valid_data.append(sample)

        log.info(f"数据集构建完成: {len(self.valid_data):,} 有效 / "
                 f"{len(self.failed):,} 过滤 "
                 f"(Ro5拦截:{filter_stats['ro5']} "
                 f"NLRP3结构拦截:{filter_stats['nlrp3']} "
                 f"2D失败:{filter_stats['2d_fail']} "
                 f"3D失败:{filter_stats['3d_fail']})")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        return self.valid_data[idx]


# ============================================================================
# Part 10: 推理引擎
# ============================================================================

class VirtualScreener:
    def __init__(self, model_path: str, model_config: Dict,
                 device: str = 'auto', threshold: float = 0.5):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        log.info(f"加载模型: {model_path}  设备: {self.device}")
        self.model = MultiModalFusionNet(model_config)
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.threshold   = threshold
        self.fusion_mode = model_config.get('fusion_mode', '1D+2D+3D')

        n_params = sum(p.numel() for p in self.model.parameters())
        log.info(f"模型参数: {n_params:,}")

    @torch.no_grad()
    def screen(self, dataset: ScreeningDataset,
               batch_size: int = 64,
               num_workers: int = 0) -> pd.DataFrame:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_multimodal, num_workers=num_workers,
                            pin_memory=(self.device.type == 'cuda'))

        all_probs   = []
        all_weights = []

        log.info(f"开始推理: {len(dataset):,} 个分子...")
        t0 = time.time()

        for batch in tqdm(loader, desc="推理中", unit="batch"):
            if batch is None:
                continue
            kwargs = {}
            if 'mol2vec' in batch:
                kwargs['mol2vec_feat'] = batch['mol2vec'].to(self.device)
            if 'graph_2d' in batch:
                kwargs['graph_2d'] = batch['graph_2d'].to(self.device)
            if 'graph_3d' in batch:
                kwargs['graph_3d'] = batch['graph_3d'].to(self.device)

            result = self.model(**kwargs)
            probs = F.softmax(result['logits'], dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())

            if result.get('weights') is not None:
                all_weights.extend(result['weights'].cpu().numpy().tolist())

        elapsed = time.time() - t0
        log.info(f"推理完成: {len(all_probs):,} 个, 耗时 {elapsed:.1f}s "
                 f"({len(all_probs)/elapsed:.0f} mol/s)")

        n = len(all_probs)
        smiles_list = [s['smiles']    for s in dataset.valid_data[:n]]
        props_list  = [s['props']     for s in dataset.valid_data[:n]]
        orig_idx    = [s['orig_idx']  for s in dataset.valid_data[:n]]

        df = pd.DataFrame({
            'smiles':   smiles_list,
            'score':    all_probs,
            # [FIX-2] active 列保留作参考，不再用作硬截断门槛
            'active':   [int(p >= self.threshold) for p in all_probs],
            'orig_idx': orig_idx,
        })

        props_df = pd.DataFrame(props_list)
        if not props_df.empty:
            df = pd.concat([df, props_df], axis=1)

        if all_weights and len(all_weights) == n:
            w_arr = np.array(all_weights)
            n_cols = w_arr.shape[1]
            col_names = ['w_1d', 'w_2d', 'w_3d'][:n_cols]
            for j, col in enumerate(col_names):
                df[col] = w_arr[:, j]

        return df.sort_values('score', ascending=False).reset_index(drop=True)


# ============================================================================
# Part 11: 多样性过滤（Tanimoto 去冗余）
# ============================================================================

def diversity_filter(df: pd.DataFrame,
                     top_n: int = 500,
                     similarity_threshold: float = 0.65,
                     radius: int = 2,
                     n_bits: int = 2048) -> pd.DataFrame:
    """
    基于 Morgan 指纹 Tanimoto 相似度的贪心去冗余
    从高分到低分选择，保证候选集结构多样性
    注意：输入 df 应已按 score 降序排列
    """
    log.info(f"多样性过滤: {len(df)} → 目标 {top_n} (阈值={similarity_threshold})")

    candidates = df.head(min(top_n * 10, len(df))).copy().reset_index(drop=True)

    fps, valid_mask = [], []
    for smi in candidates['smiles']:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, n_bits))
            valid_mask.append(True)
        else:
            fps.append(None)
            valid_mask.append(False)

    selected_idx = []
    selected_fps = []

    for i, (fp, valid) in enumerate(zip(fps, valid_mask)):
        if not valid or fp is None:
            continue
        if selected_fps:
            sims = DataStructs.BulkTanimotoSimilarity(fp, selected_fps)
            if max(sims) >= similarity_threshold:
                continue
        selected_idx.append(i)
        selected_fps.append(fp)
        if len(selected_idx) >= top_n:
            break

    result = candidates.iloc[selected_idx].copy()
    result['diversity_rank'] = range(1, len(result) + 1)
    log.info(f"  多样性过滤后: {len(result)} 个化合物")
    return result.reset_index(drop=True)


# ============================================================================
# Part 12: 两阶段主筛选流程（v2 改进版）
# ============================================================================

def run_two_stage_screening(
    smiles_list:          List[str],
    stage1_model_path:    str,
    stage2_model_path:    str,
    stage1_config:        Dict,
    stage2_config:        Dict,
    output_dir:           str   = 'screening_results',
    run_name:             str   = 'NLRP3_Screening',   # 时间戳子目录前缀
    stage1_threshold:     float = 0.30,    # 仅用于 active 标记，不做硬截断
    stage2_threshold:     float = 0.50,    # 同上
    # [FIX-1] 默认值调整：top_k_ratio 0.05→0.15，top_k_min 200→500
    top_k_ratio:          float = 0.15,
    top_k_min:            int   = 500,
    # [FIX-2] 新增：多样性过滤池大小
    diversity_pool:       int   = 2000,
    final_top_n:          int   = 500,
    diversity_threshold:  float = 0.65,
    # [FIX-3] 新增：特异性软分权重
    specificity_weight:   float = 0.20,
    batch_size:           int   = 64,
    mol2vec_path_1d:      Optional[str] = None,
    mol2vec_path_2d:      Optional[str] = None,
    conformer_cache_path: Optional[str] = None,
    n_jobs_conformer:     int   = -1,
    apply_filter:         bool  = True,
    strict_filter:        bool  = False,
    nlrp3_filter:         bool  = False,
    device:               str   = 'auto',
) -> Tuple[pd.DataFrame, Dict]:
    """
    两阶段虚拟筛选主函数（v2）

    改进后完整流程
    --------------
    Stage0 : Lipinski/ADMET 药性过滤（极快）
    Stage1 : 1D+2D 粗筛
             [FIX-1] 按排名截断（top_k_ratio=15%），不依赖 active==1 硬阈值
    Stage2 : 1D+2D+3D 融合精筛，全量打分
    Post-1 : [FIX-2] Stage2 全量结果 → diversity_filter(pool=diversity_pool)
             直接在 score 排名上做多样性，不再先过 active==1
    Post-2 : [FIX-3] structural_specificity_score() 软评分
    Post-3 : composite_score = score*(1-w) + specificity*w 重排 → 输出 final_top_n

    Returns
    -------
    final_hits (DataFrame): 最终候选化合物
    stats (Dict):           各阶段统计信息
    """
    # 在 output_dir 下创建带时间戳的子目录，与训练代码风格一致
    # 最终目录形如: screening_results/NLRP3_Screening_20260305_143022/
    _ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(output_dir) / f"{run_name}_{_ts}"
    output_dir.mkdir(parents=True, exist_ok=True)

    total_input = len(smiles_list)
    stats = {'total_input': total_input, 'run_name': f"{run_name}_{_ts}"}

    log.info("\n" + "=" * 70)
    log.info("两阶段虚拟筛选开始  (v2)")
    log.info(f"  运行名称:       {run_name}_{_ts}")
    log.info(f"  输入总量:       {total_input:,}")
    log.info(f"  Stage1保留比:   {top_k_ratio*100:.0f}% (min {top_k_min})")
    log.info(f"  特异性权重:     {specificity_weight:.2f}")
    log.info(f"  输出目录:       {output_dir}")
    log.info("=" * 70)

    # ── Stage 1: 1D+2D 快速粗筛 ────────────────────────────────────
    log.info("\n[Stage 1/2] 1D+2D 快速粗筛...")
    t1 = time.time()

    s1_fusion_mode = stage1_config.get('fusion_mode', '1D+2D')
    mol2vec_s1 = None
    if '1D' in s1_fusion_mode and mol2vec_path_1d and MOL2VEC_AVAILABLE:
        log.info("  生成 Stage1 Mol2Vec 特征...")
        feat1d = Mol2VecFeaturizer(model_path=mol2vec_path_1d)
        mol2vec_s1 = feat1d.featurize(smiles_list)

    stage1_dataset = ScreeningDataset(
        smiles_list,
        fusion_mode=s1_fusion_mode,
        mol2vec_features=mol2vec_s1,
        apply_filter=apply_filter,
        strict_filter=strict_filter,
        nlrp3_filter=nlrp3_filter,
        show_progress=True,
    )
    stats['stage0_filtered'] = total_input - len(stage1_dataset)
    stats['stage1_input']    = len(stage1_dataset)

    screener1 = VirtualScreener(
        stage1_model_path, stage1_config,
        device=device, threshold=stage1_threshold)
    stage1_results = screener1.screen(stage1_dataset, batch_size=batch_size)

    # [FIX-1] 按排名截断，stage1_results 已按 score 降序排列
    top_k = max(int(len(stage1_results) * top_k_ratio), top_k_min)
    top_k = min(top_k, len(stage1_results))
    stage1_candidates  = stage1_results.head(top_k).copy()
    candidate_smiles   = stage1_candidates['smiles'].tolist()

    stats['stage1_output']       = len(candidate_smiles)
    stats['stage1_cutoff_score'] = float(stage1_candidates['score'].min()) if len(stage1_candidates) else 0
    stage1_candidates.to_csv(output_dir / 'stage1_candidates.csv', index=False)
    log.info(f"Stage1 完成: {total_input:,} → {len(candidate_smiles):,} 候选 "
             f"(score截断点={stats['stage1_cutoff_score']:.3f}, "
             f"耗时 {time.time()-t1:.1f}s)")

    # ── 可选：并行预计算 Stage2 的 3D 构象 ──────────────────────────
    conformer_cache = None
    cutoff = stage2_config.get('cutoff', 8.0)

    if conformer_cache_path is not None:
        conformer_cache = parallel_conformer_cache(
            candidate_smiles, cache_path=conformer_cache_path,
            cutoff=cutoff, num_confs=5, n_jobs=n_jobs_conformer)

    # ── Stage 2: 1D+2D+3D 融合精筛 ──────────────────────────────────
    log.info("\n[Stage 2/2] 1D+2D+3D 融合精筛...")
    t2 = time.time()

    s2_fusion_mode = stage2_config.get('fusion_mode', '1D+2D+3D')
    mol2vec_s2 = None
    if '1D' in s2_fusion_mode and mol2vec_path_2d and MOL2VEC_AVAILABLE:
        log.info("  生成 Stage2 Mol2Vec 特征...")
        feat2d = Mol2VecFeaturizer(model_path=mol2vec_path_2d)
        mol2vec_s2 = feat2d.featurize(candidate_smiles)

    stage2_dataset = ScreeningDataset(
        candidate_smiles,
        fusion_mode=s2_fusion_mode,
        mol2vec_features=mol2vec_s2,
        conformer_cache=conformer_cache,
        apply_filter=False,   # Stage1 已过滤，避免重复
        show_progress=True,
    )
    stats['stage2_input'] = len(stage2_dataset)

    screener2 = VirtualScreener(
        stage2_model_path, stage2_config,
        device=device, threshold=stage2_threshold)
    stage2_results = screener2.screen(stage2_dataset, batch_size=batch_size)

    # 保存 Stage2 全量结果
    stage2_results.to_csv(output_dir / 'stage2_results_full.csv', index=False)
    log.info(f"Stage2 完成: {len(candidate_smiles):,} → 打分完毕 "
             f"(耗时 {time.time()-t2:.1f}s)")

    # 统计 active==1 数量（仅作参考，不做截断）
    stats['stage2_actives'] = int((stage2_results['active'] == 1).sum())

    # [FIX-2] Post-1: 全量排名 → 多样性去冗余（不再先过 active==1）
    log.info(f"\n[Post-1] 多样性过滤 (pool={diversity_pool})...")
    diverse_candidates = diversity_filter(
        stage2_results,
        top_n=diversity_pool,
        similarity_threshold=diversity_threshold)

    # [FIX-3] Post-2: 结构特异性软评分
    log.info("[Post-2] 计算 NLRP3 特异性软分...")
    spec_scores = batch_specificity_scores(
        diverse_candidates['smiles'].tolist(), show_progress=True)
    diverse_candidates = diverse_candidates.copy()
    diverse_candidates['specificity_score'] = spec_scores

    # Post-3: 综合评分排名 → 最终 final_top_n
    w = specificity_weight
    diverse_candidates['composite_score'] = (
        diverse_candidates['score'] * (1 - w) +
        diverse_candidates['specificity_score'] * w
    )
    diverse_candidates = diverse_candidates.sort_values(
        'composite_score', ascending=False).reset_index(drop=True)

    final_hits = diverse_candidates.head(final_top_n).copy()
    final_hits['final_rank'] = range(1, len(final_hits) + 1)
    stats['final_hits'] = len(final_hits)

    # 保存最终结果（综合分排名版 + 纯 score 排名版，方便对比）
    final_hits.to_csv(output_dir / f'final_top{final_top_n}_hits.csv', index=False)
    diverse_candidates.sort_values('score', ascending=False).head(final_top_n).to_csv(
        output_dir / f'final_top{final_top_n}_by_score.csv', index=False)

    # ── 汇总报告 ────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("两阶段筛选汇总 (v2)")
    log.info("=" * 70)
    log.info(f"  原始输入:            {stats['total_input']:>10,}")
    log.info(f"  Stage0 过滤:         {stats['stage0_filtered']:>10,}  (已过滤)")
    log.info(f"  Stage1 输入:         {stats['stage1_input']:>10,}")
    log.info(f"  Stage1 → Stage2:     {stats['stage1_output']:>10,}  "
             f"(保留{top_k_ratio*100:.0f}%, score截断 {stats['stage1_cutoff_score']:.3f})")
    log.info(f"  Stage2 有效:         {stats['stage2_input']:>10,}")
    log.info(f"  Stage2 predicted=1:  {stats['stage2_actives']:>10,}  (参考，非截断依据)")
    log.info(f"  多样性池:            {len(diverse_candidates):>10,}  "
             f"(Tanimoto<{diversity_threshold})")
    log.info(f"  最终候选:            {stats['final_hits']:>10,}  "
             f"(综合分={1-w:.0%}×score + {w:.0%}×specificity)")
    log.info(f"  结果目录:            {output_dir}")

    if 'score' in final_hits.columns:
        log.info(f"  Score 范围:          {final_hits['score'].min():.3f} ~ "
                 f"{final_hits['score'].max():.3f}")
    if 'specificity_score' in final_hits.columns:
        log.info(f"  平均特异性软分:      {final_hits['specificity_score'].mean():.3f}")
    if 'QED' in final_hits.columns:
        log.info(f"  平均 QED:            {final_hits['QED'].mean():.3f}")

    with open(output_dir / 'stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    return final_hits, stats


# ============================================================================
# Part 13: 读取数据库工具函数
# ============================================================================

def load_database(db_path: str) -> List[str]:
    """支持 CSV / SDF 格式"""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    if db_path.suffix.lower() == '.sdf':
        suppl = Chem.SDMolSupplier(str(db_path))
        smiles_list = []
        for mol in tqdm(suppl, desc="读取SDF", unit="mol"):
            if mol is not None:
                smi = Chem.MolToSmiles(mol)
                if smi:
                    smiles_list.append(smi)
        log.info(f"SDF 加载: {len(smiles_list):,} 个有效分子")
        return smiles_list
    else:
        df = pd.read_csv(db_path)
        smi_col = next((c for c in df.columns if 'smiles' in c.lower()), None)
        if smi_col is None:
            raise ValueError(f"CSV 中找不到 SMILES 列: {list(df.columns)}")
        smiles = df[smi_col].dropna().astype(str).tolist()
        log.info(f"CSV 加载: {len(smiles):,} 个分子")
        return smiles


# ============================================================================
# Part 14: 命令行入口
# ============================================================================

def build_default_config() -> Dict:
    return {
        'database_path':        'zinc_drug_like.csv',
        'stage1_model_path':    'results/1D+2D_none.pt',
        'stage2_model_path':    'results/1D+2D+3D_self_attention.pt',
        'mol2vec_path':         None,
        'conformer_cache_path': None,
        'output_dir':           'screening_results',
        'stage1_threshold':     0.30,    # 仅用于 active 列标记
        'stage2_threshold':     0.50,    # 同上
        'top_k_ratio':          0.15,    # [v2] 15%，原为 0.05
        'top_k_min':            500,     # [v2] 最少 500，原为 200
        'diversity_pool':       2000,    # [v2] 多样性过滤输入池大小
        'final_top_n':          500,
        'diversity_threshold':  0.65,
        'specificity_weight':   0.20,    # [v2] 特异性软分权重
        'batch_size':           64,
        'n_jobs_conformer':     -1,
        'apply_filter':         True,
        'strict_filter':        False,
        'nlrp3_filter':         False,   # ⚠️  不建议全库开启
        'device':               'auto',
        'stage1_config': {
            'fusion_mode':      '1D+2D',
            'fusion_type':      'none',
            'hidden_dim':       128,
            'dropout':          0.3,
            'dmpnn_layers':     4,
            'use_virtual_node': True,
            'num_res_blocks':   3,
            'mol2vec_dim':      300,
            'atom_dim':         47,
            'edge_dim':         14,
        },
        'stage2_config': {
            'fusion_mode':       '1D+2D+3D',
            'fusion_type':       'self_attention',
            'hidden_dim':        128,
            'dropout':           0.3,
            'spherenet_dropout': 0.35,
            'dmpnn_layers':      4,
            'spherenet_layers':  4,
            'cutoff':            8.0,
            'use_virtual_node':  True,
            'num_res_blocks':    3,
            'fusion_num_heads':  4,
            'fusion_num_layers': 2,
            'mol2vec_dim':       300,
            'atom_dim':          47,
            'edge_dim':          14,
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description='两阶段虚拟筛选 v2 (Stage1: 1D+2D, Stage2: 1D+2D+3D)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config',   '-c', default='screening_config.yaml',
                        help='YAML 配置文件路径')
    parser.add_argument('--database', '-d', default=None,
                        help='分子数据库（覆盖配置）')
    parser.add_argument('--stage1_model', default=None, help='Stage1 模型路径')
    parser.add_argument('--stage2_model', default=None, help='Stage2 模型路径')
    parser.add_argument('--output',   '-o', default=None, help='输出目录')
    parser.add_argument('--top_k_ratio',        type=float, default=None,
                        help='Stage1 保留比例 (0~1)，默认 0.15')
    parser.add_argument('--final_top_n',        type=int,   default=None)
    parser.add_argument('--specificity_weight', type=float, default=None,
                        help='特异性软分权重 (0~1)，默认 0.20')
    parser.add_argument('--batch_size',         type=int,   default=None)
    parser.add_argument('--n_jobs',             type=int,   default=None,
                        help='并行构象生成进程数 (-1=全部CPU)')
    parser.add_argument('--cache',              default=None,
                        help='3D 构象缓存文件路径')
    parser.add_argument('--gen_config', action='store_true',
                        help='生成默认配置文件后退出')
    args = parser.parse_args()

    if args.gen_config:
        cfg = build_default_config()
        cfg_path = Path(args.config)
        with open(cfg_path, 'w', encoding='utf-8') as f:
            yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
        log.info(f"默认配置文件已生成: {cfg_path}")
        log.info("请修改 database_path / stage1_model_path / stage2_model_path 后运行")
        return

    cfg_path = Path(args.config)
    if cfg_path.exists():
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        log.info(f"配置文件已加载: {cfg_path}")
    else:
        log.warning(f"配置文件 {cfg_path} 不存在，使用内置默认值")
        log.warning("可用 --gen_config 生成默认配置文件")
        cfg = build_default_config()

    if args.database:           cfg['database_path']        = args.database
    if args.stage1_model:       cfg['stage1_model_path']    = args.stage1_model
    if args.stage2_model:       cfg['stage2_model_path']    = args.stage2_model
    if args.output:             cfg['output_dir']            = args.output
    if args.top_k_ratio:        cfg['top_k_ratio']           = args.top_k_ratio
    if args.final_top_n:        cfg['final_top_n']           = args.final_top_n
    if args.specificity_weight: cfg['specificity_weight']    = args.specificity_weight
    if args.batch_size:         cfg['batch_size']             = args.batch_size
    if args.n_jobs:             cfg['n_jobs_conformer']       = args.n_jobs
    if args.cache:              cfg['conformer_cache_path']  = args.cache

    smiles_list = load_database(cfg['database_path'])

    final_hits, stats = run_two_stage_screening(
        smiles_list           = smiles_list,
        stage1_model_path     = cfg['stage1_model_path'],
        stage2_model_path     = cfg['stage2_model_path'],
        stage1_config         = cfg['stage1_config'],
        stage2_config         = cfg['stage2_config'],
        output_dir            = cfg.get('output_dir', 'screening_results'),
        run_name              = cfg.get('run_name', 'NLRP3_Screening'),
        stage1_threshold      = cfg.get('stage1_threshold', 0.30),
        stage2_threshold      = cfg.get('stage2_threshold', 0.50),
        top_k_ratio           = cfg.get('top_k_ratio', 0.15),
        top_k_min             = cfg.get('top_k_min', 500),
        diversity_pool        = cfg.get('diversity_pool', 2000),
        final_top_n           = cfg.get('final_top_n', 500),
        diversity_threshold   = cfg.get('diversity_threshold', 0.65),
        specificity_weight    = cfg.get('specificity_weight', 0.20),
        batch_size            = cfg.get('batch_size', 64),
        mol2vec_path_1d       = cfg.get('mol2vec_path'),
        mol2vec_path_2d       = cfg.get('mol2vec_path'),
        conformer_cache_path  = cfg.get('conformer_cache_path'),
        n_jobs_conformer      = cfg.get('n_jobs_conformer', -1),
        apply_filter          = cfg.get('apply_filter', True),
        strict_filter         = cfg.get('strict_filter', False),
        nlrp3_filter          = cfg.get('nlrp3_filter', False),
        device                = cfg.get('device', 'auto'),
    )

    log.info(f"\n全部完成，最终候选: {len(final_hits)} 个")
    log.info(f"结果目录: {cfg.get('output_dir', 'screening_results')}/{stats['run_name']}/")


if __name__ == '__main__':
    main()