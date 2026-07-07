#!/usr/bin/env python3
"""
单阶段虚拟筛选脚本（基于训练文件 v26）
=====================================
复用训练文件中的模型定义、特征提取和数据处理，
对给定的分子库进行快速预测，支持可选的多样性过滤。

用法：
    python screening_from_training.py --config config.yaml --model_path model.pt --database input.csv
"""

import os
import sys
import time
import json
import pickle
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import warnings
import numpy as np
import math
import yaml
from rdkit.Chem import QED, rdMolDescriptors
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch_geometric.nn import MessagePassing
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torch_geometric.data import Data, Batch
from torch_geometric.nn import radius_graph, global_mean_pool, global_max_pool, global_add_pool

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, QED, DataStructs
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect

# 忽略 RDKit 警告
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ============================================================================
# 日志设置
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
log = logging.getLogger(__name__)

# ============================================================================
# 1. 原子/键特征（与训练文件完全一致）
# ============================================================================

def generate_atom_features(atom) -> List[float]:
    """39维原子特征，与训练文件 v26 一致"""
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
    """12维键特征，与训练文件 v26 一致"""
    features = []
    try:
        bt = bond.GetBondType()
        features.extend([
            float(bt == Chem.BondType.SINGLE),
            float(bt == Chem.BondType.DOUBLE),
            float(bt == Chem.BondType.TRIPLE),
            float(bt == Chem.BondType.AROMATIC)
        ])
        features.append(float(bond.GetIsConjugated()))
        features.append(float(bond.IsInRing()))

        st = bond.GetStereo()
        features.extend([
            float(st == Chem.BondStereo.STEREOZ),
            float(st == Chem.BondStereo.STEREOE),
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
# 2. 2D 图构建函数（与训练文件一致）
# ============================================================================

def mol_to_2d_graph(smiles: str) -> Optional[Data]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = torch.tensor([generate_atom_features(a) for a in mol.GetAtoms()],
                     dtype=torch.float)
    if x.size(0) == 0:
        return None

    edge_indices, edge_attrs = [], []
    edge_to_idx = {}

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf   = generate_bond_features(bond)

        idx1 = len(edge_indices)
        edge_indices.append([i, j]); edge_attrs.append(bf)
        edge_to_idx[(i, j)] = idx1

        idx2 = len(edge_indices)
        edge_indices.append([j, i]); edge_attrs.append(bf)
        edge_to_idx[(j, i)] = idx2

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attrs, dtype=torch.float)

        num_edges = len(edge_indices)
        reverse_edge_idx = torch.zeros(num_edges, dtype=torch.long)
        for idx, (i, j) in enumerate(edge_indices):
            reverse_edge_idx[idx] = edge_to_idx.get((j, i), idx)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, 12), dtype=torch.float)
        reverse_edge_idx = torch.empty(0, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                reverse_edge_idx=reverse_edge_idx)


# ============================================================================
# 3. 3D 构象生成器（与训练文件一致）
# ============================================================================

class ConformerGenerator:
    def __init__(self, num_confs: int = 1, optimize: bool = True,
                 max_iters: int = 500):
        self.num_confs = num_confs
        self.optimize = optimize
        self.max_iters = max_iters
        self.params = AllChem.ETKDGv3()
        self.params.randomSeed = 42
        self.params.useSmallRingTorsions = True
        self.params.useMacrocycleTorsions = True

    def generate(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        if mol is None:
            return None
        try:
            mol = Chem.AddHs(mol)
            conf_ids = AllChem.EmbedMultipleConfs(
                mol, numConfs=self.num_confs, params=self.params)
            if len(conf_ids) == 0:
                AllChem.EmbedMolecule(mol, randomSeed=42)
                if mol.GetNumConformers() == 0:
                    return None
            if self.optimize and mol.GetNumConformers() > 0:
                AllChem.MMFFOptimizeMoleculeConfs(
                    mol, mmffVariant='MMFF94',
                    maxIters=self.max_iters, numThreads=0)
            return Chem.RemoveHs(mol)
        except:
            return None


def mol_to_3d_graph(smiles: str, cutoff: float = 5.0,
                    conformer_gen: Optional[ConformerGenerator] = None) -> Optional[Data]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if conformer_gen is None:
        conformer_gen = ConformerGenerator()

    mol_3d = conformer_gen.generate(mol)
    if mol_3d is None or mol_3d.GetNumConformers() == 0:
        return None

    conf = mol_3d.GetConformer()
    positions = [[conf.GetAtomPosition(i).x,
                  conf.GetAtomPosition(i).y,
                  conf.GetAtomPosition(i).z]
                 for i in range(mol_3d.GetNumAtoms())]
    pos = torch.tensor(positions, dtype=torch.float)

    atom_features = []
    atomic_numbers = []
    for atom in mol_3d.GetAtoms():
        atom_features.append(generate_atom_features(atom))
        atomic_numbers.append(atom.GetAtomicNum())

    x = torch.tensor(atom_features, dtype=torch.float)
    z = torch.tensor(atomic_numbers, dtype=torch.long)

    if x.size(0) == 0:
        return None

    edge_index = radius_graph(pos, r=cutoff, loop=False)
    if edge_index.size(1) == 0:
        return None

    row, col = edge_index
    edge_weight = torch.norm(pos[row] - pos[col], dim=-1)

    return Data(x=x, z=z, pos=pos, edge_index=edge_index,
                edge_weight=edge_weight)


# ============================================================================
# 4. Mol2vec 特征化（可选，如果需要1D模态）
# ============================================================================

try:
    from mol2vec.features import mol2alt_sentence, sentences2vec
    from gensim.models import word2vec
    MOL2VEC_AVAILABLE = True
except ImportError:
    MOL2VEC_AVAILABLE = False
    log.warning("mol2vec 未安装，1D 模态将不可用")

# ============================================================================
# 新增：药性过滤功能（从您的两阶段脚本移植）
# ============================================================================

def drug_like_filter(smiles: str,
                     strict: bool = False,
                     nlrp3_mode: bool = False) -> Tuple[bool, Dict]:
    """
    三级过滤：
      Level 1 (always)    : 基础 Lipinski Ro5
      Level 2 (strict)    : 更严格的口服药标准
      Level 3 (nlrp3_mode): 基于训练集统计的 NLRP3 靶向结构过滤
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

    # Level 1: 基础 Ro5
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

    # Level 2: 严格口服药标准
    if strict:
        strict_pass = (
            200 <= props['MW'] <= 450 and
            props['LogP'] <= 4         and
            props['TPSA'] <= 90
        )
        if not strict_pass:
            return False, props

    # Level 3: NLRP3 靶向结构过滤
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
# 新增：NLRP3 特异性软评分（从您的两阶段脚本移植）
# ============================================================================

def structural_specificity_score(smiles: str) -> float:
    """基于文献已知 NLRP3 选择性配体结构特征的软评分（0.0 ~ 1.0）"""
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

    # 特征 2: 脲键 (CY-09 骨架)
    urea = Chem.MolFromSmarts('[NH]C(=O)[NH]')
    if urea and mol.HasSubstructMatch(urea):
        score += 0.20
    # 特征 3: 酰胺（不含脲）
    elif Chem.MolFromSmarts('C(=O)[NH]') and mol.HasSubstructMatch(
            Chem.MolFromSmarts('C(=O)[NH]')):
        score += 0.10

    # 特征 4: 含氮杂芳环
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
            break

    # 特征 5: 分子量 + LogP 在训练集高活性化合物集中区间
    if 300 <= mw <= 550 and 1.5 <= logp <= 4.5:
        score += 0.15
    elif 250 <= mw <= 600 and 0.5 <= logp <= 5.5:
        score += 0.05

    # 特征 6: 含氟原子
    if mol.HasSubstructMatch(Chem.MolFromSmarts('[F]')):
        score += 0.10

    # 特征 7: 酯/内酯
    ester = Chem.MolFromSmarts('C(=O)OC')
    if ester and mol.HasSubstructMatch(ester):
        score += 0.05

    return min(score, 1.0)


def batch_specificity_scores(smiles_list: List[str],
                              show_progress: bool = True) -> np.ndarray:
    """批量计算特异性软分"""
    iter_obj = (tqdm(smiles_list, desc="特异性评分", unit="mol")
                if show_progress else smiles_list)
    return np.array([structural_specificity_score(smi) for smi in iter_obj])


class Mol2VecFeaturizer:
    def __init__(self, model_path: Optional[str] = None, radius: int = 1,
                 embedding_dim: int = 300):
        if not MOL2VEC_AVAILABLE:
            raise ImportError("mol2vec 未安装！")
        self.radius = radius
        self.embedding_dim = embedding_dim
        self.model = None
        if model_path and Path(model_path).exists():
            log.info(f"加载 Mol2vec 模型: {model_path}")
            self.model = word2vec.Word2Vec.load(model_path)
            self.embedding_dim = self.model.wv.vector_size

    def _mol_to_sentence(self, mol):
        if mol is None:
            return None
        try:
            return mol2alt_sentence(mol, self.radius)
        except:
            return None

    def featurize(self, smiles_list: List[str]) -> np.ndarray:
        if self.model is None:
            raise ValueError("Mol2vec 模型未初始化")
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
                if isinstance(result, np.ndarray) and result.shape[0] > 0:
                    features.append(result[0])
                else:
                    features.append(np.zeros(self.embedding_dim))
            except:
                vecs = [self.model.wv[w] for w in sent if w in self.model.wv]
                features.append(np.mean(vecs, axis=0) if vecs
                                else np.zeros(self.embedding_dim))
        return np.array(features)


# ============================================================================
# 5. 神经网络模块（从训练文件原样复制）
# ============================================================================

# ---------- 1D 编码器 ----------
class Mol2VecEncoder(nn.Module):
    def __init__(self, input_dim: int = 300, hidden_dim: int = 256,
                 output_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


# ---------- 2D 编码器 D-MPNN ----------
class DMPNN(nn.Module):
    def __init__(self, in_channels: int = 39, edge_dim: int = 12,
                 hidden_channels: int = 128, output_dim: int = 128,
                 num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.hidden_channels = hidden_channels
        self.output_dim = output_dim

        self.W_i = nn.Linear(in_channels + edge_dim, hidden_channels)
        self.W_h = nn.Linear(hidden_channels, hidden_channels)
        self.W_o = nn.Linear(in_channels + hidden_channels, hidden_channels)

        self.bn_layers = nn.ModuleList([
            nn.BatchNorm1d(hidden_channels) for _ in range(num_layers)
        ])
        self.bn_out = nn.BatchNorm1d(hidden_channels)

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_channels, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, edge_attr, batch = (data.x, data.edge_index,
                                            data.edge_attr, data.batch)
        row, col = edge_index
        num_edges = edge_index.size(1)

        edge_input = torch.cat([x[row], edge_attr], dim=-1)
        edge_hidden = F.relu(self.W_i(edge_input))

        if hasattr(data, 'reverse_edge_idx') and data.reverse_edge_idx is not None:
            reverse_edge_idx = data.reverse_edge_idx
        else:
            reverse_edge_idx = self._get_reverse_edge_indices(edge_index, num_edges)

        for layer_idx in range(self.num_layers):
            node_messages = torch.zeros(x.size(0), self.hidden_channels,
                                        device=x.device)
            node_messages.scatter_add_(
                0, col.unsqueeze(-1).expand_as(edge_hidden), edge_hidden)

            edge_msg = node_messages[row]

            if reverse_edge_idx is not None and len(reverse_edge_idx) > 0:
                valid_mask = reverse_edge_idx >= 0
                if valid_mask.any():
                    edge_msg[valid_mask] -= edge_hidden[reverse_edge_idx[valid_mask]]

            edge_hidden_new = self.W_h(edge_msg)
            edge_hidden_new = self.bn_layers[layer_idx](edge_hidden_new)
            edge_hidden_new = F.relu(edge_hidden_new)
            edge_hidden = (edge_hidden +
                           F.dropout(edge_hidden_new, p=self.dropout,
                                     training=self.training))

        node_hidden = torch.zeros(x.size(0), self.hidden_channels, device=x.device)
        node_hidden.scatter_add_(
            0, col.unsqueeze(-1).expand_as(edge_hidden), edge_hidden)

        node_output = torch.cat([x, node_hidden], dim=-1)
        node_output = F.relu(self.bn_out(self.W_o(node_output)))
        node_output = F.dropout(node_output, p=self.dropout,
                                training=self.training)

        graph_repr = (global_mean_pool(node_output, batch) +
                      global_max_pool(node_output, batch))

        return self.output_proj(graph_repr)

    def _get_reverse_edge_indices(self, edge_index, num_edges):
        if num_edges == 0:
            return None
        row, col = edge_index
        device = edge_index.device
        max_nodes = max(row.max().item(), col.max().item()) + 1
        edge_hash = row * max_nodes + col
        reverse_hash = col * max_nodes + row
        sorted_hash, sorted_indices = torch.sort(edge_hash)
        positions = torch.searchsorted(sorted_hash, reverse_hash)
        positions = positions.clamp(max=num_edges - 1)
        found_mask = sorted_hash[positions] == reverse_hash
        reverse_idx = torch.where(
            found_mask,
            sorted_indices[positions],
            torch.tensor(-1, device=device)
        )
        return reverse_idx


# ---------- 3D 编码器 SphereNet ----------
class RBFExpansion(nn.Module):
    def __init__(self, num_rbf: int = 64, cutoff: float = 5.0):
        super().__init__()
        self.register_buffer('centers', torch.linspace(0, cutoff, num_rbf))
        self.register_buffer('widths', torch.ones(num_rbf) * (cutoff / num_rbf))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        return torch.exp(
            -((distances.unsqueeze(-1) - self.centers) ** 2) / (self.widths ** 2))


class SphericalBasisLayer(nn.Module):
    def __init__(self, num_spherical: int = 7, num_radial: int = 6,
                 cutoff: float = 5.0):
        super().__init__()
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = cutoff

        bessel_weights = torch.tensor(
            [(i + 1) * math.pi for i in range(num_radial)])
        self.register_buffer('bessel_weights', bessel_weights)

    def forward(self, dist: torch.Tensor,
                angle: Optional[torch.Tensor] = None) -> torch.Tensor:
        d_scaled = dist / self.cutoff
        radial = (torch.sin(self.bessel_weights * d_scaled.unsqueeze(-1))
                  / (dist.unsqueeze(-1) + 1e-8))
        cutoff_vals = (0.5 * (torch.cos(dist * math.pi / self.cutoff) + 1.0)
                       * (dist < self.cutoff).float())
        radial = radial * cutoff_vals.unsqueeze(-1)

        if angle is None:
            return radial

        cos_angle = torch.cos(angle)
        spherical = [torch.ones_like(cos_angle) * 0.5 * math.sqrt(1.0 / math.pi)]
        if self.num_spherical > 1:
            spherical.append(0.5 * math.sqrt(3.0 / math.pi) * cos_angle)
        if self.num_spherical > 2:
            spherical.append(
                0.25 * math.sqrt(5.0 / math.pi) * (3 * cos_angle ** 2 - 1))
        for l in range(3, self.num_spherical):
            spherical.append(cos_angle ** l)

        spherical = torch.stack(spherical, dim=-1)
        basis = radial.unsqueeze(-1) * spherical.unsqueeze(-2)
        return basis.view(dist.size(0), -1)


class SphereNetInteraction(MessagePassing):
    def __init__(self, hidden_channels: int, num_spherical: int,
                 num_radial: int, cutoff: float):
        super().__init__(aggr='add', flow='target_to_source')
        self.sbf = SphericalBasisLayer(num_spherical, num_radial, cutoff)
        basis_dim = num_spherical * num_radial

        self.mlp_msg = nn.Sequential(
            nn.Linear(hidden_channels + basis_dim, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU()
        )
        self.mlp_update = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels)
        )
        self.layer_norm = nn.LayerNorm(hidden_channels)

    def forward(self, x, edge_index, dist, angle):
        basis = self.sbf(dist, angle)
        out = self.propagate(edge_index, x=x, basis=basis)
        out = self.mlp_update(torch.cat([x, out], dim=-1))
        return self.layer_norm(out + x)

    def message(self, x_j, basis):
        return self.mlp_msg(torch.cat([x_j, basis], dim=-1))


class SphereNetEncoder(nn.Module):
    def __init__(self, in_channels: int = 39, hidden_channels: int = 128,
                 output_dim: int = 128, num_layers: int = 4,
                 num_spherical: int = 7, num_radial: int = 6,
                 cutoff: float = 5.0, dropout: float = 0.2):
        super().__init__()
        self.cutoff = cutoff
        self.output_dim = output_dim

        self.atom_embed = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels)
        )
        self.z_embed = nn.Embedding(100, hidden_channels)

        self.rbf = RBFExpansion(num_rbf=num_radial * 8, cutoff=cutoff)
        self.dist_embed = nn.Sequential(
            nn.Linear(num_radial * 8, hidden_channels),
            nn.SiLU()
        )

        self.interactions = nn.ModuleList([
            SphereNetInteraction(hidden_channels, num_spherical, num_radial, cutoff)
            for _ in range(num_layers)
        ])

        self.output_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels // 2, hidden_channels // 4)
            )
            for _ in range(num_layers)
        ])

        final_dim = hidden_channels // 4 * num_layers + hidden_channels
        self.final_proj = nn.Sequential(
            nn.Linear(final_dim, hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, z, pos, edge_index, batch = (data.x, data.z, data.pos,
                                         data.edge_index, data.batch)

        h = self.atom_embed(x) + self.z_embed(z)
        row, col = edge_index
        dist = torch.norm(pos[row] - pos[col], dim=-1)
        angle = self._compute_angles(pos, edge_index, dist)

        outputs = []
        for i, interaction in enumerate(self.interactions):
            h = interaction(h, edge_index, dist, angle)
            outputs.append(self.output_blocks[i](h))

        h_global = (global_mean_pool(h, batch) + global_max_pool(h, batch))
        out_global = [global_mean_pool(o, batch) + global_max_pool(o, batch)
                      for o in outputs]

        combined = torch.cat([h_global] + out_global, dim=-1)
        return self.final_proj(combined)

    def _compute_angles(self, pos, edge_index, dist):
        row, col = edge_index
        vec = (pos[row] - pos[col]) / (dist.unsqueeze(-1) + 1e-8)
        z_axis = torch.tensor([0., 0., 1.], device=pos.device)
        cos_angle = torch.sum(vec * z_axis, dim=-1)
        return torch.acos(torch.clamp(cos_angle, -1.0, 1.0))


# ---------- 融合模块 ----------
class CrossModalAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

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

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x1.size(0)

        q1 = self.W_q1(x1).view(batch_size, self.num_heads, self.head_dim)
        k2 = self.W_k1(x2).view(batch_size, self.num_heads, self.head_dim)
        v2 = self.W_v1(x2).view(batch_size, self.num_heads, self.head_dim)

        attn1 = torch.einsum('bhd,bhd->bh', q1, k2) * self.scale
        attn1 = F.softmax(attn1, dim=-1)
        attn1 = self.dropout(attn1)
        out1 = torch.einsum('bh,bhd->bhd', attn1, v2).reshape(batch_size, self.dim)
        out1 = self.out_proj1(out1)
        enh_x1 = self.norm1(x1 + self.dropout(out1))

        q2 = self.W_q2(x2).view(batch_size, self.num_heads, self.head_dim)
        k1 = self.W_k2(x1).view(batch_size, self.num_heads, self.head_dim)
        v1 = self.W_v2(x1).view(batch_size, self.num_heads, self.head_dim)

        attn2 = torch.einsum('bhd,bhd->bh', q2, k1) * self.scale
        attn2 = F.softmax(attn2, dim=-1)
        attn2 = self.dropout(attn2)
        out2 = torch.einsum('bh,bhd->bhd', attn2, v1).reshape(batch_size, self.dim)
        out2 = self.out_proj2(out2)
        enh_x2 = self.norm2(x2 + self.dropout(out2))

        return enh_x1, enh_x2


class GatedFusionUnit(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        self.transform = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([x1, x2], dim=-1)
        gate = self.gate(concat)
        gated = gate * x1 + (1 - gate) * x2
        fused = self.transform(concat)
        return self.norm(gated + fused)


class LowRankBilinearFusion(nn.Module):
    def __init__(self, dim1: int, dim2: int, output_dim: int,
                 rank: int = 16, dropout: float = 0.1):
        super().__init__()
        self.rank = rank
        self.output_dim = output_dim
        self.U = nn.Linear(dim1, rank * output_dim, bias=False)
        self.V = nn.Linear(dim2, rank * output_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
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

        self.bilinear_final = LowRankBilinearFusion(
            dim, dim * 2, dim, rank=16, dropout=dropout)

        self.final_fusion = nn.Sequential(
            nn.Linear(dim * 4, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim)
        )

        self.importance_net = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.ReLU(),
            nn.Linear(dim, 3),
            nn.Softmax(dim=-1)
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor,
                x3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

        weighted_orig = (importance[:, 0:1] * x1 +
                         importance[:, 1:2] * x2 +
                         importance[:, 2:3] * x3)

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
        self.combine = nn.Sequential(
            nn.Linear(dim * 3, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim)
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, None]:
        x1_attn, x2_attn = self.cross_attn(x1, x2)
        gated = self.gated_fusion(x1_attn, x2_attn)
        bilinear = self.bilinear(x1_attn, x2_attn)
        concat = torch.cat([gated, bilinear, (x1_attn + x2_attn) / 2], dim=-1)
        return self.combine(concat), None


# ---------- 主融合模型 ----------
class MultiModalFusionNet(nn.Module):
    FUSION_MODES = ['1D+2D+3D', '1D+2D', '1D+3D', '2D+3D', '1D', '2D', '3D']

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.fusion_mode = config.get('fusion_mode', '1D+2D+3D')
        assert self.fusion_mode in self.FUSION_MODES

        hidden_dim = config.get('hidden_dim', 128)
        dropout = config.get('dropout', 0.2)

        if '1D' in self.fusion_mode:
            self.encoder_1d = Mol2VecEncoder(
                input_dim=config.get('mol2vec_dim', 300),
                hidden_dim=hidden_dim * 2,
                output_dim=hidden_dim,
                dropout=dropout
            )

        if '2D' in self.fusion_mode:
            self.encoder_2d = DMPNN(
                in_channels=39, edge_dim=12,
                hidden_channels=hidden_dim, output_dim=hidden_dim,
                num_layers=config.get('dmpnn_layers', 3),
                dropout=dropout
            )

        if '3D' in self.fusion_mode:
            self.encoder_3d = SphereNetEncoder(
                in_channels=39, hidden_channels=hidden_dim,
                output_dim=hidden_dim,
                num_layers=config.get('spherenet_layers', 4),
                num_spherical=config.get('num_spherical', 7),
                num_radial=config.get('num_radial', 6),
                cutoff=config.get('cutoff', 5.0),
                dropout=config.get('spherenet_dropout', dropout)
            )

        if self.fusion_mode == '1D+2D+3D':
            self.fusion = HierarchicalTrimodalFusion(hidden_dim, dropout)
        else:
            self.fusion = BimodalFusion(hidden_dim, dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)
        )

    def forward(self, mol2vec_feat=None, graph_2d=None, graph_3d=None) -> Dict:
        encodings = {}
        if '1D' in self.fusion_mode: encodings['1D'] = self.encoder_1d(mol2vec_feat)
        if '2D' in self.fusion_mode: encodings['2D'] = self.encoder_2d(graph_2d)
        if '3D' in self.fusion_mode: encodings['3D'] = self.encoder_3d(graph_3d)

        weights = None
        if self.fusion_mode == '1D+2D+3D':
            fused, weights = self.fusion(encodings['1D'], encodings['2D'], encodings['3D'])
        elif self.fusion_mode == '1D+2D':
            fused, weights = self.fusion(encodings['1D'], encodings['2D'])
        elif self.fusion_mode == '1D+3D':
            fused, weights = self.fusion(encodings['1D'], encodings['3D'])
        elif self.fusion_mode == '2D+3D':
            fused, weights = self.fusion(encodings['2D'], encodings['3D'])
        elif self.fusion_mode == '1D':
            fused = encodings['1D']
        elif self.fusion_mode == '2D':
            fused = encodings['2D']
        elif self.fusion_mode == '3D':
            fused = encodings['3D']
        else:
            raise ValueError(f"Unsupported fusion mode: {self.fusion_mode}")

        logits = self.classifier(fused)
        return {'logits': logits, 'features': fused, 'weights': weights}


# ============================================================================
# 6. 筛选数据集（与训练文件一致，但支持缓存和过滤）
# ============================================================================

def collate_multimodal(batch: List[Dict]) -> Dict:
    result = {
        'labels': torch.tensor([s.get('label', 0) for s in batch], dtype=torch.long)
    }

    if 'mol2vec' in batch[0]:
        result['mol2vec'] = torch.tensor(
            np.stack([s['mol2vec'] for s in batch]), dtype=torch.float)

    if 'graph_2d' in batch[0]:
        graphs_2d = [s['graph_2d'] for s in batch]
        all_rev_idx = []
        edge_offset = 0
        for g in graphs_2d:
            if hasattr(g, 'reverse_edge_idx') and g.reverse_edge_idx is not None:
                all_rev_idx.append(g.reverse_edge_idx + edge_offset)
            edge_offset += g.edge_index.size(1)

        batched_graph = Batch.from_data_list(graphs_2d)
        if all_rev_idx:
            batched_graph.reverse_edge_idx = torch.cat(all_rev_idx, dim=0)
        result['graph_2d'] = batched_graph

    if 'graph_3d' in batch[0]:
        result['graph_3d'] = Batch.from_data_list([s['graph_3d'] for s in batch])

    result['smiles_list'] = [s['smiles'] for s in batch]
    result['orig_idx'] = [s.get('orig_idx', -1) for s in batch]
    return result


class ScreeningDataset(Dataset):
    def __init__(self,
                 smiles_list: List[str],
                 fusion_mode: str,
                 cutoff: float = 5.0,
                 mol2vec_features: Optional[np.ndarray] = None,
                 conformer_cache: Optional[Dict] = None,
                 apply_filter: bool = True,           # 新增：是否应用药性过滤
                 strict_filter: bool = False,         # 新增：严格过滤
                 nlrp3_filter: bool = False,          # 新增：NLRP3结构过滤
                 show_progress: bool = True):

        self.fusion_mode = fusion_mode
        self.valid_data = []
        self.failed = []
        self.filter_stats = {'ro5': 0, 'nlrp3': 0, '2d_fail': 0, '3d_fail': 0}

        conformer_gen = ConformerGenerator() if '3D' in fusion_mode else None

        iter_obj = (tqdm(enumerate(smiles_list), total=len(smiles_list),
                         desc="构建数据集", unit="mol")
                    if show_progress else enumerate(smiles_list))

        for i, smi in iter_obj:
            # ===== 新增：药性过滤 =====
            if apply_filter:
                ok, props = drug_like_filter(
                    smi, strict=strict_filter, nlrp3_mode=nlrp3_filter)
                if not ok:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        ar = rdMolDescriptors.CalcNumAromaticRings(mol)
                        ha = mol.GetNumHeavyAtoms()
                        if nlrp3_filter and (ar < 1 or ha < 18):
                            self.filter_stats['nlrp3'] += 1
                        else:
                            self.filter_stats['ro5'] += 1
                    self.failed.append({'smiles': smi, 'reason': 'drug_filter_failed'})
                    continue
            else:
                props = {}

            sample = {'smiles': smi, 'props': props, 'orig_idx': i, 'label': 0}

            if '1D' in fusion_mode and mol2vec_features is not None:
                sample['mol2vec'] = mol2vec_features[i]

            if '2D' in fusion_mode:
                g2d = mol_to_2d_graph(smi)
                if g2d is None:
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
                        edge_weight=torch.tensor(feat['edge_weight'], dtype=torch.float)
                    )
                else:
                    g3d = mol_to_3d_graph(smi, cutoff, conformer_gen)
                    if g3d is None:
                        self.failed.append({'smiles': smi, 'reason': '3d_failed'})
                        continue
                    sample['graph_3d'] = g3d

            self.valid_data.append(sample)

        log.info(f"数据集构建完成: {len(self.valid_data):,} 有效, "
                 f"过滤统计: Ro5={self.filter_stats['ro5']}, "
                 f"NLRP3结构={self.filter_stats['nlrp3']}, "
                 f"2D失败={self.filter_stats['2d_fail']}, "
                 f"3D失败={self.filter_stats['3d_fail']}")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        return self.valid_data[idx]


# ============================================================================
# 7. 虚拟筛选器（推理引擎）
# ============================================================================

class VirtualScreener:
    def __init__(self, model_path: str, model_config: Dict,
                 device: str = 'auto', batch_size: int = 64):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        log.info(f"加载模型: {model_path}  设备: {self.device}")
        self.model = MultiModalFusionNet(model_config)
        state = torch.load(model_path, map_location=self.device)
        # 如果 state 是完整 dict 且包含 'model_state_dict'，则提取
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.fusion_mode = model_config.get('fusion_mode', '1D+2D+3D')
        self.batch_size = batch_size
        log.info(f"模型加载成功，融合模式: {self.fusion_mode}")

    @torch.no_grad()
    def screen(self, dataset: ScreeningDataset,
               num_workers: int = 0) -> pd.DataFrame:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            collate_fn=collate_multimodal, num_workers=num_workers,
                            pin_memory=(self.device.type == 'cuda'))

        all_probs = []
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
        smiles_list = [s['smiles'] for s in dataset.valid_data[:n]]
        orig_idx = [s['orig_idx'] for s in dataset.valid_data[:n]]

        df = pd.DataFrame({
            'smiles': smiles_list,
            'score': all_probs,
            'orig_idx': orig_idx,
        })

        if all_weights and len(all_weights) == n:
            w_arr = np.array(all_weights)
            n_cols = w_arr.shape[1]
            col_names = ['w_1d', 'w_2d', 'w_3d'][:n_cols]
            for j, col in enumerate(col_names):
                df[col] = w_arr[:, j]

        return df.sort_values('score', ascending=False).reset_index(drop=True)


# ============================================================================
# 8. 多样性过滤（可选后处理）
# ============================================================================

def diversity_filter(df: pd.DataFrame,
                     top_n: int = 500,
                     similarity_threshold: float = 0.65,
                     radius: int = 2,
                     n_bits: int = 2048) -> pd.DataFrame:
    """
    基于 Morgan 指纹 Tanimoto 相似度的贪心去冗余
    输入 df 应已按 score 降序排列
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
# 9. 工具函数：加载数据库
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


def generate_conformer_cache(smiles_list: List[str],
                             cache_path: str,
                             cutoff: float = 5.0,
                             num_confs: int = 1,
                             n_jobs: int = -1) -> Dict[str, Any]:
    """
    生成 3D 构象并缓存到磁盘（简单串行版本，如需并行可参考两阶段脚本）
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        log.info(f"加载已有构象缓存: {cache_path}")
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        return cache

    log.info(f"生成 3D 构象 (总计 {len(smiles_list):,} 个)...")
    cache = {}
    gen = ConformerGenerator(num_confs=num_confs)
    for smi in tqdm(smiles_list, desc="构象生成", unit="mol"):
        g3d = mol_to_3d_graph(smi, cutoff, gen)
        if g3d is None:
            continue
        feat = {
            'x': g3d.x.numpy(),
            'z': g3d.z.numpy(),
            'pos': g3d.pos.numpy(),
            'edge_index': g3d.edge_index.numpy(),
            'edge_weight': g3d.edge_weight.numpy(),
        }
        cache[smi] = feat

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    log.info(f"构象缓存已保存: {cache_path} (成功: {len(cache)} 个)")
    return cache


# ============================================================================
# 10. 主函数
# ============================================================================

def run_screening(config: Dict) -> pd.DataFrame:
    """
    单阶段虚拟筛选主函数
    config 必须包含:
        - model_path: 训练好的模型权重路径
        - model_config: 模型配置字典（与训练时一致）
        - database_path: 输入数据库路径
        - output_dir: 输出目录
    可选:
        - mol2vec_path: Mol2vec 模型路径（如果需要1D）
        - conformer_cache_path: 3D 构象缓存路径
        - batch_size, num_workers, device 等
        - apply_diversity_filter: 是否应用多样性过滤
        - diversity_top_n, diversity_threshold 等
    """
    log.info("\n" + "=" * 70)
    log.info("单阶段虚拟筛选 (基于训练文件 v26)")
    log.info("=" * 70)

    # 读取数据库
    smiles_list = load_database(config['database_path'])

    # 准备输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = config.get('run_name', f'screening_{timestamp}')
    output_dir = Path(config['output_dir']) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"输出目录: {output_dir}")

    # 如果需要 1D 模态，准备 Mol2vec 特征
    fusion_mode = config['model_config'].get('fusion_mode', '1D+2D+3D')
    mol2vec_features = None
    if '1D' in fusion_mode:
        if MOL2VEC_AVAILABLE:
            mol2vec_path = config.get('mol2vec_path')
            mol2vec_dim = config['model_config'].get('mol2vec_dim', 300)
            featurizer = Mol2VecFeaturizer(model_path=mol2vec_path, embedding_dim=mol2vec_dim)
            mol2vec_features = featurizer.featurize(smiles_list)
            log.info(f"Mol2vec 特征生成完成，维度: {mol2vec_features.shape}")
        else:
            log.error("1D 模态需要 mol2vec，但未安装")
            raise ImportError("mol2vec not installed")

    # 如果需要 3D 模态，准备构象缓存
    conformer_cache = None
    if '3D' in fusion_mode:
        cache_path = config.get('conformer_cache_path')
        if cache_path:
            cutoff = config['model_config'].get('cutoff', 5.0)
            conformer_cache = generate_conformer_cache(
                smiles_list, cache_path, cutoff=cutoff,
                num_confs=config.get('num_confs_3d', 1),
                n_jobs=config.get('n_jobs', 1)
            )

    # 构建数据集
    dataset = ScreeningDataset(
        smiles_list,
        fusion_mode=fusion_mode,
        cutoff=config['model_config'].get('cutoff', 5.0),
        mol2vec_features=mol2vec_features,
        conformer_cache=conformer_cache,
        apply_filter=config.get('apply_filter', True),  # 新增
        strict_filter=config.get('strict_filter', False),  # 新增
        nlrp3_filter=config.get('nlrp3_filter', False),
        show_progress=True
    )

    # 初始化筛选器
    screener = VirtualScreener(
        model_path=config['model_path'],
        model_config=config['model_config'],
        device=config.get('device', 'auto'),
        batch_size=config.get('batch_size', 64)
    )

    # 执行预测
    results = screener.screen(dataset, num_workers=config.get('num_workers', 0))
    if config.get('apply_specificity_score', True):
        log.info("计算 NLRP3 特异性软分...")
        spec_scores = batch_specificity_scores(results['smiles'].tolist())
        results['specificity_score'] = spec_scores

        w = config.get('specificity_weight', 0.30)
        results['composite_score'] = results['score'] * (1 - w) + results['specificity_score'] * w
        results = results.sort_values('composite_score', ascending=False).reset_index(drop=True)


    # 保存原始结果
    results.to_csv(output_dir / 'scores_raw.csv', index=False)
    log.info(f"原始结果已保存: {output_dir / 'scores_raw.csv'}")
    save_top_n = config.get('save_top_n', [20, 50, 100, 500])
    for n in save_top_n:
        top_df = results.head(n)
        top_df.to_csv(output_dir / f'top{n}_hits.csv', index=False)
        log.info(f"已保存 top {n} 结果: top{n}_hits.csv")

    # 可选多样性过滤
    if config.get('apply_diversity_filter', False):
        filtered = diversity_filter(
            results,
            top_n=config.get('diversity_top_n', 500),
            similarity_threshold=config.get('diversity_threshold', 0.65)
        )
        filtered.to_csv(output_dir / 'scores_diverse.csv', index=False)
        log.info(f"多样性过滤后结果: {output_dir / 'scores_diverse.csv'}")

    # 保存失败记录
    if dataset.failed:
        failed_df = pd.DataFrame(dataset.failed)
        failed_df.to_csv(output_dir / 'failed_molecules.csv', index=False)
        log.info(f"失败分子记录: {output_dir / 'failed_molecules.csv'}")

    # 保存配置副本
    with open(output_dir / 'screening_config.yaml', 'w') as f:
        yaml.dump(config, f)

        # ===== 打印汇总信息 =====
        log.info("=" * 70)
        log.info(f"筛选汇总 (基于 {config['model_config']['fusion_mode']} 模型)")
        log.info("=" * 70)
        log.info(f"  原始输入分子数:           {len(smiles_list):>10,}")
        log.info(f"  药性过滤剔除:             {len(dataset.failed):>10,}  "
                 f"(Ro5={dataset.filter_stats['ro5']}, NLRP3结构={dataset.filter_stats['nlrp3']})")
        log.info(f"  有效分子数:                {len(dataset.valid_data):>10,}")

        if 'specificity_score' in results.columns:
            log.info(f"  平均特异性软分:           {results['specificity_score'].mean():>10.3f}")
            log.info(f"  Score 范围:               {results['score'].min():.3f} ~ {results['score'].max():.3f}")

            final_top_n = config.get('final_top_n', 500)
            final_hits = results.head(final_top_n)
            log.info(f"  最终候选 (top {final_top_n}):     {len(final_hits):>10,}")

            if 'composite_score' in results.columns:
                w = config.get('specificity_weight', 0.30)
                log.info(f"  综合分权重:                {(1 - w) * 100:.0f}%×score + {w * 100:.0f}%×specificity")
        else:
            log.info(f"  Score 范围:               {results['score'].min():.3f} ~ {results['score'].max():.3f}")
            final_top_n = config.get('final_top_n', 500)
            final_hits = results.head(final_top_n)
            log.info(f"  最终候选 (top {final_top_n}):     {len(final_hits):>10,}")

        log.info(f"  结果目录:                {output_dir}")
        log.info("=" * 70)
    return results


def main():
    parser = argparse.ArgumentParser(description='单阶段虚拟筛选（基于训练文件 v26）')
    parser.add_argument('--config', '-c', required=True,
                        help='YAML 配置文件路径')
    parser.add_argument('--model_path', help='覆盖模型权重路径')
    parser.add_argument('--database', help='覆盖数据库路径')
    parser.add_argument('--output', '-o', help='覆盖输出目录')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.model_path:
        config['model_path'] = args.model_path
    if args.database:
        config['database_path'] = args.database
    if args.output:
        config['output_dir'] = args.output

    # 确保必要的键存在
    assert 'model_path' in config, "配置文件中必须包含 model_path"
    assert 'model_config' in config, "配置文件中必须包含 model_config"
    assert 'database_path' in config, "配置文件中必须包含 database_path"
    assert 'output_dir' in config, "配置文件中必须包含 output_dir"

    run_screening(config)


if __name__ == '__main__':
    main()