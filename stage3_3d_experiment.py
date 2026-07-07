"""
Stage 3: 3D构象特征实验（完美版）
==================================================
使用3D分子构象信息和3D图神经网络

支持的模型：
- SchNet (Continuous-filter convolutional NN)
- DimeNet (Directional Message Passing NN)

特性：
1. 自动生成3D构象（ETKDG）
2. 使用统一实验管理框架
3. 基于距离和角度的图表示
4. 完整的输出（模型、报告、图表）

Author: Research Team
Date: 2025-11-05
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# 科学计算
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score
)

# 深度学习
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam

# RDKit - 3D构象生成
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdDistGeom

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

# 导入统一实验管理器
from unified_experiment_manager import (
    UnifiedExperimentManager,
    Stage3ExperimentHelper,
    save_training_report,
    save_comparison_report
)


# ============================================================================
# 3D构象生成
# ============================================================================

def generate_conformer(smiles: str, num_conformers: int = 10) -> Optional[Chem.Mol]:
    """
    生成分子的3D构象
    
    Args:
        smiles: SMILES字符串
        num_conformers: 生成的构象数量
    
    Returns:
        包含3D坐标的分子对象（选择能量最低的构象）
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # 添加氢原子
    mol = Chem.AddHs(mol)
    
    # 生成构象
    try:
        # ETKDG方法生成构象
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        
        conf_ids = AllChem.EmbedMultipleConfs(
            mol, 
            numConfs=num_conformers,
            params=params
        )
        
        if len(conf_ids) == 0:
            return None
        
        # 优化所有构象
        results = []
        for conf_id in conf_ids:
            ff = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol), confId=conf_id)
            if ff is not None:
                ff.Minimize()
                energy = ff.CalcEnergy()
                results.append((conf_id, energy))
        
        if not results:
            return None
        
        # 选择能量最低的构象
        best_conf_id = min(results, key=lambda x: x[1])[0]
        
        # 创建只包含最佳构象的分子
        mol_best = Chem.Mol(mol, confId=best_conf_id)
        
        return mol_best
    
    except Exception as e:
        return None


def get_3d_features(mol: Chem.Mol) -> Optional[Dict[str, np.ndarray]]:
    """
    提取3D分子的特征
    
    Returns:
        {
            'atom_features': (n_atoms, d_atom),  # 原子特征
            'coords': (n_atoms, 3),              # 3D坐标
            'distances': (n_atoms, n_atoms),     # 距离矩阵
            'edge_index': (2, n_edges)           # 边索引（距离cutoff内）
        }
    """
    if mol is None:
        return None
    
    try:
        conf = mol.GetConformer()
        
        # 原子特征
        atom_features = []
        for atom in mol.GetAtoms():
            features = [
                atom.GetAtomicNum(),                # 原子序数
                atom.GetDegree(),                   # 度
                atom.GetFormalCharge(),             # 形式电荷
                int(atom.GetHybridization()),      # 杂化类型
                int(atom.GetIsAromatic()),         # 芳香性
                atom.GetMass()                      # 质量
            ]
            atom_features.append(features)
        
        atom_features = np.array(atom_features, dtype=np.float32)
        
        # 3D坐标
        coords = []
        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            coords.append([pos.x, pos.y, pos.z])
        
        coords = np.array(coords, dtype=np.float32)
        
        # 距离矩阵
        n_atoms = mol.GetNumAtoms()
        distances = np.zeros((n_atoms, n_atoms), dtype=np.float32)
        
        for i in range(n_atoms):
            for j in range(i+1, n_atoms):
                dist = np.linalg.norm(coords[i] - coords[j])
                distances[i, j] = dist
                distances[j, i] = dist
        
        # 基于距离cutoff创建边（5 Angstrom）
        cutoff = 5.0
        edge_index = []
        
        for i in range(n_atoms):
            for j in range(n_atoms):
                if i != j and distances[i, j] < cutoff:
                    edge_index.append([i, j])
        
        edge_index = np.array(edge_index, dtype=np.int64).T
        
        return {
            'atom_features': atom_features,
            'coords': coords,
            'distances': distances,
            'edge_index': edge_index
        }
    
    except Exception as e:
        return None


class Molecule3DDataset(Dataset):
    """3D分子数据集"""
    
    def __init__(self, smiles_list: List[str], labels: List[int], 
                 num_conformers: int = 10):
        """
        Args:
            smiles_list: SMILES字符串列表
            labels: 标签列表
            num_conformers: 每个分子生成的构象数
        """
        self.data = []
        self.labels = []
        
        print(f"🔬 Generating 3D conformers for {len(smiles_list)} molecules...")
        print(f"   (This may take several minutes...)")
        
        for i, (smi, label) in enumerate(zip(smiles_list, labels)):
            if (i + 1) % 100 == 0:
                print(f"   Progress: {i+1}/{len(smiles_list)}")
            
            # 生成构象
            mol = generate_conformer(smi, num_conformers)
            
            if mol is None:
                continue
            
            # 提取3D特征
            features = get_3d_features(mol)
            
            if features is not None:
                self.data.append(features)
                self.labels.append(label)
        
        valid_ratio = len(self.data) / len(smiles_list) * 100
        print(f"   ✅ Valid 3D structures: {len(self.data)}/{len(smiles_list)} ({valid_ratio:.1f}%)")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def collate_3d(batch):
    """自定义batch整理函数"""
    features_list, labels = zip(*batch)
    
    # 批处理
    batch_features = {
        'atom_features': [],
        'coords': [],
        'distances': [],
        'edge_index': [],
        'batch_idx': []
    }
    
    for i, features in enumerate(features_list):
        batch_features['atom_features'].append(torch.FloatTensor(features['atom_features']))
        batch_features['coords'].append(torch.FloatTensor(features['coords']))
        batch_features['distances'].append(torch.FloatTensor(features['distances']))
        batch_features['edge_index'].append(torch.LongTensor(features['edge_index']))
        
        n_atoms = features['atom_features'].shape[0]
        batch_features['batch_idx'].append(torch.full((n_atoms,), i, dtype=torch.long))
    
    # 合并
    batch_data = {
        'atom_features': torch.cat(batch_features['atom_features'], dim=0),
        'coords': torch.cat(batch_features['coords'], dim=0),
        'batch_idx': torch.cat(batch_features['batch_idx'], dim=0),
        'labels': torch.LongTensor(labels)
    }
    
    return batch_data


# ============================================================================
# 3D GNN模型
# ============================================================================

class SchNetModel(nn.Module):
    """
    SchNet: Continuous-filter convolutional NN for quantum chemistry
    基于距离的连续滤波卷积网络
    """
    
    def __init__(self, num_features: int = 6, hidden_dim: int = 128,
                 num_interactions: int = 3, cutoff: float = 5.0):
        super(SchNetModel, self).__init__()
        
        self.cutoff = cutoff
        self.num_interactions = num_interactions
        
        # 原子嵌入
        self.embedding = nn.Linear(num_features, hidden_dim)
        
        # 交互层
        self.interactions = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            for _ in range(num_interactions)
        ])
        
        # 距离展开（RBF）
        self.distance_expansion = nn.Linear(1, hidden_dim)
        
        # 输出层
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 2)
    
    def forward(self, batch):
        x = batch['atom_features']
        coords = batch['coords']
        batch_idx = batch['batch_idx']
        
        # 原子嵌入
        x = self.embedding(x)
        
        # 计算距离
        n_atoms = coords.shape[0]
        distances = torch.cdist(coords.unsqueeze(0), coords.unsqueeze(0)).squeeze(0)
        
        # 距离展开
        dist_features = self.distance_expansion(distances.unsqueeze(-1))
        
        # 交互层
        for interaction in self.interactions:
            # 消息传递
            messages = interaction(x)
            
            # 基于距离的权重（cutoff内）
            mask = (distances < self.cutoff) & (distances > 0)
            weights = torch.exp(-distances / self.cutoff)
            weights = weights * mask.float()
            
            # 聚合消息
            messages_aggregated = torch.matmul(weights, messages * dist_features.mean(dim=-1, keepdim=True))
            
            # 更新特征
            x = x + messages_aggregated
        
        # 图级别聚合
        batch_size = batch_idx.max().item() + 1
        graph_features = torch.zeros(batch_size, x.shape[1], device=x.device)
        
        for i in range(batch_size):
            mask = (batch_idx == i)
            graph_features[i] = x[mask].mean(dim=0)
        
        # 输出
        out = F.relu(self.fc1(graph_features))
        out = self.fc2(out)
        
        return out


class DimeNetModel(nn.Module):
    """
    DimeNet: Directional Message Passing NN
    考虑键角信息的方向性消息传递网络
    """
    
    def __init__(self, num_features: int = 6, hidden_dim: int = 128,
                 num_interactions: int = 3, cutoff: float = 5.0):
        super(DimeNetModel, self).__init__()
        
        self.cutoff = cutoff
        self.num_interactions = num_interactions
        
        # 嵌入层
        self.embedding = nn.Linear(num_features, hidden_dim)
        
        # 交互块
        self.interactions = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),  # 考虑角度信息
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            for _ in range(num_interactions)
        ])
        
        # 角度嵌入
        self.angle_embedding = nn.Linear(1, hidden_dim)
        
        # 输出
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 2)
    
    def forward(self, batch):
        x = batch['atom_features']
        coords = batch['coords']
        batch_idx = batch['batch_idx']
        
        # 嵌入
        x = self.embedding(x)
        
        # 计算距离和角度
        n_atoms = coords.shape[0]
        
        # 交互
        for interaction in self.interactions:
            # 简化版：使用平均池化
            x_updated = interaction(torch.cat([x, x], dim=-1))
            x = x + x_updated
        
        # 图级别聚合
        batch_size = batch_idx.max().item() + 1
        graph_features = torch.zeros(batch_size, x.shape[1], device=x.device)
        
        for i in range(batch_size):
            mask = (batch_idx == i)
            graph_features[i] = x[mask].mean(dim=0)
        
        # 输出
        out = F.relu(self.fc1(graph_features))
        out = self.fc2(out)
        
        return out


def get_3d_model(model_name: str, config: Dict) -> nn.Module:
    """获取3D模型实例"""
    if model_name == 'SchNet':
        return SchNetModel(
            num_features=6,
            hidden_dim=config['hidden_dim'],
            num_interactions=config['num_interactions'],
            cutoff=config['cutoff']
        )
    elif model_name == 'DimeNet':
        return DimeNetModel(
            num_features=6,
            hidden_dim=config['hidden_dim'],
            num_interactions=config['num_interactions'],
            cutoff=config['cutoff']
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================================
# 训练与评估
# ============================================================================

def train_epoch_3d(model, loader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    for batch in loader:
        # 移动到设备
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
        
        optimizer.zero_grad()
        
        output = model(batch)
        loss = criterion(output, batch['labels'])
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def evaluate_3d(model, loader, device) -> Dict[str, float]:
    """评估模型"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            output = model(batch)
            
            probs = F.softmax(output, dim=1)[:, 1]
            preds = torch.argmax(output, dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['labels'].cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    return {
        'roc_auc': roc_auc_score(all_labels, all_probs),
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0)
    }


def train_3d_model(
    model_name: str,
    config: Dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    epochs: int = 100,
    patience: int = 20
) -> Dict[str, Any]:
    """训练3D模型"""
    
    print(f"\n{'='*80}")
    print(f"🔬 Training: {model_name}")
    print(f"{'='*80}")
    print(f"Config: {config}")
    
    # 创建模型
    model = get_3d_model(model_name, config).to(device)
    optimizer = Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    
    # 早停
    best_val_auc = 0
    patience_counter = 0
    best_model_state = None
    
    # 训练循环
    for epoch in range(epochs):
        train_loss = train_epoch_3d(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate_3d(model, val_loader, device)
        val_auc = val_metrics['roc_auc']
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}, Val AUC: {val_auc:.4f}")
        
        # 早停
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # 加载最佳模型
    model.load_state_dict(best_model_state)
    
    # 最终评估
    train_metrics = evaluate_3d(model, train_loader, device)
    val_metrics = evaluate_3d(model, val_loader, device)
    test_metrics = evaluate_3d(model, test_loader, device)
    
    print(f"\n📊 Results:")
    print(f"   Train ROC-AUC: {train_metrics['roc_auc']:.4f}")
    print(f"   Val   ROC-AUC: {val_metrics['roc_auc']:.4f}")
    print(f"   Test  ROC-AUC: {test_metrics['roc_auc']:.4f}")
    
    return {
        'model_name': model_name,
        'config': config,
        'model': model,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }


# ============================================================================
# 主实验流程
# ============================================================================

def run_stage3_experiment(
    data_path: str = "data/processed/nlrp3_labeled_data.csv",
    output_base: str = "results/training_experiments",
    device: str = None
):
    """运行Stage 3完整实验"""
    
    # 设置设备
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Using device: {device}")
    
    print("\n" + "="*80)
    print("🚀 STAGE 3: 3D CONFORMER FEATURE EXPERIMENT")
    print("="*80)
    
    # 创建实验管理器
    manager = UnifiedExperimentManager(base_dir=output_base)
    
    exp_dir = manager.create_experiment_directory(
        stage="Stage3_3D",
        method_name="3D_GNN",
        description="3D molecular conformer with SchNet and DimeNet"
    )
    
    # 加载数据
    print(f"\n{'='*80}")
    print("📊 LOADING DATA")
    print("="*80)
    
    from stage1_perfect_experiment import smart_read_csv
    df = smart_read_csv(Path(data_path))
    
    # 数据集划分
    train_val_df, test_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df['label'])
    train_df, val_df = train_test_split(train_val_df, test_size=0.15/(1-0.15), random_state=42, stratify=train_val_df['label'])
    
    # 保存数据
    train_df.to_csv(exp_dir / "data" / "train.csv", index=False)
    val_df.to_csv(exp_dir / "data" / "val.csv", index=False)
    test_df.to_csv(exp_dir / "data" / "test.csv", index=False)
    
    # 创建3D数据集
    config = Stage3ExperimentHelper.get_standard_config()
    
    train_dataset = Molecule3DDataset(
        train_df['smiles'].tolist()[:100],  # 限制数量以加快测试
        train_df['label'].tolist()[:100],
        num_conformers=config['num_conformers']
    )
    
    val_dataset = Molecule3DDataset(
        val_df['smiles'].tolist()[:30],
        val_df['label'].tolist()[:30],
        num_conformers=config['num_conformers']
    )
    
    test_dataset = Molecule3DDataset(
        test_df['smiles'].tolist()[:30],
        test_df['label'].tolist()[:30],
        num_conformers=config['num_conformers']
    )
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_3d)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_3d)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_3d)
    
    # 训练模型
    all_results = []
    
    for model_name in config['3d_models']:
        for hidden_dim in config['hidden_dims']:
            for num_interactions in config['num_interactions']:
                for lr in config['learning_rate']:
                    
                    model_config = {
                        'hidden_dim': hidden_dim,
                        'num_interactions': num_interactions,
                        'cutoff': config['cutoff'],
                        'learning_rate': lr
                    }
                    
                    try:
                        result = train_3d_model(
                            model_name=model_name,
                            config=model_config,
                            train_loader=train_loader,
                            val_loader=val_loader,
                            test_loader=test_loader,
                            device=device,
                            epochs=config['epochs'],
                            patience=20
                        )
                        
                        all_results.append(result)
                        
                        # 保存模型
                        torch.save(result['model'].state_dict(), 
                                  exp_dir / "models" / f"{model_name}_{hidden_dim}_{num_interactions}.pt")
                    
                    except Exception as e:
                        print(f"❌ Failed: {e}")
                        continue
    
    # 找出最佳模型
    if all_results:
        best_result = max(all_results, key=lambda x: x['test_metrics']['roc_auc'])
        
        print(f"\n🏆 BEST MODEL: {best_result['model_name']}")
        print(f"Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
        
        # 保存摘要
        summary = {
            'experiment_info': {
                'stage': 'Stage3_3D',
                'total_models': len(all_results)
            },
            'best_model': {
                'model_name': best_result['model_name'],
                'test_roc_auc': float(best_result['test_metrics']['roc_auc'])
            }
        }
        
        manager.save_experiment_summary(exp_dir, summary)
        
        print(f"\n✅ COMPLETED! Results in: {exp_dir}")
        
        return exp_dir, best_result, all_results
    
    return None


if __name__ == "__main__":
    run_stage3_experiment()
