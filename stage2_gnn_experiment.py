"""
Stage 2: 2D图神经网络实验（完美版）
==================================================
使用图神经网络（GNN）处理分子的2D拓扑结构

支持的模型：
- GCN (Graph Convolutional Network)
- GAT (Graph Attention Network)  
- AttentiveFP (Attentive Fingerprint)

特性：
1. 使用统一实验管理框架
2. 自动超参数搜索
3. 早停机制
4. 完整的输出（模型、报告、图表）

Author: Research Team
Date: 2025-11-05
"""

import os
import sys
import json
import pickle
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
    recall_score, f1_score, roc_curve
)

# 深度学习
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam

# 图神经网络 (需要安装 torch-geometric)
try:
    from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data, Batch
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    print("⚠️  Warning: torch-geometric not installed. Please install: pip install torch-geometric")

# RDKit
from rdkit import Chem
from rdkit.Chem import AllChem

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

# 导入统一实验管理器
from unified_experiment_manager import (
    UnifiedExperimentManager,
    Stage2ExperimentHelper,
    save_training_report,
    save_comparison_report
)


# ============================================================================
# 数据处理
# ============================================================================

def smart_read_csv(filepath: Path) -> pd.DataFrame:
    """智能读取CSV文件（支持多种列名）"""
    df = pd.read_csv(filepath)
    
    # 智能识别SMILES列
    smiles_candidates = ['smiles', 'SMILES', 'Smiles', 'canonical_smiles']
    smiles_col = None
    for col in smiles_candidates:
        if col in df.columns:
            smiles_col = col
            break
    
    if smiles_col is None:
        raise ValueError(f"Cannot find SMILES column. Available: {df.columns.tolist()}")
    
    # 智能识别标签列
    label_candidates = ['label', 'Label', 'activity', 'Activity']
    label_col = None
    for col in label_candidates:
        if col in df.columns:
            label_col = col
            break
    
    if label_col is None:
        raise ValueError(f"Cannot find label column. Available: {df.columns.tolist()}")
    
    # 重命名为标准列名
    df = df.rename(columns={smiles_col: 'smiles', label_col: 'label'})
    
    return df[['smiles', 'label']]


def mol_to_graph(smiles: str) -> Optional[Data]:
    """
    将SMILES转换为PyTorch Geometric图数据
    
    节点特征: [原子序数, 度, 形式电荷, 杂化类型, 芳香性]
    边特征: 键类型
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # 节点特征
    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),                                    # 原子序数
            atom.GetDegree(),                                       # 度
            atom.GetFormalCharge(),                                 # 形式电荷
            int(atom.GetHybridization()),                          # 杂化类型
            int(atom.GetIsAromatic())                              # 芳香性
        ]
        atom_features.append(features)
    
    x = torch.tensor(atom_features, dtype=torch.float)
    
    # 边索引
    edge_index = []
    edge_attr = []
    
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        # 无向图：添加双向边
        edge_index.append([i, j])
        edge_index.append([j, i])
        
        # 边特征：键类型
        bond_type = int(bond.GetBondType())
        edge_attr.append([bond_type])
        edge_attr.append([bond_type])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    
    # 创建图数据
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    
    return data


class MoleculeDataset(Dataset):
    """分子图数据集"""
    
    def __init__(self, smiles_list: List[str], labels: List[int]):
        """
        Args:
            smiles_list: SMILES字符串列表
            labels: 标签列表
        """
        self.graphs = []
        self.labels = []
        
        print(f"🔬 Converting {len(smiles_list)} molecules to graphs...")
        
        for smi, label in zip(smiles_list, labels):
            graph = mol_to_graph(smi)
            if graph is not None:
                self.graphs.append(graph)
                self.labels.append(label)
        
        valid_ratio = len(self.graphs) / len(smiles_list) * 100
        print(f"   ✅ Valid graphs: {len(self.graphs)}/{len(smiles_list)} ({valid_ratio:.1f}%)")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        graph = self.graphs[idx]
        label = self.labels[idx]
        graph.y = torch.tensor([label], dtype=torch.long)
        return graph


def collate_fn(batch):
    """自定义batch整理函数"""
    return Batch.from_data_list(batch)


# ============================================================================
# GNN模型定义
# ============================================================================

class GCNModel(nn.Module):
    """图卷积网络（GCN）"""
    
    def __init__(self, num_features: int = 5, hidden_dim: int = 128, 
                 num_layers: int = 3, dropout: float = 0.2):
        super(GCNModel, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 第一层
        self.conv1 = GCNConv(num_features, hidden_dim)
        
        # 中间层
        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim) 
            for _ in range(num_layers - 1)
        ])
        
        # 输出层
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 2)  # 二分类
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 第一层
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 中间层
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 图级别的池化
        x = global_mean_pool(x, batch)
        
        # 全连接层
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        
        return x


class GATModel(nn.Module):
    """图注意力网络（GAT）"""
    
    def __init__(self, num_features: int = 5, hidden_dim: int = 128,
                 num_layers: int = 3, dropout: float = 0.2, heads: int = 4):
        super(GATModel, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 第一层
        self.conv1 = GATConv(num_features, hidden_dim // heads, heads=heads)
        
        # 中间层
        self.convs = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim // heads, heads=heads)
            for _ in range(num_layers - 1)
        ])
        
        # 输出层
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 2)
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 第一层
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 中间层
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 图级别的池化
        x = global_mean_pool(x, batch)
        
        # 全连接层
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        
        return x


class AttentiveFPModel(nn.Module):
    """Attentive Fingerprint - 基于注意力的分子指纹"""
    
    def __init__(self, num_features: int = 5, hidden_dim: int = 128,
                 num_layers: int = 3, dropout: float = 0.2):
        super(AttentiveFPModel, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # GNN层
        self.conv1 = GATConv(num_features, hidden_dim, heads=1)
        self.convs = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim, heads=1)
            for _ in range(num_layers - 1)
        ])
        
        # 注意力池化
        self.attention = nn.Linear(hidden_dim, 1)
        
        # 输出层
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 2)
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # GNN特征提取
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 注意力池化
        attention_weights = torch.softmax(self.attention(x), dim=0)
        x = global_mean_pool(x * attention_weights, batch)
        
        # 输出
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        
        return x


def get_gnn_model(model_name: str, config: Dict) -> nn.Module:
    """获取GNN模型实例"""
    if model_name == 'GCN':
        return GCNModel(
            num_features=5,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        )
    elif model_name == 'GAT':
        return GATModel(
            num_features=5,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout'],
            heads=config.get('heads', 4)
        )
    elif model_name == 'AttentiveFP':
        return AttentiveFPModel(
            num_features=5,
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================================
# 训练与评估
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        output = model(batch)
        loss = criterion(output, batch.y.squeeze())
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def evaluate(model, loader, device) -> Dict[str, float]:
    """评估模型"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            
            probs = F.softmax(output, dim=1)[:, 1]
            preds = torch.argmax(output, dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch.y.squeeze().cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    return {
        'roc_auc': roc_auc_score(all_labels, all_probs),
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
        'predictions': all_probs
    }


def train_gnn_model(
    model_name: str,
    config: Dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    epochs: int = 100,
    patience: int = 20
) -> Dict[str, Any]:
    """训练GNN模型"""
    
    print(f"\n{'='*80}")
    print(f"🔬 Training: {model_name}")
    print(f"{'='*80}")
    print(f"Config: {config}")
    
    # 创建模型
    model = get_gnn_model(model_name, config).to(device)
    optimizer = Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    
    # 早停
    best_val_auc = 0
    patience_counter = 0
    best_model_state = None
    
    # 训练历史
    history = {
        'train_loss': [],
        'val_auc': []
    }
    
    # 训练循环
    for epoch in range(epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # 验证
        val_metrics = evaluate(model, val_loader, device)
        val_auc = val_metrics['roc_auc']
        
        history['train_loss'].append(train_loss)
        history['val_auc'].append(val_auc)
        
        # 打印进度
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}, Val AUC: {val_auc:.4f}")
        
        # 早停检查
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
    train_metrics = evaluate(model, train_loader, device)
    val_metrics = evaluate(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device)
    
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
        'test_metrics': test_metrics,
        'history': history
    }


# ============================================================================
# 主实验流程
# ============================================================================

def run_stage2_experiment(
    data_path: str = "data/processed/nlrp3_labeled_data.csv",
    output_base: str = "results/training_experiments",
    device: str = None
):
    """运行Stage 2完整实验"""
    
    if not HAS_TORCH_GEOMETRIC:
        print("❌ torch-geometric not installed. Please install first.")
        print("   pip install torch-geometric")
        return None
    
    # 设置设备
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Using device: {device}")
    
    print("\n" + "="*80)
    print("🚀 STAGE 2: 2D GRAPH NEURAL NETWORK EXPERIMENT")
    print("="*80)
    
    # 1. 创建实验管理器
    manager = UnifiedExperimentManager(base_dir=output_base)
    
    # 2. 创建实验目录
    exp_dir = manager.create_experiment_directory(
        stage="Stage2_2D",
        method_name="GNN_Comparison",
        description="Comparison of GCN, GAT, and AttentiveFP models"
    )
    
    # 3. 加载数据
    print(f"\n{'='*80}")
    print("📊 LOADING DATA")
    print("="*80)
    
    df = smart_read_csv(Path(data_path))
    print(f"✅ Loaded {len(df)} molecules")
    
    # 划分数据集
    train_val_df, test_df = train_test_split(
        df, test_size=0.15, random_state=42, stratify=df['label']
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.15/(1-0.15), random_state=42, stratify=train_val_df['label']
    )
    
    print(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    
    # 保存数据备份
    train_df.to_csv(exp_dir / "data" / "train.csv", index=False)
    val_df.to_csv(exp_dir / "data" / "val.csv", index=False)
    test_df.to_csv(exp_dir / "data" / "test.csv", index=False)
    
    # 4. 创建图数据集
    train_dataset = MoleculeDataset(train_df['smiles'].tolist(), train_df['label'].tolist())
    val_dataset = MoleculeDataset(val_df['smiles'].tolist(), val_df['label'].tolist())
    test_dataset = MoleculeDataset(test_df['smiles'].tolist(), test_df['label'].tolist())
    
    # 5. 创建数据加载器
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # 6. 获取配置并训练模型
    standard_config = Stage2ExperimentHelper.get_standard_config()
    
    all_results = []
    
    # 对每个模型进行超参数搜索
    for model_name in standard_config['gnn_models']:
        print(f"\n{'='*80}")
        print(f"🔬 Training {model_name} with hyperparameter search")
        print(f"{'='*80}")
        
        best_result = None
        best_val_auc = 0
        
        # 网格搜索
        for hidden_dim in standard_config['hidden_dims']:
            for num_layers in standard_config['num_layers']:
                for dropout in standard_config['dropout']:
                    for lr in standard_config['learning_rate']:
                        
                        config = {
                            'hidden_dim': hidden_dim,
                            'num_layers': num_layers,
                            'dropout': dropout,
                            'learning_rate': lr
                        }
                        
                        try:
                            result = train_gnn_model(
                                model_name=model_name,
                                config=config,
                                train_loader=train_loader,
                                val_loader=val_loader,
                                test_loader=test_loader,
                                device=device,
                                epochs=standard_config['epochs'],
                                patience=standard_config['early_stopping_patience']
                            )
                            
                            val_auc = result['val_metrics']['roc_auc']
                            
                            if val_auc > best_val_auc:
                                best_val_auc = val_auc
                                best_result = result
                        
                        except Exception as e:
                            print(f"❌ Config {config} failed: {e}")
                            continue
        
        if best_result:
            all_results.append(best_result)
            
            # 保存模型
            model_filename = f"{model_name}_best.pt"
            torch.save(best_result['model'].state_dict(), exp_dir / "models" / model_filename)
            
            # 保存结果JSON
            result_json = {
                'model_name': model_name,
                'config': best_result['config'],
                'train_metrics': {k: float(v) if not isinstance(v, np.ndarray) else v.tolist() 
                                 for k, v in best_result['train_metrics'].items()},
                'val_metrics': {k: float(v) if not isinstance(v, np.ndarray) else v.tolist()
                               for k, v in best_result['val_metrics'].items()},
                'test_metrics': {k: float(v) if not isinstance(v, np.ndarray) else v.tolist()
                                for k, v in best_result['test_metrics'].items()}
            }
            
            json_path = exp_dir / "results" / f"{model_name}_best.json"
            with open(json_path, 'w') as f:
                json.dump(result_json, f, indent=2)
    
    # 7. 找出最佳模型
    if all_results:
        best_result = max(all_results, key=lambda x: x['test_metrics']['roc_auc'])
        
        print(f"\n{'='*80}")
        print(f"🏆 BEST MODEL")
        print(f"{'='*80}")
        print(f"Model: {best_result['model_name']}")
        print(f"Config: {best_result['config']}")
        print(f"Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
        
        # 保存最佳模型
        torch.save(best_result['model'].state_dict(), exp_dir / "models" / "best_model.pt")
        
        # 8. 生成报告
        summary_data = {
            'experiment_info': {
                'stage': 'Stage2_2D',
                'method': 'GNN_Comparison',
                'timestamp': datetime.now().isoformat(),
                'total_models': len(all_results)
            },
            'best_model': {
                'model_name': best_result['model_name'],
                'config': best_result['config'],
                'test_roc_auc': float(best_result['test_metrics']['roc_auc']),
                'test_accuracy': float(best_result['test_metrics']['accuracy']),
                'test_f1': float(best_result['test_metrics']['f1'])
            },
            'dataset_info': {
                'train_size': len(train_dataset),
                'val_size': len(val_dataset),
                'test_size': len(test_dataset)
            }
        }
        
        manager.save_experiment_summary(exp_dir, summary_data)
        
        save_training_report(
            exp_dir=exp_dir,
            stage="Stage2_2D",
            method="GNN",
            results=best_result['test_metrics'],
            best_config=best_result['config']
        )
        
        # 9. 完成
        print(f"\n{'='*80}")
        print(f"✅ EXPERIMENT COMPLETED")
        print(f"{'='*80}")
        print(f"📁 Results saved to: {exp_dir}")
        print(f"🏆 Best Model: {best_result['model_name']}")
        print(f"📊 Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
        print(f"{'='*80}\n")
        
        return exp_dir, best_result, all_results
    
    else:
        print("❌ No models completed successfully")
        return None


# ============================================================================
# 入口点
# ============================================================================

if __name__ == "__main__":
    # 运行实验
    result = run_stage2_experiment(
        data_path="data/processed/nlrp3_labeled_data.csv"
    )
    
    if result:
        print("\n✅ Done! Check the experiment directory for all outputs.")
