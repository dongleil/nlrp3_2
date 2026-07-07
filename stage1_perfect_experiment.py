"""
Stage 1: 1D分子指纹方法对比实验（完美版）
==================================================
对比 ECFP4, MACCS, RDKit 三种指纹 × 5种模型 = 15个组合

特性：
1. 使用统一实验管理框架
2. 每次运行都有唯一编号和时间戳
3. 完整的输出文件（报告、模型、图表、数据）
4. 标准化的目录结构
5. 方便后续与Stage 2/3对比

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
from typing import Dict, List, Tuple, Any

# 科学计算
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix,
    roc_curve, precision_recall_curve
)

# XGBoost and LightGBM
import xgboost as xgb
import lightgbm as lgb

# RDKit
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Descriptors

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent.parent))

# 导入统一实验管理器
from unified_experiment_manager import (
    UnifiedExperimentManager,
    Stage1ExperimentHelper,
    save_training_report,
    save_comparison_report
)


# ============================================================================
# 数据加载与预处理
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


def load_and_split_data(
    data_path: str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    加载数据并划分训练/验证/测试集
    
    Returns:
        train_df, val_df, test_df
    """
    print("\n" + "="*80)
    print("📊 LOADING DATA")
    print("="*80)
    
    df = smart_read_csv(Path(data_path))
    print(f"✅ Loaded {len(df)} molecules")
    print(f"   - Active: {(df['label']==1).sum()} ({(df['label']==1).sum()/len(df)*100:.1f}%)")
    print(f"   - Inactive: {(df['label']==0).sum()} ({(df['label']==0).sum()/len(df)*100:.1f}%)")
    
    # 第一次划分：分出测试集
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df['label']
    )
    
    # 第二次划分：从训练+验证集中分出验证集
    val_size_adjusted = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=train_val_df['label']
    )
    
    print(f"\n📦 Dataset Split:")
    print(f"   - Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"   - Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"   - Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df


# ============================================================================
# 分子指纹生成
# ============================================================================

def smiles_to_mol(smiles: str):
    """SMILES转分子对象（带错误处理）"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return mol
    except:
        return None


def generate_ecfp4_fingerprint(mol, nBits: int = 2048) -> np.ndarray:
    """生成ECFP4指纹"""
    if mol is None:
        return np.zeros(nBits, dtype=np.int8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=nBits)
    arr = np.zeros(nBits, dtype=np.int8)
    for i in range(nBits):
        arr[i] = fp[i]
    return arr


def generate_maccs_fingerprint(mol) -> np.ndarray:
    """生成MACCS指纹（修复版）"""
    if mol is None:
        return np.zeros(166, dtype=np.int8)
    
    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros(166, dtype=np.int8)
    for i in range(166):
        arr[i] = fp[i]
    return arr


def generate_rdkit_fingerprint(mol, nBits: int = 2048) -> np.ndarray:
    """生成RDKit指纹"""
    if mol is None:
        return np.zeros(nBits, dtype=np.int8)
    fp = Chem.RDKFingerprint(mol, fpSize=nBits)
    arr = np.zeros(nBits, dtype=np.int8)
    for i in range(nBits):
        arr[i] = fp[i]
    return arr


def generate_fingerprints(
    df: pd.DataFrame,
    fingerprint_type: str,
    nBits: int = 2048
) -> np.ndarray:
    """
    为数据集生成指纹
    
    Args:
        df: 包含SMILES的DataFrame
        fingerprint_type: 'ECFP4', 'MACCS', 或 'RDKit'
        nBits: 指纹位数
    
    Returns:
        指纹矩阵 (n_samples, n_bits)
    """
    print(f"\n🔬 Generating {fingerprint_type} fingerprints...")
    
    mols = [smiles_to_mol(smi) for smi in df['smiles']]
    valid_count = sum(1 for mol in mols if mol is not None)
    print(f"   Valid molecules: {valid_count}/{len(mols)}")
    
    if fingerprint_type == 'ECFP4':
        fps = [generate_ecfp4_fingerprint(mol, nBits) for mol in mols]
    elif fingerprint_type == 'MACCS':
        fps = [generate_maccs_fingerprint(mol) for mol in mols]
    elif fingerprint_type == 'RDKit':
        fps = [generate_rdkit_fingerprint(mol, nBits) for mol in mols]
    else:
        raise ValueError(f"Unknown fingerprint type: {fingerprint_type}")
    
    return np.array(fps)


# ============================================================================
# 模型训练与评估
# ============================================================================

def get_model(model_name: str, random_state: int = 42):
    """获取模型实例"""
    if model_name == 'RandomForest':
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=random_state,
            n_jobs=-1
        )
    elif model_name == 'XGBoost':
        return xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            eval_metric='logloss'
        )
    elif model_name == 'LightGBM':
        return lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )
    elif model_name == 'SVM':
        return SVC(
            kernel='rbf',
            probability=True,
            random_state=random_state
        )
    elif model_name == 'LogisticRegression':
        return LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def evaluate_model(model, X, y) -> Dict[str, float]:
    """评估模型性能"""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    
    return {
        'roc_auc': roc_auc_score(y, y_proba),
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0)
    }


def train_single_model(
    model_name: str,
    fingerprint_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42
) -> Dict[str, Any]:
    """训练单个模型并返回完整结果"""
    
    print(f"\n{'='*80}")
    print(f"🔬 Training: {model_name} + {fingerprint_type}")
    print(f"{'='*80}")
    
    # 训练模型
    model = get_model(model_name, random_state)
    model.fit(X_train, y_train)
    
    # 评估
    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)
    
    # 打印结果
    print(f"\n📊 Results:")
    print(f"   Train ROC-AUC: {train_metrics['roc_auc']:.4f}")
    print(f"   Val   ROC-AUC: {val_metrics['roc_auc']:.4f}")
    print(f"   Test  ROC-AUC: {test_metrics['roc_auc']:.4f}")
    
    # 获取预测概率（用于绘图）
    train_proba = model.predict_proba(X_train)[:, 1]
    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    return {
        'model_name': model_name,
        'fingerprint_type': fingerprint_type,
        'model': model,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'predictions': {
            'train_proba': train_proba,
            'val_proba': val_proba,
            'test_proba': test_proba
        }
    }


# ============================================================================
# 可视化
# ============================================================================

def plot_roc_curves(all_results: List[Dict], y_test: np.ndarray, save_dir: Path):
    """绘制所有模型的ROC曲线"""
    plt.figure(figsize=(12, 8))
    
    for result in all_results:
        model_name = result['model_name']
        fp_type = result['fingerprint_type']
        test_proba = result['predictions']['test_proba']
        
        fpr, tpr, _ = roc_curve(y_test, test_proba)
        auc = result['test_metrics']['roc_auc']
        
        label = f"{model_name}+{fp_type} (AUC={auc:.3f})"
        plt.plot(fpr, tpr, label=label, linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - All Models', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    save_path = save_dir / "roc_curves_all.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_performance_comparison(all_results: List[Dict], save_dir: Path):
    """绘制性能对比柱状图"""
    # 准备数据
    data = []
    for result in all_results:
        data.append({
            'Model': f"{result['model_name']}\n{result['fingerprint_type']}",
            'ROC-AUC': result['test_metrics']['roc_auc']
        })
    
    df = pd.DataFrame(data).sort_values('ROC-AUC', ascending=False)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(df)), df['ROC-AUC'], color='steelblue', alpha=0.8)
    
    # 高亮最佳模型
    bars[0].set_color('orangered')
    
    ax.set_xlabel('Model + Fingerprint', fontsize=12)
    ax.set_ylabel('Test ROC-AUC', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df['Model'], rotation=45, ha='right')
    ax.set_ylim([0.85, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(i, row['ROC-AUC'] + 0.005, f"{row['ROC-AUC']:.4f}",
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    save_path = save_dir / "performance_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_fingerprint_comparison(all_results: List[Dict], save_dir: Path):
    """对比不同指纹的平均性能"""
    # 按指纹类型汇总
    fp_performance = {}
    for result in all_results:
        fp = result['fingerprint_type']
        auc = result['test_metrics']['roc_auc']
        
        if fp not in fp_performance:
            fp_performance[fp] = []
        fp_performance[fp].append(auc)
    
    # 计算平均值
    fp_avg = {fp: np.mean(aucs) for fp, aucs in fp_performance.items()}
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    fps = list(fp_avg.keys())
    avgs = [fp_avg[fp] for fp in fps]
    
    bars = ax.bar(fps, avgs, color=['coral', 'skyblue', 'lightgreen'], alpha=0.8)
    
    ax.set_xlabel('Fingerprint Type', fontsize=12)
    ax.set_ylabel('Average Test ROC-AUC', fontsize=12)
    ax.set_title('Fingerprint Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0.85, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for bar, avg in zip(bars, avgs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{avg:.4f}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    save_path = save_dir / "fingerprint_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {save_path}")


# ============================================================================
# 主实验流程
# ============================================================================

def run_stage1_experiment(
    data_path: str = "data/processed/nlrp3_labeled_data.csv",
    output_base: str = "results/training_experiments"
):
    """
    运行Stage 1完整实验
    """
    
    print("\n" + "="*80)
    print("🚀 STAGE 1: 1D FINGERPRINT COMPARISON EXPERIMENT")
    print("="*80)
    
    # 1. 创建实验管理器
    manager = UnifiedExperimentManager(base_dir=output_base)
    
    # 2. 创建实验目录
    exp_dir = manager.create_experiment_directory(
        stage="Stage1_1D",
        method_name="MultiFingerprint",
        description="Comparison of ECFP4, MACCS, and RDKit with 5 ML models"
    )
    
    # 3. 获取标准配置
    config = Stage1ExperimentHelper.get_standard_config()
    
    # 4. 加载数据
    train_df, val_df, test_df = load_and_split_data(
        data_path,
        test_size=config['test_size'],
        val_size=config['val_size'],
        random_state=config['random_state']
    )
    
    # 保存数据备份
    train_df.to_csv(exp_dir / "data" / "train.csv", index=False)
    val_df.to_csv(exp_dir / "data" / "val.csv", index=False)
    test_df.to_csv(exp_dir / "data" / "test.csv", index=False)
    
    y_train = train_df['label'].values
    y_val = val_df['label'].values
    y_test = test_df['label'].values
    
    # 5. 训练所有模型组合
    all_results = []
    
    for fp_name, fp_config in config['fingerprints'].items():
        print(f"\n{'='*80}")
        print(f"🔬 Processing Fingerprint: {fp_name}")
        print(f"{'='*80}")
        
        # 生成指纹
        nBits = fp_config.get('nBits', 2048)
        X_train = generate_fingerprints(train_df, fp_name, nBits)
        X_val = generate_fingerprints(val_df, fp_name, nBits)
        X_test = generate_fingerprints(test_df, fp_name, nBits)
        
        # 训练所有模型
        for model_name in config['models']:
            result = train_single_model(
                model_name=model_name,
                fingerprint_type=fp_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                random_state=config['random_state']
            )
            
            all_results.append(result)
            
            # 保存单个模型
            model_filename = f"{model_name}_{fp_name}.pkl"
            model_path = exp_dir / "models" / model_filename
            with open(model_path, 'wb') as f:
                pickle.dump(result['model'], f)
            
            # 保存单个模型结果（JSON）
            result_json = {
                'model_name': model_name,
                'fingerprint_type': fp_name,
                'train_metrics': result['train_metrics'],
                'val_metrics': result['val_metrics'],
                'test_metrics': result['test_metrics']
            }
            json_path = exp_dir / "results" / f"{model_name}_{fp_name}.json"
            with open(json_path, 'w') as f:
                json.dump(result_json, f, indent=2)
    
    # 6. 找出最佳模型
    best_result = max(all_results, key=lambda x: x['test_metrics']['roc_auc'])
    print(f"\n{'='*80}")
    print(f"🏆 BEST MODEL")
    print(f"{'='*80}")
    print(f"Model: {best_result['model_name']}")
    print(f"Fingerprint: {best_result['fingerprint_type']}")
    print(f"Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
    
    # 保存最佳模型
    best_model_path = exp_dir / "models" / "best_model.pkl"
    with open(best_model_path, 'wb') as f:
        pickle.dump(best_result['model'], f)
    
    # 7. 生成可视化
    print(f"\n{'='*80}")
    print(f"📊 GENERATING VISUALIZATIONS")
    print(f"{'='*80}")
    
    figures_dir = exp_dir / "figures"
    plot_roc_curves(all_results, y_test, figures_dir)
    plot_performance_comparison(all_results, figures_dir)
    plot_fingerprint_comparison(all_results, figures_dir)
    
    # 8. 保存完整结果摘要
    summary_data = {
        'experiment_info': {
            'stage': 'Stage1_1D',
            'method': 'MultiFingerprint',
            'timestamp': datetime.now().isoformat(),
            'total_combinations': len(all_results)
        },
        'best_model': {
            'model_name': best_result['model_name'],
            'fingerprint_type': best_result['fingerprint_type'],
            'test_roc_auc': best_result['test_metrics']['roc_auc'],
            'test_accuracy': best_result['test_metrics']['accuracy'],
            'test_f1': best_result['test_metrics']['f1']
        },
        'all_results': [
            {
                'model_name': r['model_name'],
                'fingerprint_type': r['fingerprint_type'],
                'train_roc_auc': r['train_metrics']['roc_auc'],
                'val_roc_auc': r['val_metrics']['roc_auc'],
                'test_roc_auc': r['test_metrics']['roc_auc']
            }
            for r in all_results
        ],
        'dataset_info': {
            'total_samples': len(train_df) + len(val_df) + len(test_df),
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'active_ratio': float((y_train.sum() + y_val.sum() + y_test.sum()) / 
                                  (len(y_train) + len(y_val) + len(y_test)))
        }
    }
    
    manager.save_experiment_summary(exp_dir, summary_data)
    
    # 9. 生成Markdown报告
    save_training_report(
        exp_dir=exp_dir,
        stage="Stage1_1D",
        method="MultiFingerprint",
        results=best_result['test_metrics'],
        best_config={
            'model': best_result['model_name'],
            'fingerprint': best_result['fingerprint_type']
        }
    )
    
    save_comparison_report(
        exp_dir=exp_dir,
        stage="Stage1_1D",
        all_results=[
            {
                'model_name': f"{r['model_name']}+{r['fingerprint_type']}",
                'config': {},
                'train_roc_auc': r['train_metrics']['roc_auc'],
                'val_roc_auc': r['val_metrics']['roc_auc'],
                'test_roc_auc': r['test_metrics']['roc_auc']
            }
            for r in all_results
        ]
    )
    
    # 10. 完成
    print(f"\n{'='*80}")
    print(f"✅ EXPERIMENT COMPLETED")
    print(f"{'='*80}")
    print(f"📁 Results saved to: {exp_dir}")
    print(f"🏆 Best Model: {best_result['model_name']} + {best_result['fingerprint_type']}")
    print(f"📊 Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
    print(f"{'='*80}\n")
    
    return exp_dir, best_result, all_results


# ============================================================================
# 入口点
# ============================================================================

if __name__ == "__main__":
    # 运行实验
    exp_dir, best_result, all_results = run_stage1_experiment(
        data_path="data/processed/nlrp3_labeled_data.csv"
    )
    
    print("\n✅ Done! Check the experiment directory for all outputs.")
