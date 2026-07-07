"""
统一实验管理器 - 适用于所有训练阶段
==================================================
支持：Stage1(1D指纹) / Stage2(2D图神经网络) / Stage3(3D构象) / Stage4(融合)

核心特性：
1. 统一的目录结构
2. 自动递增的实验编号
3. 完整的元数据记录
4. 标准化的输出格式
5. 方便的结果对比

Author: Research Team
Date: 2025-11-05
"""

import os
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional


class UnifiedExperimentManager:
    """统一实验管理器 - 管理所有阶段的实验"""
    
    def __init__(self, base_dir: str = "results/training_experiments"):
        """
        初始化实验管理器
        
        Args:
            base_dir: 实验结果基础目录
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # 实验编号文件
        self.counter_file = self.base_dir / ".experiment_counter"
        
    def get_next_experiment_number(self) -> int:
        """获取下一个实验编号（自动递增）"""
        if self.counter_file.exists():
            with open(self.counter_file, 'r') as f:
                current = int(f.read().strip())
        else:
            current = 0
        
        next_num = current + 1
        with open(self.counter_file, 'w') as f:
            f.write(str(next_num))
        
        return next_num
    
    def create_experiment_directory(
        self, 
        stage: str,
        method_name: str,
        description: Optional[str] = None
    ) -> Path:
        """
        创建实验目录（带唯一标识）
        
        Args:
            stage: 实验阶段 (Stage1_1D, Stage2_2D, Stage3_3D, Stage4_Fusion)
            method_name: 方法名称 (如 MultiFingerprint, GCN, SchNet)
            description: 实验描述（可选）
        
        Returns:
            实验目录路径
        """
        exp_num = self.get_next_experiment_number()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 目录命名格式: Exp{编号}_{阶段}_{方法}_{时间戳}
        dir_name = f"Exp{exp_num:03d}_{stage}_{method_name}_{timestamp}"
        exp_dir = self.base_dir / dir_name
        
        # 创建标准子目录
        subdirs = [
            "models",              # 训练的模型
            "results",             # 结果文件（JSON/CSV）
            "figures",             # 图表
            "reports",             # Markdown报告
            "data",                # 数据备份
            "logs"                 # 日志文件
        ]
        
        for subdir in subdirs:
            (exp_dir / subdir).mkdir(parents=True, exist_ok=True)
        
        # 保存实验元数据
        metadata = {
            "experiment_number": exp_num,
            "stage": stage,
            "method_name": method_name,
            "description": description or "",
            "timestamp": timestamp,
            "created_at": datetime.now().isoformat(),
            "directory": str(exp_dir)
        }
        
        with open(exp_dir / "experiment_metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Created experiment directory: {exp_dir.name}")
        print(f"📊 Experiment Number: {exp_num}")
        print(f"🔬 Stage: {stage}")
        print(f"🧪 Method: {method_name}")
        
        return exp_dir
    
    def save_experiment_summary(
        self,
        exp_dir: Path,
        summary_data: Dict[str, Any]
    ):
        """保存实验摘要"""
        summary_file = exp_dir / "results" / "experiment_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved experiment summary: {summary_file}")
    
    def list_experiments(
        self, 
        stage: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        列出所有实验
        
        Args:
            stage: 筛选特定阶段（可选）
        
        Returns:
            实验列表
        """
        experiments = []
        
        for exp_dir in sorted(self.base_dir.iterdir()):
            if not exp_dir.is_dir() or exp_dir.name.startswith('.'):
                continue
            
            metadata_file = exp_dir / "experiment_metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                if stage is None or metadata['stage'] == stage:
                    experiments.append(metadata)
        
        return experiments
    
    def get_experiment_by_number(self, exp_num: int) -> Optional[Path]:
        """根据实验编号获取实验目录"""
        for exp_dir in self.base_dir.iterdir():
            if not exp_dir.is_dir():
                continue
            
            metadata_file = exp_dir / "experiment_metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                if metadata['experiment_number'] == exp_num:
                    return exp_dir
        
        return None
    
    def compare_experiments(
        self,
        exp_numbers: List[int],
        metric: str = "test_roc_auc"
    ) -> Dict[str, Any]:
        """
        对比多个实验结果
        
        Args:
            exp_numbers: 实验编号列表
            metric: 对比指标
        
        Returns:
            对比结果
        """
        comparison = {
            "metric": metric,
            "experiments": []
        }
        
        for exp_num in exp_numbers:
            exp_dir = self.get_experiment_by_number(exp_num)
            if exp_dir is None:
                continue
            
            # 读取实验元数据
            with open(exp_dir / "experiment_metadata.json", 'r') as f:
                metadata = json.load(f)
            
            # 读取实验结果
            summary_file = exp_dir / "results" / "experiment_summary.json"
            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
                
                comparison["experiments"].append({
                    "exp_number": exp_num,
                    "stage": metadata["stage"],
                    "method": metadata["method_name"],
                    "metric_value": summary.get(metric, None),
                    "timestamp": metadata["timestamp"]
                })
        
        # 按指标排序
        comparison["experiments"].sort(
            key=lambda x: x.get("metric_value", 0) or 0,
            reverse=True
        )
        
        return comparison


class Stage1ExperimentHelper:
    """Stage 1 (1D指纹) 实验辅助类"""
    
    @staticmethod
    def get_standard_config() -> Dict[str, Any]:
        """获取Stage 1标准配置"""
        return {
            "fingerprints": {
                "ECFP4": {"radius": 2, "nBits": 2048},
                "MACCS": {"nBits": 166},
                "RDKit": {"nBits": 2048}
            },
            "models": [
                "RandomForest",
                "XGBoost",
                "LightGBM",
                "SVM",
                "LogisticRegression"
            ],
            "random_state": 42,
            "test_size": 0.15,
            "val_size": 0.15
        }
    
    @staticmethod
    def generate_model_combinations(config: Dict[str, Any]) -> List[tuple]:
        """生成所有模型-指纹组合"""
        combinations = []
        for fp_name in config["fingerprints"].keys():
            for model_name in config["models"]:
                combinations.append((model_name, fp_name))
        return combinations


class Stage2ExperimentHelper:
    """Stage 2 (2D图神经网络) 实验辅助类"""
    
    @staticmethod
    def get_standard_config() -> Dict[str, Any]:
        """获取Stage 2标准配置"""
        return {
            "gnn_models": [
                "GCN",           # Graph Convolutional Network
                "GAT",           # Graph Attention Network
                "AttentiveFP"    # Attentive Fingerprint
            ],
            "hidden_dims": [128, 256],
            "num_layers": [2, 3],
            "dropout": [0.1, 0.2],
            "learning_rate": [0.001, 0.0001],
            "batch_size": 32,
            "epochs": 100,
            "early_stopping_patience": 20
        }


class Stage3ExperimentHelper:
    """Stage 3 (3D构象特征) 实验辅助类"""
    
    @staticmethod
    def get_standard_config() -> Dict[str, Any]:
        """获取Stage 3标准配置"""
        return {
            "3d_models": [
                "SchNet",        # Continuous-filter convolutional NN
                "DimeNet"        # Directional Message Passing NN
            ],
            "conformer_method": "ETKDG",  # 构象生成方法
            "num_conformers": 10,
            "optimize_conformers": True,
            "hidden_dims": [128, 256],
            "num_interactions": [3, 5],
            "cutoff": 5.0,  # Angstrom
            "learning_rate": [0.001, 0.0001],
            "batch_size": 32,
            "epochs": 100
        }


class Stage4ExperimentHelper:
    """Stage 4 (多维度融合) 实验辅助类"""
    
    @staticmethod
    def get_standard_config() -> Dict[str, Any]:
        """获取Stage 4标准配置"""
        return {
            "fusion_strategies": [
                "early_fusion",     # 特征级融合
                "late_fusion",      # 决策级融合
                "attention_fusion"  # 注意力融合
            ],
            "components": {
                "1d_fingerprint": True,
                "2d_graph": True,
                "3d_conformer": True
            },
            "ensemble_methods": [
                "voting",
                "stacking",
                "weighted_average"
            ]
        }


# ============================================================================
# 标准化输出函数
# ============================================================================

def save_training_report(
    exp_dir: Path,
    stage: str,
    method: str,
    results: Dict[str, Any],
    best_config: Dict[str, Any]
):
    """保存标准化训练报告"""
    
    report_file = exp_dir / "reports" / f"TRAINING_REPORT_{stage}.md"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"# {stage} Training Report\n\n")
        f.write(f"## Experiment Information\n\n")
        f.write(f"- **Method**: {method}\n")
        f.write(f"- **Stage**: {stage}\n")
        f.write(f"- **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"## Best Configuration\n\n")
        f.write("```json\n")
        f.write(json.dumps(best_config, indent=2, ensure_ascii=False))
        f.write("\n```\n\n")
        
        f.write(f"## Performance Metrics\n\n")
        f.write(f"| Metric | Train | Validation | Test |\n")
        f.write(f"|--------|-------|------------|------|\n")
        
        metrics = ['roc_auc', 'accuracy', 'precision', 'recall', 'f1']
        for metric in metrics:
            train_val = results.get(f'train_{metric}', 'N/A')
            val_val = results.get(f'val_{metric}', 'N/A')
            test_val = results.get(f'test_{metric}', 'N/A')
            # 安全格式化：处理字符串和数值
            def safe_format(val):
                if isinstance(val, (int, float)):
                    return f"{val:.4f}"
                return str(val)
            
            f.write(f"| {metric.upper()} | {safe_format(train_val)} | {safe_format(val_val)} | {safe_format(test_val)} |\n")
        
        f.write(f"\n## Summary\n\n")
        f.write(f"Best model achieved **{results.get('test_roc_auc', 0):.4f}** ROC-AUC on test set.\n")
    
    print(f"✅ Saved training report: {report_file}")


def save_comparison_report(
    exp_dir: Path,
    stage: str,
    all_results: List[Dict[str, Any]]
):
    """保存对比分析报告"""
    
    report_file = exp_dir / "reports" / f"COMPARISON_{stage}.md"
    
    # 按test_roc_auc排序
    sorted_results = sorted(
        all_results,
        key=lambda x: x.get('test_roc_auc', 0),
        reverse=True
    )
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"# {stage} Model Comparison\n\n")
        f.write(f"Total models compared: {len(all_results)}\n\n")
        
        f.write("## Top 5 Models\n\n")
        f.write("| Rank | Model | Configuration | Test ROC-AUC |\n")
        f.write("|------|-------|---------------|-------------|\n")
        
        for i, result in enumerate(sorted_results[:5], 1):
            model_name = result.get('model_name', 'Unknown')
            config_str = str(result.get('config', {}))[:50] + "..."
            roc_auc = result.get('test_roc_auc', 0)
            f.write(f"| {i} | {model_name} | {config_str} | {roc_auc:.4f} |\n")
        
        f.write("\n## All Results\n\n")
        f.write("| Model | Train AUC | Val AUC | Test AUC |\n")
        f.write("|-------|-----------|---------|----------|\n")
        
        for result in sorted_results:
            model_name = result.get('model_name', 'Unknown')
            train_auc = result.get('train_roc_auc', 0)
            val_auc = result.get('val_roc_auc', 0)
            test_auc = result.get('test_roc_auc', 0)
            f.write(f"| {model_name} | {train_auc:.4f} | {val_auc:.4f} | {test_auc:.4f} |\n")
    
    print(f"✅ Saved comparison report: {report_file}")


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    # 创建管理器
    manager = UnifiedExperimentManager()
    
    # Stage 1 示例
    print("\n=== Stage 1 Example ===")
    exp_dir = manager.create_experiment_directory(
        stage="Stage1_1D",
        method_name="MultiFingerprint",
        description="Comparison of ECFP4, MACCS, and RDKit fingerprints"
    )
    
    config = Stage1ExperimentHelper.get_standard_config()
    print(f"Standard config: {config}")
    
    # 列出所有实验
    print("\n=== All Experiments ===")
    experiments = manager.list_experiments()
    for exp in experiments:
        print(f"Exp {exp['experiment_number']}: {exp['stage']} - {exp['method_name']}")
