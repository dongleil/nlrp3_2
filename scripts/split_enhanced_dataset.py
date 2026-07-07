#!/usr/bin/env python3
"""
增强数据集分析与分层骨架划分
=====================================
修复版 - 确保测试集包含活性和非活性分子

关键改进:
1. ✅ 分层骨架划分（按标签比例分配骨架）
2. ✅ 确保每个集合的标签分布相似
3. ✅ 避免测试集只有一个类别

Author: Research Team
Date: 2025-01-XX
Version: 2.1 - Stratified Scaffold Split
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import json
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold


# ============================================================================
# 骨架提取
# ============================================================================

class MurckoScaffoldAnalyzer:
    """Murcko Generic Scaffold分析器"""

    def __init__(self):
        self.scaffold_type = "Murcko Generic"

    def get_scaffold(self, smiles: str) -> Optional[str]:
        """提取Murcko Generic骨架"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if scaffold is None:
                return None

            generic_scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
            return Chem.MolToSmiles(generic_scaffold) if generic_scaffold else None

        except Exception as e:
            return None

    def extract_scaffolds(self, df: pd.DataFrame, smiles_col: str = 'smiles_standardized') -> Dict[str, str]:
        """批量提取骨架"""
        scaffolds = {}
        valid_count = 0

        print(f"   提取 {self.scaffold_type} 骨架...")

        for idx, row in df.iterrows():
            smiles = row[smiles_col]
            scaffold = self.get_scaffold(smiles)
            if scaffold:
                scaffolds[smiles] = scaffold
                valid_count += 1

        print(f"   有效骨架: {valid_count}/{len(df)}")
        return scaffolds


# ============================================================================
# 数据集质量评估（简化版）
# ============================================================================

def evaluate_dataset_quality(df: pd.DataFrame) -> Dict:
    """评估数据集质量"""

    print("\n" + "=" * 80)
    print("📊 数据集质量评估")
    print("=" * 80)

    evaluation = {}

    # 1. 基本统计
    print("\n[1/3] 基本统计")
    print("-" * 80)
    total_count = len(df)
    active_count = (df['label'] == 1).sum()
    inactive_count = (df['label'] == 0).sum()
    ratio = inactive_count / active_count if active_count > 0 else 0

    print(f"总样本数: {total_count}")
    print(f"活性分子: {active_count} ({active_count / total_count * 100:.1f}%)")
    print(f"非活性分子: {inactive_count} ({inactive_count / total_count * 100:.1f}%)")
    print(f"活性:非活性比例: 1:{ratio:.2f}")

    evaluation['total_count'] = int(total_count)
    evaluation['active_count'] = int(active_count)
    evaluation['inactive_count'] = int(inactive_count)
    evaluation['ratio'] = float(ratio)

    # 2. 骨架多样性
    print("\n[2/3] 骨架多样性")
    print("-" * 80)
    analyzer = MurckoScaffoldAnalyzer()
    scaffolds = analyzer.extract_scaffolds(df)
    unique_scaffolds = len(set(scaffolds.values()))

    diversity_ratio = unique_scaffolds / total_count
    print(f"唯一骨架数: {unique_scaffolds}")
    print(f"分子/骨架比: {total_count / unique_scaffolds:.2f}")
    print(f"骨架多样性: {diversity_ratio:.2%}")

    evaluation['unique_scaffolds'] = int(unique_scaffolds)
    evaluation['diversity_ratio'] = float(diversity_ratio)

    # 3. 综合评分
    print("\n[3/3] 综合评价")
    print("-" * 80)

    if 2.5 <= ratio <= 3.5 and diversity_ratio >= 0.3:
        overall_rating = "✅ 优秀 - 数据集质量很好，适合用于训练"
    elif 2.0 <= ratio <= 4.0 and diversity_ratio >= 0.2:
        overall_rating = "✅ 良好 - 数据集质量不错"
    else:
        overall_rating = "⚠️  可接受 - 有改进空间"

    print(f"总体评价: {overall_rating}")
    evaluation['overall_rating'] = overall_rating

    print("=" * 80)

    return evaluation


# ============================================================================
# 分层骨架划分（核心修复）
# ============================================================================

def stratified_scaffold_split(
        df: pd.DataFrame,
        test_size: float = 0.1,
        val_size: float = 0.1,
        random_state: int = 42,
        max_scaffold_size: int = 20,
        smiles_col: str = 'smiles_standardized',
        label_col: str = 'label'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    分层骨架划分 - 确保每个集合的标签分布相似

    关键改进:
    1. 按标签分组骨架
    2. 分别为活性和非活性骨架分配到训练/验证/测试集
    3. 确保每个集合都包含活性和非活性分子
    """

    print("\n" + "=" * 80)
    print("🔬 分层Murcko Generic骨架划分 (8:1:1)")
    print("=" * 80)

    analyzer = MurckoScaffoldAnalyzer()

    # 1. 提取骨架
    print("\n[1/6] 提取骨架并按标签分组...")
    scaffolds_dict = defaultdict(list)

    for idx, row in df.iterrows():
        scaffold = analyzer.get_scaffold(row[smiles_col])
        if scaffold:
            scaffolds_dict[scaffold].append(idx)

    print(f"总分子数: {len(df)}")
    print(f"唯一骨架数: {len(scaffolds_dict)}")

    # 2. 按骨架计算主要标签
    print("\n[2/6] 分析骨架标签分布...")
    scaffold_labels = {}
    active_scaffolds = []
    inactive_scaffolds = []

    for scaffold, indices in scaffolds_dict.items():
        # 统计该骨架下的标签分布
        labels = df.loc[indices, label_col].values
        active_count = (labels == 1).sum()
        inactive_count = (labels == 0).sum()

        # 按多数标签分类骨架
        if active_count > inactive_count:
            scaffold_labels[scaffold] = 'active'
            active_scaffolds.append((scaffold, indices))
        else:
            scaffold_labels[scaffold] = 'inactive'
            inactive_scaffolds.append((scaffold, indices))

    print(f"活性骨架数: {len(active_scaffolds)}")
    print(f"非活性骨架数: {len(inactive_scaffolds)}")

    # 3. 处理大骨架
    print(f"\n[3/6] 处理大骨架 (>{max_scaffold_size}个分子)...")

    def split_large_scaffolds(scaffold_list):
        """拆分大骨架"""
        result_groups = []
        large_count = 0

        for scaffold, indices in scaffold_list:
            if len(indices) > max_scaffold_size:
                large_count += 1
                # 随机打乱
                np.random.seed(random_state)
                shuffled_indices = list(indices)
                np.random.shuffle(shuffled_indices)

                # 分成小组
                group_size = max(10, min(20, len(indices) // 3))
                num_groups = max(2, len(indices) // group_size)

                for i in range(num_groups):
                    start_idx = i * group_size
                    end_idx = start_idx + group_size if i < num_groups - 1 else len(indices)
                    chunk = shuffled_indices[start_idx:end_idx]
                    if chunk:
                        result_groups.append(chunk)
            else:
                result_groups.append(indices)

        return result_groups, large_count

    active_groups, active_large = split_large_scaffolds(active_scaffolds)
    inactive_groups, inactive_large = split_large_scaffolds(inactive_scaffolds)

    print(f"活性组数: {len(active_groups)} (其中{active_large}个大骨架被拆分)")
    print(f"非活性组数: {len(inactive_groups)} (其中{inactive_large}个大骨架被拆分)")

    # 4. 按组大小排序
    print("\n[4/6] 排序并分配...")
    active_groups.sort(key=len, reverse=True)
    inactive_groups.sort(key=len, reverse=True)

    # 计算目标数量
    total_active = sum(len(g) for g in active_groups)
    total_inactive = sum(len(g) for g in inactive_groups)

    active_train_target = int(total_active * (1 - test_size - val_size))
    active_val_target = int(total_active * val_size)
    active_test_target = int(total_active * test_size)

    inactive_train_target = int(total_inactive * (1 - test_size - val_size))
    inactive_val_target = int(total_inactive * val_size)
    inactive_test_target = int(total_inactive * test_size)

    print(f"\n活性分子目标分配:")
    print(f"  训练: {active_train_target}, 验证: {active_val_target}, 测试: {active_test_target}")
    print(f"非活性分子目标分配:")
    print(f"  训练: {inactive_train_target}, 验证: {inactive_val_target}, 测试: {inactive_test_target}")

    # 5. 分配活性和非活性组
    def allocate_groups(groups, train_target, val_target, test_target):
        """分配组到训练/验证/测试集"""
        train_indices = []
        val_indices = []
        test_indices = []

        train_count = 0
        val_count = 0
        test_count = 0

        for group in groups:
            if train_count < train_target:
                train_indices.extend(group)
                train_count += len(group)
            elif val_count < val_target:
                val_indices.extend(group)
                val_count += len(group)
            else:
                test_indices.extend(group)
                test_count += len(group)

        return train_indices, val_indices, test_indices

    active_train, active_val, active_test = allocate_groups(
        active_groups, active_train_target, active_val_target, active_test_target
    )

    inactive_train, inactive_val, inactive_test = allocate_groups(
        inactive_groups, inactive_train_target, inactive_val_target, inactive_test_target
    )

    # 6. 合并并创建最终数据集
    print("\n[5/6] 合并活性和非活性分子...")

    train_indices = active_train + inactive_train
    val_indices = active_val + inactive_val
    test_indices = active_test + inactive_test

    # 打乱
    np.random.seed(random_state)
    np.random.shuffle(train_indices)
    np.random.shuffle(val_indices)
    np.random.shuffle(test_indices)

    train_df = df.iloc[train_indices].reset_index(drop=True)
    val_df = df.iloc[val_indices].reset_index(drop=True)
    test_df = df.iloc[test_indices].reset_index(drop=True)

    # 7. 验证结果
    print("\n[6/6] 验证划分结果...")

    print(f"\n✅ 划分完成:")
    print(f"   训练集: {len(train_df)} ({len(train_df) / len(df) * 100:.1f}%)")
    print(f"   验证集: {len(val_df)} ({len(val_df) / len(df) * 100:.1f}%)")
    print(f"   测试集: {len(test_df)} ({len(test_df) / len(df) * 100:.1f}%)")

    # 检查标签分布
    print(f"\n📊 标签分布验证:")
    for name, split_df in [('训练集', train_df), ('验证集', val_df), ('测试集', test_df)]:
        active = (split_df[label_col] == 1).sum()
        inactive = (split_df[label_col] == 0).sum()
        print(f"   {name}: 活性 {active} ({active / len(split_df) * 100:.1f}%), "
              f"非活性 {inactive} ({inactive / len(split_df) * 100:.1f}%)")

    # 验证骨架不重叠
    print(f"\n🔍 验证骨架不重叠...")
    train_scaffolds = set(analyzer.get_scaffold(s) for s in train_df[smiles_col]
                          if analyzer.get_scaffold(s))
    val_scaffolds = set(analyzer.get_scaffold(s) for s in val_df[smiles_col]
                        if analyzer.get_scaffold(s))
    test_scaffolds = set(analyzer.get_scaffold(s) for s in test_df[smiles_col]
                         if analyzer.get_scaffold(s))

    train_test_overlap = train_scaffolds & test_scaffolds
    train_val_overlap = train_scaffolds & val_scaffolds
    val_test_overlap = val_scaffolds & test_scaffolds

    overlap_rate = len(train_test_overlap) / len(test_scaffolds) * 100 if test_scaffolds else 0

    print(f"   训练集骨架: {len(train_scaffolds)}")
    print(f"   验证集骨架: {len(val_scaffolds)}")
    print(f"   测试集骨架: {len(test_scaffolds)}")
    print(f"   训练-测试重叠: {len(train_test_overlap)} ({overlap_rate:.2f}%)")
    print(f"   训练-验证重叠: {len(train_val_overlap)}")
    print(f"   验证-测试重叠: {len(val_test_overlap)}")

    # 评价划分质量
    print(f"\n🎯 划分质量评价:")
    if overlap_rate < 5:
        quality = "✅ 优秀 - 骨架重叠率<5%"
    elif overlap_rate < 15:
        quality = "✅ 良好 - 骨架重叠率<15%"
    elif overlap_rate < 30:
        quality = "⚠️  可接受 - 骨架重叠率<30%"
    else:
        quality = "❌ 需要改进 - 骨架重叠率>30%"

    print(f"   {quality}")

    if len(train_test_overlap) == 0:
        print("   🎉 完美！训练集和测试集骨架完全不重叠")

    # 检查测试集标签
    test_active = (test_df[label_col] == 1).sum()
    test_inactive = (test_df[label_col] == 0).sum()

    if test_active == 0 or test_inactive == 0:
        print(f"\n   ⚠️  警告: 测试集只有一个类别!")
        print(f"      活性: {test_active}, 非活性: {test_inactive}")
        print(f"      这会导致ROC-AUC计算失败!")
    else:
        print(f"\n   ✅ 测试集包含两个类别，可以正常训练")

    print("=" * 80)

    return train_df, val_df, test_df


# ============================================================================
# 可视化
# ============================================================================

def plot_split_visualization(train_df, val_df, test_df, save_dir: Path):
    """绘制划分结果可视化"""

    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 左图：数据集大小
        ax1 = axes[0]
        datasets = ['训练集', '验证集', '测试集']
        sizes = [len(train_df), len(val_df), len(test_df)]
        colors = ['steelblue', 'coral', 'lightgreen']
        bars = ax1.bar(datasets, sizes, color=colors)
        ax1.set_ylabel('样本数', fontsize=12)
        ax1.set_title('数据集划分 (8:1:1)', fontsize=13, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)

        for bar, size in zip(bars, sizes):
            height = bar.get_height()
            total = sum(sizes)
            ax1.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{size}\n({size / total * 100:.1f}%)',
                     ha='center', va='bottom', fontsize=10)

        # 右图：标签分布
        ax2 = axes[1]
        train_active = (train_df['label'] == 1).sum()
        val_active = (val_df['label'] == 1).sum()
        test_active = (test_df['label'] == 1).sum()

        x = np.arange(3)
        width = 0.35

        active_bars = ax2.bar(x - width / 2, [train_active, val_active, test_active],
                              width, label='活性', color='#FF6B6B')
        inactive_bars = ax2.bar(x + width / 2,
                                [len(train_df) - train_active,
                                 len(val_df) - val_active,
                                 len(test_df) - test_active],
                                width, label='非活性', color='#4ECDC4')

        ax2.set_ylabel('样本数', fontsize=12)
        ax2.set_title('标签分布', fontsize=13, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(datasets)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        viz_path = save_dir / "split_visualization.png"
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 可视化已保存: {viz_path}")

    except Exception as e:
        print(f"⚠️  可视化生成失败: {e}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""

    print("\n" + "=" * 80)
    print("🔬 增强数据集分层骨架划分工具")
    print("=" * 80)
    print("\n改进:")
    print("  ✅ 分层骨架划分 - 确保每个集合标签分布相似")
    print("  ✅ 避免测试集只有一个类别")
    print("  ✅ 支持大骨架自动拆分")

    # 1. 查找数据文件
    print("\n" + "=" * 80)
    print("[步骤 1/4] 查找增强数据集")
    print("=" * 80)

    script_dir = Path(__file__).parent
    possible_paths = [
        script_dir / "data/processed/enhanced_dataset_with_decoys.csv",
        script_dir / "../../data/processed/enhanced_dataset_with_decoys.csv",
        Path("data/processed/enhanced_dataset_with_decoys.csv"),
        Path("D:/dll/NLRP3_2/data/processed/enhanced_dataset_with_decoys.csv")
    ]

    enhanced_path = None
    for path in possible_paths:
        abs_path = path.resolve()
        print(f"   尝试: {abs_path}")
        if abs_path.exists():
            enhanced_path = abs_path
            print(f"   ✅ 找到文件!")
            break

    if enhanced_path is None:
        print("\n❌ 错误: 找不到增强数据集文件!")
        sys.exit(1)

    # 2. 加载数据
    print("\n" + "=" * 80)
    print("[步骤 2/4] 加载数据")
    print("=" * 80)

    df = pd.read_csv(enhanced_path)
    print(f"✅ 成功加载 {len(df)} 条数据")

    # 检测列名
    if 'smiles_standardized' not in df.columns:
        print("❌ 错误: 找不到 'smiles_standardized' 列")
        sys.exit(1)

    if 'label' not in df.columns:
        print("❌ 错误: 找不到 'label' 列")
        sys.exit(1)

    # 3. 评估数据集质量
    print("\n" + "=" * 80)
    print("[步骤 3/4] 数据集质量评估")
    print("=" * 80)

    evaluation = evaluate_dataset_quality(df)

    # 4. 执行分层骨架划分
    print("\n" + "=" * 80)
    print("[步骤 4/4] 执行分层骨架划分")
    print("=" * 80)

    train_df, val_df, test_df = stratified_scaffold_split(
        df,
        test_size=0.1,
        val_size=0.1,
        random_state=42,
        max_scaffold_size=20
    )

    # 5. 保存结果
    print("\n" + "=" * 80)
    print("💾 保存结果")
    print("=" * 80)

    output_dir = enhanced_path.parent / "scaffold_split"
    output_dir.mkdir(exist_ok=True)

    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"✅ 数据集已保存到: {output_dir}")
    print(f"   - 训练集: train.csv ({len(train_df)} 样本)")
    print(f"   - 验证集: val.csv ({len(val_df)} 样本)")
    print(f"   - 测试集: test.csv ({len(test_df)} 样本)")

    # 6. 保存报告（修复JSON序列化）
    def convert_to_native(obj):
        """转换numpy类型"""
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        else:
            return obj

    report_path = output_dir / "quality_report.json"
    evaluation_report = {
        'dataset_info': {
            'total_samples': int(len(df)),
            'train_samples': int(len(train_df)),
            'val_samples': int(len(val_df)),
            'test_samples': int(len(test_df))
        },
        'quality_evaluation': convert_to_native(evaluation),
        'scaffold_split_method': 'Stratified Murcko Generic Scaffold Split',
        'split_ratio': '8:1:1',
        'max_scaffold_size': 20,
        'stratified': True
    }

    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(evaluation_report, f, indent=2, ensure_ascii=False)

    print(f"✅ 评估报告已保存: {report_path}")

    # 7. 生成可视化
    print("\n" + "=" * 80)
    print("📊 生成可视化")
    print("=" * 80)

    plot_split_visualization(train_df, val_df, test_df, output_dir)

    # 8. 最终总结
    print("\n" + "=" * 80)
    print("🎉 分层骨架划分完成!")
    print("=" * 80)

    print(f"\n📊 关键指标:")
    print(f"   总体评价: {evaluation.get('overall_rating', 'N/A')}")
    print(f"   活性:非活性比例: 1:{evaluation.get('ratio', 0):.2f}")

    print(f"\n📁 输出文件:")
    print(f"   {output_dir}/")
    print(f"   ├── train.csv")
    print(f"   ├── val.csv")
    print(f"   ├── test.csv")
    print(f"   ├── quality_report.json")
    print(f"   └── split_visualization.png")

    print(f"\n💡 下一步:")
    print(f"   运行训练脚本，它会自动使用这些数据:")
    print(f"   python stage1_1d_fingerprint_fixed.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ 用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)