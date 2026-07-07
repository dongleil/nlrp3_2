#!/usr/bin/env python3
"""
诊断训练使用的数据集
检查是否存在数据泄露
"""

import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict


def get_scaffold(smiles: str):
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
    except:
        return None


def analyze_dataset(train_path: str, val_path: str, test_path: str):
    """分析数据集并检查泄露"""

    print("\n" + "=" * 80)
    print("🔍 数据集泄露诊断")
    print("=" * 80)

    # 1. 检查文件是否存在
    print(f"\n📁 检查文件:")
    print(f"   训练集: {train_path} - {'✅ 存在' if Path(train_path).exists() else '❌ 不存在'}")
    print(f"   验证集: {val_path} - {'✅ 存在' if Path(val_path).exists() else '❌ 不存在'}")
    print(f"   测试集: {test_path} - {'✅ 存在' if Path(test_path).exists() else '❌ 不存在'}")

    if not all([Path(p).exists() for p in [train_path, val_path, test_path]]):
        print("\n❌ 文件不完整，无法继续分析")
        return

    # 2. 加载数据
    print(f"\n📊 加载数据...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    print(f"   训练集: {len(train_df)} 样本")
    print(f"   验证集: {len(val_df)} 样本")
    print(f"   测试集: {len(test_df)} 样本")

    # 3. 检测SMILES列
    smiles_col = None
    for col in ['smiles_standardized', 'smiles', 'SMILES']:
        if col in train_df.columns:
            smiles_col = col
            break

    if smiles_col is None:
        print(f"\n❌ 找不到SMILES列。可用列: {train_df.columns.tolist()}")
        return

    print(f"   SMILES列: '{smiles_col}'")

    # 4. 检查标签分布
    label_col = None
    for col in ['label', 'Label', 'activity']:
        if col in train_df.columns:
            label_col = col
            break

    if label_col:
        print(f"\n📊 标签分布:")
        for name, df in [('训练集', train_df), ('验证集', val_df), ('测试集', test_df)]:
            label_counts = df[label_col].value_counts().sort_index()
            print(f"   {name}:")
            for label, count in label_counts.items():
                print(f"      Class {label}: {count} ({count / len(df) * 100:.1f}%)")

    # 5. 提取骨架
    print(f"\n🔬 提取骨架...")

    train_scaffolds = {}
    for smiles in train_df[smiles_col]:
        scaffold = get_scaffold(smiles)
        if scaffold:
            train_scaffolds[smiles] = scaffold

    val_scaffolds = {}
    for smiles in val_df[smiles_col]:
        scaffold = get_scaffold(smiles)
        if scaffold:
            val_scaffolds[smiles] = scaffold

    test_scaffolds = {}
    for smiles in test_df[smiles_col]:
        scaffold = get_scaffold(smiles)
        if scaffold:
            test_scaffolds[smiles] = scaffold

    train_scaffold_set = set(train_scaffolds.values())
    val_scaffold_set = set(val_scaffolds.values())
    test_scaffold_set = set(test_scaffolds.values())

    print(f"   训练集唯一骨架: {len(train_scaffold_set)}")
    print(f"   验证集唯一骨架: {len(val_scaffold_set)}")
    print(f"   测试集唯一骨架: {len(test_scaffold_set)}")

    # 6. 检查骨架重叠
    print(f"\n🚨 骨架重叠分析:")

    train_test_overlap = train_scaffold_set & test_scaffold_set
    train_val_overlap = train_scaffold_set & val_scaffold_set
    val_test_overlap = val_scaffold_set & test_scaffold_set

    train_test_ratio = len(train_test_overlap) / len(test_scaffold_set) * 100 if test_scaffold_set else 0
    train_val_ratio = len(train_val_overlap) / len(val_scaffold_set) * 100 if val_scaffold_set else 0
    val_test_ratio = len(val_test_overlap) / len(test_scaffold_set) * 100 if test_scaffold_set else 0

    print(f"   训练-测试骨架重叠: {len(train_test_overlap)} / {len(test_scaffold_set)} ({train_test_ratio:.1f}%)")
    print(f"   训练-验证骨架重叠: {len(train_val_overlap)} / {len(val_scaffold_set)} ({train_val_ratio:.1f}%)")
    print(f"   验证-测试骨架重叠: {len(val_test_overlap)} / {len(test_scaffold_set)} ({val_test_ratio:.1f}%)")

    # 7. 评估泄露风险
    print(f"\n⚠️  泄露风险评估:")

    if train_test_ratio > 70:
        print(f"   🚨🚨🚨 严重泄露! 训练-测试骨架重叠率 {train_test_ratio:.1f}%")
        print(f"         模型性能被严重高估，必须使用Scaffold Split!")
    elif train_test_ratio > 50:
        print(f"   ⚠️⚠️  高风险! 训练-测试骨架重叠率 {train_test_ratio:.1f}%")
        print(f"         强烈建议使用Scaffold Split")
    elif train_test_ratio > 30:
        print(f"   ⚠️  中等风险，训练-测试骨架重叠率 {train_test_ratio:.1f}%")
    elif train_test_ratio > 5:
        print(f"   ⚠️  轻度重叠，训练-测试骨架重叠率 {train_test_ratio:.1f}%")
    else:
        print(f"   ✅ 低风险，训练-测试骨架重叠率 {train_test_ratio:.1f}%")
        if train_test_ratio == 0:
            print(f"      🎉 完美！训练集和测试集骨架完全不重叠")

    # 8. 分子级别泄露
    print(f"\n🔍 分子级别泄露统计:")

    test_seen_count = sum(1 for scaffold in test_scaffolds.values()
                          if scaffold in train_scaffold_set)
    test_seen_ratio = test_seen_count / len(test_df) * 100 if len(test_df) > 0 else 0

    print(f"   测试集中见过骨架的分子: {test_seen_count} / {len(test_df)} ({test_seen_ratio:.1f}%)")

    if test_seen_ratio > 70:
        print(f"   🚨 超过70%的测试分子使用了训练集见过的骨架！")
        print(f"      这就是为什么模型表现如此完美的原因")

    # 9. 总结
    print(f"\n" + "=" * 80)
    print(f"📋 诊断总结")
    print(f"=" * 80)

    if train_test_ratio < 5:
        print(f"✅ 数据集划分质量良好，使用了正确的Scaffold Split")
        print(f"   - 骨架重叠率: {train_test_ratio:.1f}%")
        print(f"   - 这个数据集可以用于训练")
    else:
        print(f"❌ 数据集存在严重泄露问题!")
        print(f"   - 骨架重叠率: {train_test_ratio:.1f}%")
        print(f"   - 测试集见过骨架的分子: {test_seen_ratio:.1f}%")
        print(f"\n💡 解决方案:")
        print(f"   1. 使用 data/processed/scaffold_split/ 下的数据")
        print(f"   2. 如果没有，运行: python scripts/split_enhanced_dataset.py")
        print(f"   3. 然后重新训练模型")

    print(f"=" * 80)


def main():
    """主函数"""

    print("\n" + "=" * 80)
    print("🔬 训练数据集泄露诊断工具")
    print("=" * 80)

    # 检查两组数据
    datasets = [
        {
            'name': 'Scaffold Split数据（推荐）',
            'train': 'data/processed/scaffold_split/train.csv',
            'val': 'data/processed/scaffold_split/val.csv',
            'test': 'data/processed/scaffold_split/test.csv'
        },
        {
            'name': '普通划分数据（可能有泄露）',
            'train': 'data/processed/train.csv',
            'val': 'data/processed/val.csv',
            'test': 'data/processed/test.csv'
        }
    ]

    for idx, dataset in enumerate(datasets, 1):
        print(f"\n{'=' * 80}")
        print(f"[{idx}/2] 分析: {dataset['name']}")
        print(f"{'=' * 80}")

        analyze_dataset(
            dataset['train'],
            dataset['val'],
            dataset['test']
        )

    print(f"\n" + "=" * 80)
    print(f"✅ 诊断完成")
    print(f"=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback

        traceback.print_exc()