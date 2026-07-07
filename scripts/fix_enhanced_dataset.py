#!/usr/bin/env python3
"""
快速修复脚本：填充增强数据集中的缺失列
"""

import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski

print("=" * 80)
print("🔧 修复增强数据集 - 填充缺失列")
print("=" * 80)

# 1. 加载数据
input_path = Path("data/processed/enhanced_dataset_with_decoys.csv")
output_path = Path("data/processed/enhanced_dataset_with_decoys_fixed.csv")

print(f"\n📂 加载数据: {input_path}")

try:
    # 尝试不同的读取方法
    df = pd.read_csv(input_path, low_memory=False)
    print(f"✅ 成功加载: {len(df)} 行")
except Exception as e:
    print(f"❌ 加载失败: {e}")
    print("\n尝试使用Python引擎...")
    try:
        df = pd.read_csv(input_path, engine='python', on_bad_lines='skip')
        print(f"✅ 成功加载: {len(df)} 行")
    except Exception as e2:
        print(f"❌ 仍然失败: {e2}")
        exit(1)

print(f"\n📋 原始数据信息:")
print(f"   行数: {len(df)}")
print(f"   列数: {len(df.columns)}")
print(f"   列名: {list(df.columns)[:10]}...")  # 只显示前10个

# 2. 识别SMILES列
smiles_col = None
for col in ['smiles_standardized', 'smiles', 'SMILES']:
    if col in df.columns:
        smiles_col = col
        break

if not smiles_col:
    print(f"❌ 找不到SMILES列")
    exit(1)

print(f"\n🔍 SMILES列: {smiles_col}")
print(f"   非空: {df[smiles_col].notna().sum()}")
print(f"   空值: {df[smiles_col].isna().sum()}")

# 3. 检查标签分布
if 'label' in df.columns:
    print(f"\n📊 标签分布:")
    print(df['label'].value_counts().to_string())
else:
    print(f"⚠️  没有label列")

# 4. 计算缺失的分子性质
print(f"\n🔬 计算分子性质...")


def calculate_properties(smiles: str) -> dict:
    """计算分子性质"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}

        return {
            'mw': Descriptors.MolWt(mol),
            'logp': Crippen.MolLogP(mol),
            'tpsa': Descriptors.TPSA(mol),
            'n_hba': Lipinski.NumHAcceptors(mol),
            'n_hbd': Lipinski.NumHDonors(mol),
            'n_rotatable_bonds': Lipinski.NumRotatableBonds(mol),
            'n_rings': Lipinski.RingCount(mol),
            'n_heavy_atoms': Lipinski.HeavyAtomCount(mol)
        }
    except:
        return {}


# 识别需要填充的行（性质列为空）
property_cols = ['mw', 'logp', 'tpsa', 'n_hba', 'n_hbd']
needs_fill_mask = pd.Series([False] * len(df))

for col in property_cols:
    if col in df.columns:
        needs_fill_mask |= df[col].isna()

needs_fill_count = needs_fill_mask.sum()
print(f"   需要计算性质的行数: {needs_fill_count}")

if needs_fill_count > 0:
    print(f"   开始计算...")

    for idx in df[needs_fill_mask].index:
        if idx % 100 == 0:
            print(f"   进度: {idx}/{needs_fill_count}", end='\r')

        smiles = df.at[idx, smiles_col]
        if pd.notna(smiles):
            props = calculate_properties(smiles)
            for prop_name, prop_value in props.items():
                if prop_name in df.columns:
                    df.at[idx, prop_name] = prop_value

    print(f"\n   ✅ 性质计算完成")

# 5. 填充其他缺失列
print(f"\n🔧 填充其他缺失列...")

# ChEMBL ID - 对诱饵生成唯一ID
if df.columns[0] == 'chembl_id' or 'chembl_id' in df.columns:
    chembl_col = 'chembl_id'
elif df.columns[0] == 'ID' or 'ID' in df.columns:
    chembl_col = 'ID'
else:
    chembl_col = df.columns[0]  # 第一列通常是ID

if chembl_col in df.columns:
    null_ids = df[chembl_col].isna()
    if null_ids.sum() > 0:
        print(f"   填充 {null_ids.sum()} 个缺失的ID...")
        for idx in df[null_ids].index:
            df.at[idx, chembl_col] = f"DECOY_{idx:06d}"

# 来源信息
source_cols = ['source', 'data_source', 'target']
for col in source_cols:
    if col in df.columns:
        df[col] = df[col].fillna('DUD-E_Decoy')

# 6. 保存修复后的数据
print(f"\n💾 保存修复后的数据...")
df.to_csv(output_path, index=False)
print(f"   ✅ 已保存到: {output_path}")

# 7. 验证
print(f"\n🔍 验证修复结果...")
df_verify = pd.read_csv(output_path)
print(f"   读取回来: {len(df_verify)} 行")

if len(df_verify) == len(df):
    print(f"   ✅ 行数一致")
else:
    print(f"   ⚠️  行数不一致: 保存前{len(df)}, 读取{len(df_verify)}")

# 检查关键列
if smiles_col in df_verify.columns:
    print(f"   SMILES非空: {df_verify[smiles_col].notna().sum()}")

if 'label' in df_verify.columns:
    print(f"   标签分布:")
    print(f"      {df_verify['label'].value_counts().to_string()}")

# 8. 现在运行骨架划分
print(f"\n{'=' * 80}")
print(f"🎉 修复完成！")
print(f"{'=' * 80}")
print(f"\n下一步:")
print(f"1. 检查修复后的文件:")
print(f"   {output_path}")
print(f"\n2. 使用修复后的文件运行骨架划分:")
print(f"   python scaffold_split_enhanced_dataset.py \\")
print(f"       --enhanced-data {output_path} \\")
print(f"       --original-split-dir data/processed/scaffold_split \\")
print(f"       --output-dir data/processed/enhanced_scaffold_split")
print(f"{'=' * 80}")