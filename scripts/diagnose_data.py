# 创建一个诊断脚本 scripts/diagnose_data.py
import pandas as pd
from pathlib import Path


def diagnose_csv(file_path):
    """诊断CSV文件"""
    print(f"\n{'=' * 80}")
    print(f"🔍 Diagnosing: {file_path}")
    print(f"{'=' * 80}")

    path = Path(file_path)

    if not path.exists():
        print(f"❌ File not found: {file_path}")
        return

    # 尝试不同编码读取
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'iso-8859-1']
    df = None

    for encoding in encodings:
        try:
            df = pd.read_csv(path, encoding=encoding)
            print(f"✅ Successfully read with encoding: {encoding}")
            break
        except Exception as e:
            print(f"❌ Failed with {encoding}: {str(e)[:50]}")

    if df is None:
        print("❌ Cannot read file with any encoding")
        return

    # 基本信息
    print(f"\n📊 Basic Info:")
    print(f"   Rows: {len(df)}")
    print(f"   Columns: {len(df.columns)}")

    # 列信息
    print(f"\n📋 Column Details:")
    for i, col in enumerate(df.columns, 1):
        dtype = df[col].dtype
        null_count = df[col].isnull().sum()
        null_pct = null_count / len(df) * 100

        print(f"   {i:2d}. '{col}'")
        print(f"       Type: {dtype}")
        print(f"       Nulls: {null_count} ({null_pct:.1f}%)")

        if dtype == 'object':
            sample = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else None
            if sample:
                print(f"       Sample: {str(sample)[:50]}...")

    # 查找可能的SMILES列
    print(f"\n🔍 Searching for SMILES column:")
    smiles_keywords = ['smiles', 'mol', 'molecule', 'structure']
    possible_smiles = []

    for col in df.columns:
        col_lower = col.lower()
        for keyword in smiles_keywords:
            if keyword in col_lower:
                possible_smiles.append(col)
                print(f"   ✓ Possible match: '{col}'")

                # 显示样本
                sample = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else None
                if sample:
                    print(f"     Sample: {sample}")
                break

    if not possible_smiles:
        print("   ❌ No obvious SMILES column found")

    # 查找可能的标签列
    print(f"\n🔍 Searching for label column:")
    label_keywords = ['label', 'activity', 'target', 'class', 'y']
    possible_labels = []

    for col in df.columns:
        col_lower = col.lower()
        for keyword in label_keywords:
            if keyword in col_lower:
                possible_labels.append(col)
                print(f"   ✓ Possible match: '{col}'")

                # 显示值分布
                value_counts = df[col].value_counts()
                print(f"     Values: {dict(value_counts)}")
                break

    if not possible_labels:
        print("   ❌ No obvious label column found")

    # 建议
    print(f"\n💡 Suggestions:")
    if possible_smiles:
        print(f"   SMILES column: Use '{possible_smiles[0]}'")
    else:
        print("   ⚠️ Cannot find SMILES column automatically")
        print("   📝 Please manually specify the column name")

    if possible_labels:
        print(f"   Label column: Use '{possible_labels[0]}'")
    else:
        print("   ⚠️ Cannot find label column automatically")

    print(f"\n{'=' * 80}\n")


if __name__ == "__main__":
    import sys

    # 诊断所有数据文件
    files = [
        "data/processed/nlrp3_labeled_data.csv",
        "data/processed/train.csv",
        "data/processed/val.csv",
        "data/processed/test.csv"
    ]

    if len(sys.argv) > 1:
        files = sys.argv[1:]

    for file_path in files:
        diagnose_csv(file_path)