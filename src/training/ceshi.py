import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

df = pd.read_csv("data/processed/new/balanced_split/train.csv")

# 过滤无效分子
df['mol'] = df['smiles_standardized'].apply(Chem.MolFromSmiles)
df = df[df['mol'].notna()].copy()

df['MW_calc']   = df['mol'].apply(Descriptors.MolWt)
df['LogP_calc'] = df['mol'].apply(Descriptors.MolLogP)
df['TPSA_calc'] = df['mol'].apply(Descriptors.TPSA)
df['HA_calc']   = df['mol'].apply(lambda m: m.GetNumHeavyAtoms())

print(f"样本数: {len(df)}")
print(f"正样本(label=1): {(df['label']==1).sum()}")
print(f"负样本(label=0): {(df['label']==0).sum()}")
print("\n各标签分子属性均值:")
print(df.groupby('label')[['MW_calc','LogP_calc','TPSA_calc','HA_calc']].mean().round(2))

print("\n正样本分布:")
print(df[df['label']==1][['MW_calc','LogP_calc','TPSA_calc','HA_calc']].describe().round(2))

print("\n负样本分布:")
print(df[df['label']==0][['MW_calc','LogP_calc','TPSA_calc','HA_calc']].describe().round(2))