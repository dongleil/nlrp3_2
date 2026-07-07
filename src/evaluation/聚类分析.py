#!/usr/bin/env python3
"""
生成专利图3：Butina 聚类后 142 个簇中心分子的化学空间分布图
背景点为全部 2000 个候选分子，彩色点为 142 个簇中心分子
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
from sklearn.decomposition import PCA
from pathlib import Path

# ============================================================
# 0. 全局设置 — SCI 风格
# ============================================================
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42         # 字体可编辑
plt.rcParams['ps.fonttype']  = 42
plt.rcParams['font.size']    = 9
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.major.width'] = 0.6
plt.rcParams['ytick.major.width'] = 0.6

# ============================================================
# 1. 路径配置 — 请根据实际路径修改
# ============================================================
INPUT_CSV         = r'D:\dll\NLRP3_2\screening_results\NLRP3_Screening_library_20260313_230655\final_top2000_hits.csv'
CLUSTER_CSV       = 'clustered_representative_compounds.csv'   # Butina 聚类输出文件
OUTPUT_FIG        = 'fig3_chemical_space.png'
OUTPUT_FIG_PDF    = 'fig3_chemical_space.pdf'                  # 矢量格式，适合投稿

# ============================================================
# 2. 读取数据
# ============================================================
print("读取原始2000个候选分子...")
df_all = pd.read_csv(INPUT_CSV).dropna(subset=['smiles'])

print("读取142个簇中心分子...")
df_centers = pd.read_csv(CLUSTER_CSV).dropna(subset=['smiles'])

# ============================================================
# 3. 解析分子并生成 Morgan 指纹（ECFP4, 2048-bit）
# ============================================================
fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def get_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return fp_gen.GetFingerprint(mol)

def fp_to_numpy(fp):
    arr = np.zeros(2048)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

print("计算2000个候选分子的指纹...")
fps_all = []
valid_idx_all = []
for i, smi in enumerate(df_all['smiles']):
    fp = get_fingerprint(smi)
    if fp is not None:
        fps_all.append(fp_to_numpy(fp))
        valid_idx_all.append(i)
fps_all = np.array(fps_all)

print("计算142个簇中心分子的指纹...")
fps_centers = []
valid_idx_centers = []
for i, smi in enumerate(df_centers['smiles']):
    fp = get_fingerprint(smi)
    if fp is not None:
        fps_centers.append(fp_to_numpy(fp))
        valid_idx_centers.append(i)
fps_centers = np.array(fps_centers)

print(f"  有效背景点: {len(fps_all)}")
print(f"  有效簇中心: {len(fps_centers)}")

# ============================================================
# 4. PCA 降维到二维
# ============================================================
print("PCA 降维...")
pca = PCA(n_components=2, random_state=42)
coords_all = pca.fit_transform(fps_all)
coords_centers = pca.transform(fps_centers)

var_pc1 = pca.explained_variance_ratio_[0] * 100
var_pc2 = pca.explained_variance_ratio_[1] * 100
var_total = var_pc1 + var_pc2
print(f"  PC1 解释方差: {var_pc1:.1f}%")
print(f"  PC2 解释方差: {var_pc2:.1f}%")
print(f"  累计解释方差: {var_total:.1f}%")

# ============================================================
# 5. 绘图 — SCI 标准风格
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# 5.1 背景点：全部2000个候选分子（浅灰色小点）
ax.scatter(coords_all[:, 0], coords_all[:, 1],
           c='#d9d9d9',           # 浅灰
           s=3,                    # 点大小
           alpha=0.6,              # 半透明
           edgecolors='none',      # 无边框
           label=f'{len(fps_all)} candidates',
           rasterized=True)        # 栅格化以减小文件体积

# 5.2 前景点：142个簇中心（彩色圆点）
sc = ax.scatter(coords_centers[:, 0], coords_centers[:, 1],
                c=np.arange(len(fps_centers)),
                cmap='tab10',       # 高区分度色图
                s=28,
                edgecolors='black',
                linewidth=0.3,
                label=f'{len(fps_centers)} cluster centers',
                zorder=3)

# 5.3 坐标轴
ax.set_xlabel(f'PC1 ({var_pc1:.1f}%)', fontsize=10, fontweight='medium')
ax.set_ylabel(f'PC2 ({var_pc2:.1f}%)', fontsize=10, fontweight='medium')

# 隐藏顶部和右侧轴线
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 不显示网格
ax.grid(False)

# 刻度朝内
ax.tick_params(direction='in', length=4, width=0.6)

# 5.4 图例
legend = ax.legend(fontsize=8, loc='upper right',
                   frameon=True, fancybox=False,
                   edgecolor='black', framealpha=0.9,
                   handletextpad=0.5, borderpad=0.4)
legend.get_frame().set_linewidth(0.5)

# 5.5 图题
fig.text(0.5, 0.01,
         'Figure 3  Chemical space distribution of 142 cluster centers (background: 2,000 candidates)',
         ha='center', fontsize=9, fontweight='normal')

# ============================================================
# 6. 保存
# ============================================================
plt.tight_layout(rect=[0, 0.04, 1, 0.98])

# PNG (300 dpi)
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f"PNG 已保存: {OUTPUT_FIG}")

# PDF (矢量，适合投稿)
plt.savefig(OUTPUT_FIG_PDF, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f"PDF 已保存: {OUTPUT_FIG_PDF}")

plt.close()
print("完成。")