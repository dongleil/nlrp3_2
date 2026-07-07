import pandas as pd
import os
import numpy as np
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina


def run_molecule_diagnostic_and_clustering():
    # ---------------------------------------------------------
    # 1. 配置
    # ---------------------------------------------------------
    input_file = r'D:\dll\NLRP3_2\screening_results\NLRP3_Screening_library_20260313_230655\final_top2000_hits.csv'
    output_file = 'clustered_representative_compounds.csv'
    target_count = 300  # 你最终希望得到的分子数量（用于对接）

    if not os.path.exists(input_file):
        print(f"错误：找不到文件 {input_file}")
        return

    # ---------------------------------------------------------
    # 2. 读取与清洗
    # ---------------------------------------------------------
    print(f"读取数据: {input_file}")
    df = pd.read_csv(input_file).dropna(subset=['smiles'])

    print("解析分子结构并生成指纹...")
    mols = []
    valid_indices = []
    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(row['smiles'])
        if mol is not None:
            mols.append(mol)
            valid_indices.append(idx)

    df_valid = df.loc[valid_indices].reset_index(drop=True)

    # 使用推荐的 Morgan 指纹生成器 (Radius=2)
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [fp_gen.GetFingerprint(m) for m in mols]
    nfps = len(fps)

    # ---------------------------------------------------------
    # 3. 诊断：计算相似度分布
    # ---------------------------------------------------------
    print("正在计算全局距离矩阵以进行诊断...")
    dists = []
    for i in range(1, nfps):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1 - x for x in sims])

    # 转换为相似度进行统计分析
    similarities = [1 - d for d in dists]
    print("\n" + "=" * 30)
    print("化合物库相似度诊断报告")
    print("-" * 30)
    print(f"最高相似度:  {max(similarities):.4f}")
    print(f"平均相似度:  {np.mean(similarities):.4f}")
    print(f"中位数相似度: {np.median(similarities):.4f}")
    print(f"最低相似度:  {min(similarities):.4f}")
    print("=" * 30 + "\n")

    # ---------------------------------------------------------
    # 4. 自动阈值搜索 (Adaptive Clustering)
    # ---------------------------------------------------------
    print(f"开始自动搜索阈值以达到目标簇数量 (~{target_count})...")

    best_clusters = None
    final_cutoff = 0.45

    # 从 0.3 到 0.8 尝试不同的阈值
    for cutoff in np.arange(0.3, 0.85, 0.05):
        clusters = Butina.ClusterData(dists, nfps, cutoff, isDistData=True)
        num_clusters = len(clusters)
        print(f"尝试阈值 {cutoff:.2f} -> 得到 {num_clusters} 个簇")

        # 如果簇的数量接近或小于目标值，则停止
        if num_clusters <= target_count:
            best_clusters = clusters
            final_cutoff = cutoff
            break
        # 如果到最后还没达到，就保留最后一次的结果
        best_clusters = clusters
        final_cutoff = cutoff

    # ---------------------------------------------------------
    # 5. 提取代表分子并保存
    # ---------------------------------------------------------
    print(f"\n最终选择阈值 {final_cutoff:.2f}，得到 {len(best_clusters)} 个代表分子。")

    indices = [c[0] for c in best_clusters]
    sizes = [len(c) for c in best_clusters]

    df_results = df_valid.iloc[indices].copy()
    df_results['cluster_size'] = sizes

    # 保持原有的排名顺序
    df_results = df_results.sort_values('final_rank')

    df_results.to_csv(output_file, index=False)
    print(f"代表分子已成功保存至: {output_file}")
    print(f"最大簇大小: {max(sizes)} (包含最常见的某种骨架)")


if __name__ == "__main__":
    run_molecule_diagnostic_and_clustering()