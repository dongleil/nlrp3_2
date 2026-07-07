"""
================================================================================
分子骨架多样性分析 - 符合学术规范的完整分析流程
2025.12.11 更新版 - 新增骨架层级对比分析
================================================================================

分析流程：
1. 原始完整数据集的骨架多样性分析
2. 分割后各子集的骨架分析
3. 子集间骨架重叠检验（验证scaffold split质量）
4. 【新增】不同骨架层级对比 (Murcko / Generic / Ring System)

文献支撑：
[1] Bemis GW, Murcko MA. J Med Chem. 1996;39(15):2887-2893.
    - Murcko骨架定义的奠基文献

[2] Schuffenhauer A, et al. J Chem Inf Model. 2007;47(1):47-58.
    - 定义了骨架层级树 (Scaffold Tree)
    - Generic Scaffold的定义

[3] Yang K, et al. J Chem Inf Model. 2019;59(8):3370-3388.
    - Scaffold split方法论

[4] Wu Z, et al. Chem Sci. 2018;9(2):513-530.
    - MoleculeNet基准测试

[5] Wetzel S, et al. Chimia. 2007;61(6):355-360.
    - 骨架多样性评估方法

依赖: pip install rdkit pandas numpy matplotlib seaborn
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from rdkit import Chem
from rdkit.Chem import Draw, AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs
import os
import warnings
warnings.filterwarnings('ignore')

# 论文级别图表设置
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'Arial',
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# ==================== 配置区域 ====================
ORIGINAL_FILE = 'data/processed/molecules.csv'
TRAIN_FILE = 'data/processed/new/balanced_split/train.csv'
VALID_FILE = 'data/processed/new/balanced_split/val.csv'
TEST_FILE = 'data/processed/new/balanced_split/test.csv'
SMILES_COL = 'smiles_standardized'

HAS_ORIGINAL_FILE = False

OUTPUT_DIR = 'results/scaffold_analysis_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)
# =================================================


class ScaffoldAnalyzer:
    """
    骨架多样性分析器

    基于Bemis-Murcko骨架框架 [Bemis & Murcko, J Med Chem, 1996]
    新增Generic骨架分析 [Schuffenhauer et al., J Chem Inf Model, 2007]
    """

    def __init__(self, smiles_list, name="Dataset"):
        self.name = name
        self.smiles_list = smiles_list
        self.mols = []
        self.valid_smiles = []
        self.scaffolds = []
        self.generic_scaffolds = []
        self.ring_systems = []
        self.scaffold_to_mols = defaultdict(list)
        self.generic_scaffold_to_mols = defaultdict(list)

        self._process_molecules()

    def _process_molecules(self):
        """处理分子并提取骨架"""
        for smi in self.smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                self.mols.append(mol)
                self.valid_smiles.append(smi)

                # 提取Murcko骨架 [Bemis & Murcko, 1996]
                try:
                    core = MurckoScaffold.GetScaffoldForMol(mol)
                    scaffold_smi = Chem.MolToSmiles(core)
                    self.scaffolds.append(scaffold_smi)
                    self.scaffold_to_mols[scaffold_smi].append(smi)

                    # Generic骨架 [Schuffenhauer et al., 2007]
                    generic_core = MurckoScaffold.MakeScaffoldGeneric(core)
                    generic_smi = Chem.MolToSmiles(generic_core)
                    self.generic_scaffolds.append(generic_smi)
                    self.generic_scaffold_to_mols[generic_smi].append(smi)

                    # Ring System
                    ring_smi = self._get_ring_system(mol)
                    self.ring_systems.append(ring_smi)
                except:
                    self.scaffolds.append(None)
                    self.generic_scaffolds.append(None)
                    self.ring_systems.append(None)

        print("[{}] 有效分子: {}/{}".format(self.name, len(self.mols), len(self.smiles_list)))

    def _get_ring_system(self, mol):
        """提取环系统"""
        try:
            ring_info = mol.GetRingInfo()
            if ring_info.NumRings() == 0:
                return "no_ring"

            ring_atoms = set()
            for ring in ring_info.AtomRings():
                ring_atoms.update(ring)

            edit_mol = Chem.RWMol(mol)
            atoms_to_remove = []
            for atom in edit_mol.GetAtoms():
                if atom.GetIdx() not in ring_atoms:
                    atoms_to_remove.append(atom.GetIdx())

            for idx in sorted(atoms_to_remove, reverse=True):
                edit_mol.RemoveAtom(idx)

            try:
                Chem.SanitizeMol(edit_mol)
                return Chem.MolToSmiles(edit_mol)
            except:
                return None
        except:
            return None

    def get_diversity_metrics(self):
        """
        计算骨架多样性指标

        指标定义参考: Wetzel S, et al. Chimia. 2007
        """
        valid_scaffolds = [s for s in self.scaffolds if s is not None]
        valid_generic = [s for s in self.generic_scaffolds if s is not None]
        valid_rings = [s for s in self.ring_systems if s is not None]

        n_mols = len(self.mols)
        n_unique_scaffolds = len(set(valid_scaffolds))
        n_unique_generic = len(set(valid_generic))
        n_unique_rings = len(set(valid_rings))

        scaffold_counts = Counter(valid_scaffolds)
        generic_counts = Counter(valid_generic)
        ring_counts = Counter(valid_rings)

        singletons = sum(1 for c in scaffold_counts.values() if c == 1)
        generic_singletons = sum(1 for c in generic_counts.values() if c == 1)

        metrics = {
            'name': self.name,
            'n_molecules': n_mols,
            # Murcko骨架
            'n_unique_scaffolds': n_unique_scaffolds,
            'scaffold_ratio': n_unique_scaffolds / n_mols if n_mols > 0 else 0,
            'n_singletons': singletons,
            'singleton_ratio': singletons / n_unique_scaffolds if n_unique_scaffolds > 0 else 0,
            'scaffold_counts': scaffold_counts,
            'unique_scaffolds': set(valid_scaffolds),
            # Generic骨架 (新增)
            'n_unique_generic_scaffolds': n_unique_generic,
            'generic_scaffold_ratio': n_unique_generic / n_mols if n_mols > 0 else 0,
            'generic_singleton_ratio': generic_singletons / n_unique_generic if n_unique_generic > 0 else 0,
            'generic_counts': generic_counts,
            'unique_generic_scaffolds': set(valid_generic),
            # Ring System (新增)
            'n_unique_ring_systems': n_unique_rings,
            'ring_system_ratio': n_unique_rings / n_mols if n_mols > 0 else 0,
            'ring_counts': ring_counts,
            'unique_ring_systems': set(valid_rings),
        }

        # Top N 骨架覆盖率
        sorted_counts = sorted(scaffold_counts.values(), reverse=True)
        cumsum = np.cumsum(sorted_counts)
        for n in [1, 5, 10, 20]:
            if len(cumsum) >= n:
                metrics['top{}_coverage'.format(n)] = cumsum[n-1] / n_mols * 100
            else:
                metrics['top{}_coverage'.format(n)] = cumsum[-1] / n_mols * 100 if len(cumsum) > 0 else 0

        # Generic骨架 Top N 覆盖率
        sorted_generic = sorted(generic_counts.values(), reverse=True)
        cumsum_generic = np.cumsum(sorted_generic)
        for n in [1, 5, 10, 20]:
            if len(cumsum_generic) >= n:
                metrics['generic_top{}_coverage'.format(n)] = cumsum_generic[n-1] / n_mols * 100
            else:
                metrics['generic_top{}_coverage'.format(n)] = cumsum_generic[-1] / n_mols * 100 if len(cumsum_generic) > 0 else 0

        return metrics

    def get_scaffold_details(self):
        """获取骨架详细信息"""
        details = []
        sorted_scaffolds = sorted(self.scaffold_to_mols.items(),
                                  key=lambda x: len(x[1]), reverse=True)

        n_mols = len(self.mols)
        for rank, (scaffold, molecules) in enumerate(sorted_scaffolds, 1):
            details.append({
                'rank': rank,
                'scaffold_smiles': scaffold,
                'molecule_count': len(molecules),
                'percentage': len(molecules) / n_mols * 100,
                'example_molecules': molecules[:5]
            })

        return details


def check_scaffold_overlap(analyzers_dict, scaffold_type='murcko'):
    """
    检查不同数据集之间的骨架重叠

    scaffold_type: 'murcko' 或 'generic'
    """
    results = {}
    names = list(analyzers_dict.keys())

    for i, name1 in enumerate(names):
        for name2 in names[i+1:]:
            metrics1 = analyzers_dict[name1].get_diversity_metrics()
            metrics2 = analyzers_dict[name2].get_diversity_metrics()

            if scaffold_type == 'generic':
                scaffolds1 = metrics1['unique_generic_scaffolds']
                scaffolds2 = metrics2['unique_generic_scaffolds']
            else:
                scaffolds1 = metrics1['unique_scaffolds']
                scaffolds2 = metrics2['unique_scaffolds']

            overlap = scaffolds1 & scaffolds2

            results['{}_vs_{}'.format(name1, name2)] = {
                'set1_name': name1,
                'set2_name': name2,
                'set1_scaffolds': len(scaffolds1),
                'set2_scaffolds': len(scaffolds2),
                'overlap_count': len(overlap),
                'overlap_scaffolds': overlap,
                'overlap_ratio_set1': len(overlap) / len(scaffolds1) * 100 if scaffolds1 else 0,
                'overlap_ratio_set2': len(overlap) / len(scaffolds2) * 100 if scaffolds2 else 0,
            }

    return results


def plot_comprehensive_analysis(full_metrics, split_metrics_list, overlap_results, save_path):
    """绘制综合分析图"""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # ===== (a) 完整数据集骨架分布 =====
    ax1 = fig.add_subplot(gs[0, 0])
    scaffold_counts = full_metrics['scaffold_counts']
    top_20 = sorted(scaffold_counts.values(), reverse=True)[:20]

    ax1.bar(range(1, len(top_20)+1), top_20, color='#3498db', edgecolor='black', linewidth=0.5)
    ax1.set_xlabel('Scaffold Rank')
    ax1.set_ylabel('Molecule Count')
    ax1.set_title('(a) Full Dataset: Top 20 Scaffolds')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # ===== (b) 骨架多样性指标对比 =====
    ax2 = fig.add_subplot(gs[0, 1])
    names = ['Full'] + [m['name'] for m in split_metrics_list]
    scaffold_ratios = [full_metrics['scaffold_ratio']*100] + [m['scaffold_ratio']*100 for m in split_metrics_list]

    colors = ['#2c3e50', '#3498db', '#e74c3c', '#2ecc71']
    bars = ax2.bar(names, scaffold_ratios, color=colors[:len(names)], edgecolor='black', linewidth=0.5)
    ax2.set_ylabel('Scaffold Ratio (%)')
    ax2.set_title('(b) Scaffold Diversity Comparison')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    for bar, ratio in zip(bars, scaffold_ratios):
        ax2.annotate('{:.2f}%'.format(ratio), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9)

    # ===== (c) 骨架重叠热力图 =====
    ax3 = fig.add_subplot(gs[0, 2])
    split_names = [m['name'] for m in split_metrics_list]
    n_sets = len(split_names)
    overlap_matrix = np.zeros((n_sets, n_sets))

    for i, name1 in enumerate(split_names):
        for j, name2 in enumerate(split_names):
            if i == j:
                overlap_matrix[i, j] = 100
            else:
                key = '{}_vs_{}'.format(name1, name2) if '{}_vs_{}'.format(name1, name2) in overlap_results else '{}_vs_{}'.format(name2, name1)
                if key in overlap_results:
                    overlap_matrix[i, j] = overlap_results[key]['overlap_count']

    im = ax3.imshow(overlap_matrix, cmap='RdYlGn_r', aspect='auto')
    ax3.set_xticks(range(n_sets))
    ax3.set_yticks(range(n_sets))
    ax3.set_xticklabels(split_names)
    ax3.set_yticklabels(split_names)
    ax3.set_title('(c) Scaffold Overlap Matrix')

    for i in range(n_sets):
        for j in range(n_sets):
            text = '{}'.format(int(overlap_matrix[i,j])) if i != j else '-'
            ax3.text(j, i, text, ha='center', va='center', fontsize=10)

    plt.colorbar(im, ax=ax3, label='Overlap Count')

    # ===== (d) Top-N 骨架累积覆盖曲线 =====
    ax4 = fig.add_subplot(gs[1, 0])
    colors_line = ['#2c3e50', '#3498db', '#e74c3c', '#2ecc71']

    full_counts = sorted(full_metrics['scaffold_counts'].values(), reverse=True)
    full_cumsum = np.cumsum(full_counts) / full_metrics['n_molecules'] * 100
    ax4.plot(range(1, len(full_cumsum)+1), full_cumsum, 'o-',
             color=colors_line[0], label='Full', linewidth=2, markersize=4)

    for idx, m in enumerate(split_metrics_list):
        counts = sorted(m['scaffold_counts'].values(), reverse=True)
        cumsum = np.cumsum(counts) / m['n_molecules'] * 100
        ax4.plot(range(1, len(cumsum)+1), cumsum, 'o-',
                 color=colors_line[idx+1], label=m['name'], linewidth=2, markersize=4)

    ax4.set_xlabel('Top-N Scaffolds')
    ax4.set_ylabel('Cumulative Coverage (%)')
    ax4.set_title('(d) Scaffold Coverage Curve')
    ax4.legend(frameon=False)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.set_xlim([0, min(50, len(full_cumsum))])

    # ===== (e) 单例骨架比例 =====
    ax5 = fig.add_subplot(gs[1, 1])
    singleton_ratios = [full_metrics['singleton_ratio']*100] + [m['singleton_ratio']*100 for m in split_metrics_list]

    bars = ax5.bar(names, singleton_ratios, color=colors[:len(names)], edgecolor='black', linewidth=0.5)
    ax5.set_ylabel('Singleton Ratio (%)')
    ax5.set_title('(e) Singleton Scaffold Ratio')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)

    for bar, ratio in zip(bars, singleton_ratios):
        ax5.annotate('{:.1f}%'.format(ratio), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9)

    # ===== (f) 各数据集分子数量 =====
    ax6 = fig.add_subplot(gs[1, 2])
    mol_counts = [full_metrics['n_molecules']] + [m['n_molecules'] for m in split_metrics_list]
    scaffold_counts_bar = [full_metrics['n_unique_scaffolds']] + [m['n_unique_scaffolds'] for m in split_metrics_list]

    x = np.arange(len(names))
    width = 0.35
    bars1 = ax6.bar(x - width/2, mol_counts, width, label='Molecules', color='#3498db', edgecolor='black')
    bars2 = ax6.bar(x + width/2, scaffold_counts_bar, width, label='Scaffolds', color='#e74c3c', edgecolor='black')

    ax6.set_ylabel('Count')
    ax6.set_title('(f) Dataset Size Comparison')
    ax6.set_xticks(x)
    ax6.set_xticklabels(names)
    ax6.legend(frameon=False)
    ax6.spines['top'].set_visible(False)
    ax6.spines['right'].set_visible(False)

    # ===== (g-i) 各分割集的骨架分布 =====
    for idx, m in enumerate(split_metrics_list):
        ax = fig.add_subplot(gs[2, idx])
        counts = sorted(m['scaffold_counts'].values(), reverse=True)[:15]

        ax.bar(range(1, len(counts)+1), counts, color=colors[idx+1], edgecolor='black', linewidth=0.5)
        ax.set_xlabel('Scaffold Rank')
        ax.set_ylabel('Molecule Count')
        ax.set_title('({}) {} Set Distribution'.format(chr(103+idx), m["name"]))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("综合分析图已保存: {}".format(save_path))


def plot_scaffold_level_comparison(full_metrics, split_metrics_list, save_path):
    """
    【新增】绘制骨架层级对比图

    对比 Murcko / Generic / Ring System 三种骨架定义
    参考: Schuffenhauer A, et al. J Chem Inf Model. 2007
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    names = ['Full'] + [m['name'] for m in split_metrics_list]
    colors = ['#2c3e50', '#3498db', '#e74c3c', '#2ecc71']

    all_metrics = [full_metrics] + split_metrics_list

    # (a) Murcko Scaffold
    ax1 = axes[0]
    murcko_ratios = [m['scaffold_ratio'] * 100 for m in all_metrics]
    bars1 = ax1.bar(names, murcko_ratios, color=colors[:len(names)], edgecolor='black', linewidth=0.5)
    ax1.set_ylabel('Scaffold Ratio (%)')
    ax1.set_title('(a) Murcko Scaffold', fontweight='bold')
    ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Reference: 50%')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    for bar, ratio in zip(bars1, murcko_ratios):
        ax1.annotate('{:.1f}%'.format(ratio), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    # (b) Generic Scaffold
    ax2 = axes[1]
    generic_ratios = [m['generic_scaffold_ratio'] * 100 for m in all_metrics]
    bars2 = ax2.bar(names, generic_ratios, color=colors[:len(names)], edgecolor='black', linewidth=0.5)
    ax2.set_ylabel('Scaffold Ratio (%)')
    ax2.set_title('(b) Generic Scaffold', fontweight='bold')
    ax2.axhline(y=30, color='gray', linestyle='--', alpha=0.5, label='Reference: 30%')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    for bar, ratio in zip(bars2, generic_ratios):
        ax2.annotate('{:.1f}%'.format(ratio), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    # (c) Ring System
    ax3 = axes[2]
    ring_ratios = [m['ring_system_ratio'] * 100 for m in all_metrics]
    bars3 = ax3.bar(names, ring_ratios, color=colors[:len(names)], edgecolor='black', linewidth=0.5)
    ax3.set_ylabel('Scaffold Ratio (%)')
    ax3.set_title('(c) Ring System', fontweight='bold')
    ax3.axhline(y=20, color='gray', linestyle='--', alpha=0.5, label='Reference: 20%')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    for bar, ratio in zip(bars3, ring_ratios):
        ax3.annotate('{:.1f}%'.format(ratio), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("骨架层级对比图已保存: {}".format(save_path))


def visualize_scaffolds(analyzer, top_n=10, save_path=None):
    """可视化Top N骨架结构"""
    details = analyzer.get_scaffold_details()[:top_n]

    mols = []
    legends = []
    for d in details:
        mol = Chem.MolFromSmiles(d['scaffold_smiles'])
        if mol:
            mols.append(mol)
            legends.append("#{}: {} ({:.1f}%)".format(d['rank'], d['molecule_count'], d['percentage']))

    if not mols:
        return None

    img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(250, 250), legends=legends)

    if save_path:
        img.save(save_path)
        print("骨架结构图已保存: {}".format(save_path))

    return img


def generate_report_table(full_metrics, split_metrics_list, overlap_results, save_path):
    """生成符合论文格式的汇总表"""

    # 表1: 骨架多样性指标汇总 (包含三种骨架层级)
    table1_data = []
    all_metrics = [full_metrics] + split_metrics_list

    for m in all_metrics:
        row = {
            'Dataset': m['name'],
            'N_Molecules': m['n_molecules'],
            'Murcko_N': m['n_unique_scaffolds'],
            'Murcko_Ratio(%)': '{:.2f}'.format(m['scaffold_ratio']*100),
            'Generic_N': m['n_unique_generic_scaffolds'],
            'Generic_Ratio(%)': '{:.2f}'.format(m['generic_scaffold_ratio']*100),
            'RingSystem_N': m['n_unique_ring_systems'],
            'RingSystem_Ratio(%)': '{:.2f}'.format(m['ring_system_ratio']*100),
            'Singleton_Ratio(%)': '{:.2f}'.format(m['singleton_ratio']*100),
            'Top5_Coverage(%)': '{:.2f}'.format(m['top5_coverage']),
            'Top10_Coverage(%)': '{:.2f}'.format(m['top10_coverage']),
        }
        table1_data.append(row)

    df_table1 = pd.DataFrame(table1_data)

    # 表2: 骨架重叠分析
    table2_data = []
    for key, result in overlap_results.items():
        row = {
            'Comparison': key,
            'Set1_Scaffolds': result['set1_scaffolds'],
            'Set2_Scaffolds': result['set2_scaffolds'],
            'Overlap_Count': result['overlap_count'],
            'Overlap_in_Set1(%)': '{:.2f}'.format(result['overlap_ratio_set1']),
            'Overlap_in_Set2(%)': '{:.2f}'.format(result['overlap_ratio_set2']),
        }
        table2_data.append(row)

    df_table2 = pd.DataFrame(table2_data)

    # 保存到Excel
    with pd.ExcelWriter(save_path.replace('.csv', '.xlsx')) as writer:
        df_table1.to_excel(writer, sheet_name='Scaffold_Diversity', index=False)
        df_table2.to_excel(writer, sheet_name='Scaffold_Overlap', index=False)

    df_table1.to_csv(save_path, index=False)

    print("\n汇总表已保存: {}".format(save_path))
    print("Excel版本: {}".format(save_path.replace('.csv', '.xlsx')))

    return df_table1, df_table2


def print_analysis_summary(full_metrics, split_metrics_list, overlap_results, generic_overlap_results):
    """打印分析汇总"""
    print("\n" + "="*80)
    print("骨架多样性分析报告 (Scaffold Diversity Analysis Report)")
    print("方法: Bemis-Murcko Scaffold [J Med Chem, 1996, 39(15):2887-2893]")
    print("="*80)

    # 完整数据集
    print("\n【1. 完整数据集分析】")
    print("    分子总数:           {}".format(full_metrics['n_molecules']))
    print("    --- Murcko骨架 ---")
    print("    唯一骨架数:         {}".format(full_metrics['n_unique_scaffolds']))
    print("    骨架多样性比例:     {:.2f}%".format(full_metrics['scaffold_ratio']*100))
    print("    --- Generic骨架 ---")
    print("    唯一骨架数:         {}".format(full_metrics['n_unique_generic_scaffolds']))
    print("    骨架多样性比例:     {:.2f}%".format(full_metrics['generic_scaffold_ratio']*100))
    print("    --- Ring System ---")
    print("    唯一环系统数:       {}".format(full_metrics['n_unique_ring_systems']))
    print("    环系统比例:         {:.2f}%".format(full_metrics['ring_system_ratio']*100))
    print("    --- 其他指标 ---")
    print("    单例骨架比例:       {:.2f}%".format(full_metrics['singleton_ratio']*100))
    print("    Top-5骨架覆盖:      {:.2f}%".format(full_metrics['top5_coverage']))
    print("    Top-10骨架覆盖:     {:.2f}%".format(full_metrics['top10_coverage']))

    # 分割数据集
    print("\n【2. 分割数据集分析】")
    for m in split_metrics_list:
        print("\n  [{}]".format(m['name']))
        print("    分子数:             {}".format(m['n_molecules']))
        print("    Murcko骨架比例:     {:.2f}%".format(m['scaffold_ratio']*100))
        print("    Generic骨架比例:    {:.2f}%".format(m['generic_scaffold_ratio']*100))
        print("    Ring System比例:    {:.2f}%".format(m['ring_system_ratio']*100))

    # 骨架重叠 - Murcko
    print("\n【3. Murcko骨架重叠分析】")
    for key, result in overlap_results.items():
        print("\n  {}:".format(key))
        print("    重叠骨架数: {}".format(result['overlap_count']))
        if result['overlap_count'] == 0:
            print("    ✓ 无重叠 - Scaffold split正确实施")
        else:
            print("    ⚠ 存在重叠 - 需要检查数据分割")

    # 骨架重叠 - Generic
    print("\n【4. Generic骨架重叠分析】")
    for key, result in generic_overlap_results.items():
        print("\n  {}:".format(key))
        print("    重叠骨架数: {}".format(result['overlap_count']))
        test_new_ratio = 100 - result['overlap_ratio_set2']
        print("    新骨架比例: {:.1f}%".format(test_new_ratio))

    # 参考范围
    print("\n【5. 参考范围】")
    print("    骨架层级      正常范围      你的Full数据")
    print("    Murcko        40-60%       {:.1f}%".format(full_metrics['scaffold_ratio']*100))
    print("    Generic       20-40%       {:.1f}%".format(full_metrics['generic_scaffold_ratio']*100))
    print("    Ring System   10-30%       {:.1f}%".format(full_metrics['ring_system_ratio']*100))

    print("\n" + "="*80)


# ==================== 主程序 ====================
def main():
    print("="*80)
    print("骨架多样性分析 - 符合学术规范的完整流程")
    print("="*80)

    # 1. 加载数据
    print("\n[Step 1] 加载数据...")

    train_df = pd.read_csv(TRAIN_FILE)
    valid_df = pd.read_csv(VALID_FILE)
    test_df = pd.read_csv(TEST_FILE)

    train_smiles = train_df[SMILES_COL].dropna().tolist()
    valid_smiles = valid_df[SMILES_COL].dropna().tolist()
    test_smiles = test_df[SMILES_COL].dropna().tolist()

    if HAS_ORIGINAL_FILE:
        full_df = pd.read_csv(ORIGINAL_FILE)
        full_smiles = full_df[SMILES_COL].dropna().tolist()
    else:
        full_smiles = train_smiles + valid_smiles + test_smiles

    print("  完整数据集: {} 分子".format(len(full_smiles)))
    print("  训练集: {} 分子".format(len(train_smiles)))
    print("  验证集: {} 分子".format(len(valid_smiles)))
    print("  测试集: {} 分子".format(len(test_smiles)))

    # 2. 创建分析器
    print("\n[Step 2] 分析骨架多样性...")

    full_analyzer = ScaffoldAnalyzer(full_smiles, "Full")
    train_analyzer = ScaffoldAnalyzer(train_smiles, "Train")
    valid_analyzer = ScaffoldAnalyzer(valid_smiles, "Valid")
    test_analyzer = ScaffoldAnalyzer(test_smiles, "Test")

    # 3. 计算指标
    full_metrics = full_analyzer.get_diversity_metrics()
    split_metrics = [
        train_analyzer.get_diversity_metrics(),
        valid_analyzer.get_diversity_metrics(),
        test_analyzer.get_diversity_metrics()
    ]

    # 4. 检查骨架重叠 (Murcko)
    print("\n[Step 3] 检查骨架重叠...")
    analyzers_dict = {
        'Train': train_analyzer,
        'Valid': valid_analyzer,
        'Test': test_analyzer
    }
    overlap_results = check_scaffold_overlap(analyzers_dict, scaffold_type='murcko')
    generic_overlap_results = check_scaffold_overlap(analyzers_dict, scaffold_type='generic')

    # 5. 打印汇总
    print_analysis_summary(full_metrics, split_metrics, overlap_results, generic_overlap_results)

    # 6. 生成可视化
    print("\n[Step 4] 生成可视化...")

    # 综合分析图
    plot_comprehensive_analysis(
        full_metrics, split_metrics, overlap_results,
        '{}/comprehensive_scaffold_analysis.png'.format(OUTPUT_DIR)
    )

    # 【新增】骨架层级对比图
    plot_scaffold_level_comparison(
        full_metrics, split_metrics,
        '{}/scaffold_level_comparison.png'.format(OUTPUT_DIR)
    )

    # 各数据集的骨架结构图
    visualize_scaffolds(full_analyzer, top_n=10,
                        save_path='{}/full_top10_scaffolds.png'.format(OUTPUT_DIR))
    visualize_scaffolds(train_analyzer, top_n=10,
                        save_path='{}/train_top10_scaffolds.png'.format(OUTPUT_DIR))

    # 7. 生成报告表格
    print("\n[Step 5] 生成报告表格...")
    df_table1, df_table2 = generate_report_table(
        full_metrics, split_metrics, overlap_results,
        '{}/scaffold_analysis_summary.csv'.format(OUTPUT_DIR)
    )

    print("\n【汇总表1: 骨架多样性指标】")
    print(df_table1.to_string(index=False))

    print("\n【汇总表2: 骨架重叠分析】")
    print(df_table2.to_string(index=False))

    # 8. 完成
    print("\n" + "="*80)
    print("分析完成! 输出文件:")
    print("  目录: {}/".format(OUTPUT_DIR))
    print("  - comprehensive_scaffold_analysis.png  (综合分析图)")
    print("  - scaffold_level_comparison.png        (骨架层级对比图) [新增]")
    print("  - full_top10_scaffolds.png             (完整数据集骨架结构)")
    print("  - train_top10_scaffolds.png            (训练集骨架结构)")
    print("  - scaffold_analysis_summary.csv        (汇总表CSV)")
    print("  - scaffold_analysis_summary.xlsx       (汇总表Excel)")
    print("="*80)

    return full_metrics, split_metrics, overlap_results


if __name__ == "__main__":
    results = main()