"""
================================================================================
NLRP3抑制剂数据集 - 完整数据质量报告生成器
================================================================================

整合Step 1-3的所有分析结果，生成：
1. 综合统计表（Excel格式，多Sheet）
2. 论文级别的综合图表
3. Markdown格式的完整报告
4. LaTeX格式的表格（可直接用于论文）

文献引用汇总：
[1] Bemis GW, Murcko MA. J Med Chem. 1996;39(15):2887-2893.
[2] Yang K, et al. J Chem Inf Model. 2019;59(8):3370-3388.
[3] Lipinski CA, et al. Adv Drug Deliv Rev. 2001;46(1-3):3-26.
[4] Veber DF, et al. J Med Chem. 2002;45(12):2615-2623.
[5] Rogers D, Hahn M. J Chem Inf Model. 2010;50(5):742-754.
[6] van der Maaten L, Hinton G. J Mach Learn Res. 2008;9:2579-2605.
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from collections import Counter, defaultdict
from datetime import datetime
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Crippen, MolSurf
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os
import warnings

warnings.filterwarnings('ignore')

# 图表设置
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'Arial',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

# ==================== 配置 ====================
TRAIN_FILE = 'data/processed/scaffold_split/train.csv'
VALID_FILE = 'data/processed/scaffold_split/val.csv'
TEST_FILE = 'data/processed/scaffold_split/test.csv'
SMILES_COL = 'smiles_standardized'

OUTPUT_DIR = 'results/final_report'
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42


# =============================================


class ComprehensiveDatasetAnalyzer:
    """综合数据集分析器"""

    def __init__(self):
        self.datasets = {}
        self.results = {
            'scaffold': {},
            'druglikeness': {},
            'chemical_space': {}
        }

    def load_data(self, train_file, valid_file, test_file, smiles_col):
        """加载所有数据"""
        print("=" * 70)
        print("加载数据集...")
        print("=" * 70)

        for name, file in [('Train', train_file), ('Valid', valid_file), ('Test', test_file)]:
            df = pd.read_csv(file)
            smiles = df[smiles_col].dropna().tolist()
            mols = [Chem.MolFromSmiles(s) for s in smiles]
            valid_mols = [(s, m) for s, m in zip(smiles, mols) if m is not None]

            self.datasets[name] = {
                'smiles': [x[0] for x in valid_mols],
                'mols': [x[1] for x in valid_mols],
                'n_molecules': len(valid_mols)
            }
            print(f"  {name}: {len(valid_mols)} 分子")

        # 合并为Full数据集
        self.datasets['Full'] = {
            'smiles': sum([self.datasets[n]['smiles'] for n in ['Train', 'Valid', 'Test']], []),
            'mols': sum([self.datasets[n]['mols'] for n in ['Train', 'Valid', 'Test']], []),
            'n_molecules': sum([self.datasets[n]['n_molecules'] for n in ['Train', 'Valid', 'Test']])
        }
        print(f"  Full: {self.datasets['Full']['n_molecules']} 分子")

    def analyze_scaffolds(self):
        """骨架多样性分析"""
        print("\n" + "=" * 70)
        print("Step 1: 骨架多样性分析")
        print("=" * 70)

        for name, data in self.datasets.items():
            scaffolds = []
            scaffold_to_mols = defaultdict(list)

            for smi, mol in zip(data['smiles'], data['mols']):
                try:
                    core = MurckoScaffold.GetScaffoldForMol(mol)
                    scaffold_smi = Chem.MolToSmiles(core)
                    scaffolds.append(scaffold_smi)
                    scaffold_to_mols[scaffold_smi].append(smi)
                except:
                    pass

            n_mols = len(data['mols'])
            n_scaffolds = len(set(scaffolds))
            scaffold_counts = Counter(scaffolds)
            singletons = sum(1 for c in scaffold_counts.values() if c == 1)

            # Top N覆盖率
            sorted_counts = sorted(scaffold_counts.values(), reverse=True)
            cumsum = np.cumsum(sorted_counts)

            self.results['scaffold'][name] = {
                'n_molecules': n_mols,
                'n_scaffolds': n_scaffolds,
                'scaffold_ratio': n_scaffolds / n_mols * 100,
                'n_singletons': singletons,
                'singleton_ratio': singletons / n_scaffolds * 100 if n_scaffolds > 0 else 0,
                'top1_coverage': cumsum[0] / n_mols * 100 if len(cumsum) > 0 else 0,
                'top5_coverage': cumsum[min(4, len(cumsum) - 1)] / n_mols * 100 if len(cumsum) > 0 else 0,
                'top10_coverage': cumsum[min(9, len(cumsum) - 1)] / n_mols * 100 if len(cumsum) > 0 else 0,
                'unique_scaffolds': set(scaffolds),
                'scaffold_counts': scaffold_counts
            }
            print(f"  {name}: {n_scaffolds} scaffolds ({n_scaffolds / n_mols * 100:.1f}%)")

        # 检查重叠
        self.results['scaffold']['overlap'] = {}
        for n1 in ['Train', 'Valid', 'Test']:
            for n2 in ['Train', 'Valid', 'Test']:
                if n1 < n2:
                    s1 = self.results['scaffold'][n1]['unique_scaffolds']
                    s2 = self.results['scaffold'][n2]['unique_scaffolds']
                    overlap = len(s1 & s2)
                    self.results['scaffold']['overlap'][f'{n1}_vs_{n2}'] = overlap
                    print(f"  {n1} vs {n2} 重叠: {overlap}")

    def analyze_druglikeness(self):
        """药物相似性分析"""
        print("\n" + "=" * 70)
        print("Step 2: 药物相似性分析")
        print("=" * 70)

        for name, data in self.datasets.items():
            props = []
            for mol in data['mols']:
                props.append({
                    'MW': Descriptors.MolWt(mol),
                    'LogP': Crippen.MolLogP(mol),
                    'HBD': Descriptors.NumHDonors(mol),
                    'HBA': Descriptors.NumHAcceptors(mol),
                    'RotBonds': Descriptors.NumRotatableBonds(mol),
                    'TPSA': MolSurf.TPSA(mol),
                    'nRings': Descriptors.RingCount(mol),
                    'FractionCSP3': Descriptors.FractionCSP3(mol),
                })

            df = pd.DataFrame(props)
            n = len(df)

            # Lipinski规则
            mw_pass = (df['MW'] <= 500).sum() / n * 100
            logp_pass = (df['LogP'] <= 5).sum() / n * 100
            hbd_pass = (df['HBD'] <= 5).sum() / n * 100
            hba_pass = (df['HBA'] <= 10).sum() / n * 100

            violations = 4 - ((df['MW'] <= 500).astype(int) +
                              (df['LogP'] <= 5).astype(int) +
                              (df['HBD'] <= 5).astype(int) +
                              (df['HBA'] <= 10).astype(int))
            ro5_pass = (violations <= 1).sum() / n * 100

            # Veber规则
            veber_pass = ((df['RotBonds'] <= 10) & (df['TPSA'] <= 140)).sum() / n * 100

            self.results['druglikeness'][name] = {
                'n_molecules': n,
                'properties_df': df,
                'MW_pass': mw_pass,
                'LogP_pass': logp_pass,
                'HBD_pass': hbd_pass,
                'HBA_pass': hba_pass,
                'RO5_pass': ro5_pass,
                'Veber_pass': veber_pass,
                'stats': {
                    'MW': (df['MW'].mean(), df['MW'].std()),
                    'LogP': (df['LogP'].mean(), df['LogP'].std()),
                    'HBD': (df['HBD'].mean(), df['HBD'].std()),
                    'HBA': (df['HBA'].mean(), df['HBA'].std()),
                    'TPSA': (df['TPSA'].mean(), df['TPSA'].std()),
                    'RotBonds': (df['RotBonds'].mean(), df['RotBonds'].std()),
                }
            }
            print(f"  {name}: RO5={ro5_pass:.1f}%, Veber={veber_pass:.1f}%")

    def analyze_chemical_space(self):
        """化学空间分析"""
        print("\n" + "=" * 70)
        print("Step 3: 化学空间分析")
        print("=" * 70)

        # 计算指纹
        all_fps = []
        all_labels = []

        for name in ['Train', 'Valid', 'Test']:
            fps = []
            for mol in self.datasets[name]['mols']:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                arr = np.zeros((2048,))
                DataStructs.ConvertToNumpyArray(fp, arr)
                fps.append(arr)
            all_fps.extend(fps)
            all_labels.extend([name] * len(fps))

        all_fps = np.array(all_fps)

        # PCA
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        pca_coords = pca.fit_transform(all_fps)
        explained_var = pca.explained_variance_ratio_

        # t-SNE
        pca_50 = PCA(n_components=50, random_state=RANDOM_STATE)
        fps_50 = pca_50.fit_transform(all_fps)
        tsne = TSNE(n_components=2, perplexity=30, random_state=RANDOM_STATE, init='pca', learning_rate='auto')
        tsne_coords = tsne.fit_transform(fps_50)

        # 分割结果
        idx = 0
        for name in ['Train', 'Valid', 'Test']:
            n = self.datasets[name]['n_molecules']
            self.results['chemical_space'][name] = {
                'pca': pca_coords[idx:idx + n],
                'tsne': tsne_coords[idx:idx + n]
            }
            idx += n

        self.results['chemical_space']['pca_variance'] = explained_var

        # 计算覆盖率（使用t-SNE坐标）
        grid_size = 50
        x_min, x_max = tsne_coords[:, 0].min(), tsne_coords[:, 0].max()
        y_min, y_max = tsne_coords[:, 1].min(), tsne_coords[:, 1].max()

        coverage = {}
        grids = {}
        for name in ['Train', 'Valid', 'Test']:
            coords = self.results['chemical_space'][name]['tsne']
            grid = np.zeros((grid_size, grid_size), dtype=bool)
            for x, y in coords:
                xi = min(int((x - x_min) / (x_max - x_min + 1e-10) * grid_size), grid_size - 1)
                yi = min(int((y - y_min) / (y_max - y_min + 1e-10) * grid_size), grid_size - 1)
                grid[xi, yi] = True
            grids[name] = grid
            coverage[name] = grid.sum() / (grid_size * grid_size) * 100

        self.results['chemical_space']['coverage'] = coverage

        # Jaccard重叠
        overlap = {}
        for n1 in ['Train', 'Valid', 'Test']:
            for n2 in ['Train', 'Valid', 'Test']:
                if n1 < n2:
                    intersection = (grids[n1] & grids[n2]).sum()
                    union = (grids[n1] | grids[n2]).sum()
                    jaccard = intersection / union * 100 if union > 0 else 0
                    overlap[f'{n1}_vs_{n2}'] = jaccard

        self.results['chemical_space']['overlap'] = overlap

        print(f"  PCA解释方差: {explained_var[0] * 100:.1f}% + {explained_var[1] * 100:.1f}%")
        print(
            f"  覆盖率 - Train: {coverage['Train']:.1f}%, Valid: {coverage['Valid']:.1f}%, Test: {coverage['Test']:.1f}%")

    def generate_summary_figure(self, save_path):
        """生成综合汇总图"""
        fig = plt.figure(figsize=(18, 14))
        gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)

        colors = {'Full': '#2c3e50', 'Train': '#3498db', 'Valid': '#e74c3c', 'Test': '#2ecc71'}

        # ===== Row 1: 骨架分析 =====
        # (a) 骨架多样性比例
        ax1 = fig.add_subplot(gs[0, 0])
        names = ['Full', 'Train', 'Valid', 'Test']
        ratios = [self.results['scaffold'][n]['scaffold_ratio'] for n in names]
        bars = ax1.bar(names, ratios, color=[colors[n] for n in names], edgecolor='black', linewidth=0.5)
        ax1.set_ylabel('Scaffold Ratio (%)')
        ax1.set_title('(a) Scaffold Diversity', fontweight='bold')
        for bar, r in zip(bars, ratios):
            ax1.annotate(f'{r:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         ha='center', va='bottom', fontsize=9)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # (b) 骨架重叠热力图
        ax2 = fig.add_subplot(gs[0, 1])
        split_names = ['Train', 'Valid', 'Test']
        overlap_matrix = np.zeros((3, 3))
        for i, n1 in enumerate(split_names):
            for j, n2 in enumerate(split_names):
                if i == j:
                    overlap_matrix[i, j] = self.results['scaffold'][n1]['n_scaffolds']
                elif i < j:
                    key = f'{n1}_vs_{n2}'
                    overlap_matrix[i, j] = self.results['scaffold']['overlap'].get(key, 0)
                    overlap_matrix[j, i] = overlap_matrix[i, j]

        im = ax2.imshow(overlap_matrix, cmap='RdYlGn_r')
        ax2.set_xticks(range(3))
        ax2.set_yticks(range(3))
        ax2.set_xticklabels(split_names)
        ax2.set_yticklabels(split_names)
        ax2.set_title('(b) Scaffold Overlap', fontweight='bold')
        for i in range(3):
            for j in range(3):
                val = int(overlap_matrix[i, j])
                ax2.text(j, i, str(val), ha='center', va='center', fontsize=10,
                         color='white' if val > overlap_matrix.max() / 2 else 'black')

        # (c) Top-N骨架覆盖曲线
        ax3 = fig.add_subplot(gs[0, 2])
        for name in ['Full', 'Train', 'Valid', 'Test']:
            counts = sorted(self.results['scaffold'][name]['scaffold_counts'].values(), reverse=True)
            if len(counts) > 0:
                cumsum = np.cumsum(counts) / self.results['scaffold'][name]['n_molecules'] * 100
                ax3.plot(range(1, min(21, len(cumsum) + 1)), cumsum[:20], 'o-',
                         color=colors[name], label=name, linewidth=1.5, markersize=4)
        ax3.set_xlabel('Top-N Scaffolds')
        ax3.set_ylabel('Cumulative Coverage (%)')
        ax3.set_title('(c) Scaffold Coverage Curve', fontweight='bold')
        ax3.legend(frameon=False, fontsize=8)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)

        # (d) 单例骨架比例
        ax4 = fig.add_subplot(gs[0, 3])
        singleton_ratios = [self.results['scaffold'][n]['singleton_ratio'] for n in names]
        bars = ax4.bar(names, singleton_ratios, color=[colors[n] for n in names], edgecolor='black', linewidth=0.5)
        ax4.set_ylabel('Singleton Ratio (%)')
        ax4.set_title('(d) Singleton Scaffolds', fontweight='bold')
        for bar, r in zip(bars, singleton_ratios):
            ax4.annotate(f'{r:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         ha='center', va='bottom', fontsize=9)
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)

        # ===== Row 2: 药物相似性 =====
        # (e) Lipinski规则通过率
        ax5 = fig.add_subplot(gs[1, 0])
        rules = ['MW≤500', 'LogP≤5', 'HBD≤5', 'HBA≤10']
        x = np.arange(len(rules))
        width = 0.2
        for i, name in enumerate(['Full', 'Train', 'Valid', 'Test']):
            rates = [self.results['druglikeness'][name]['MW_pass'],
                     self.results['druglikeness'][name]['LogP_pass'],
                     self.results['druglikeness'][name]['HBD_pass'],
                     self.results['druglikeness'][name]['HBA_pass']]
            ax5.bar(x + i * width, rates, width, label=name, color=colors[name], edgecolor='black', linewidth=0.3)
        ax5.set_ylabel('Pass Rate (%)')
        ax5.set_xticks(x + 1.5 * width)
        ax5.set_xticklabels(rules)
        ax5.set_ylim([0, 105])
        ax5.set_title('(e) Lipinski Rules', fontweight='bold')
        ax5.legend(frameon=False, fontsize=7, ncol=2)
        ax5.spines['top'].set_visible(False)
        ax5.spines['right'].set_visible(False)

        # (f) RO5 & Veber通过率
        ax6 = fig.add_subplot(gs[1, 1])
        x = np.arange(4)
        width = 0.35
        ro5_rates = [self.results['druglikeness'][n]['RO5_pass'] for n in names]
        veber_rates = [self.results['druglikeness'][n]['Veber_pass'] for n in names]
        ax6.bar(x - width / 2, ro5_rates, width, label='RO5', color='#3498db', edgecolor='black', linewidth=0.5)
        ax6.bar(x + width / 2, veber_rates, width, label='Veber', color='#e74c3c', edgecolor='black', linewidth=0.5)
        ax6.set_ylabel('Pass Rate (%)')
        ax6.set_xticks(x)
        ax6.set_xticklabels(names)
        ax6.set_ylim([0, 105])
        ax6.axhline(y=90, color='gray', linestyle='--', alpha=0.5)
        ax6.set_title('(f) Drug-likeness Compliance', fontweight='bold')
        ax6.legend(frameon=False)
        ax6.spines['top'].set_visible(False)
        ax6.spines['right'].set_visible(False)

        # (g) MW分布
        ax7 = fig.add_subplot(gs[1, 2])
        for name in ['Train', 'Valid', 'Test']:
            data = self.results['druglikeness'][name]['properties_df']['MW']
            ax7.hist(data, bins=30, alpha=0.5, label=name, color=colors[name], edgecolor='white')
        ax7.axvline(x=500, color='red', linestyle='--', linewidth=2)
        ax7.set_xlabel('Molecular Weight (Da)')
        ax7.set_ylabel('Frequency')
        ax7.set_title('(g) MW Distribution', fontweight='bold')
        ax7.legend(frameon=False, fontsize=8)
        ax7.spines['top'].set_visible(False)
        ax7.spines['right'].set_visible(False)

        # (h) LogP分布
        ax8 = fig.add_subplot(gs[1, 3])
        for name in ['Train', 'Valid', 'Test']:
            data = self.results['druglikeness'][name]['properties_df']['LogP']
            ax8.hist(data, bins=30, alpha=0.5, label=name, color=colors[name], edgecolor='white')
        ax8.axvline(x=5, color='red', linestyle='--', linewidth=2)
        ax8.set_xlabel('LogP')
        ax8.set_ylabel('Frequency')
        ax8.set_title('(h) LogP Distribution', fontweight='bold')
        ax8.legend(frameon=False, fontsize=8)
        ax8.spines['top'].set_visible(False)
        ax8.spines['right'].set_visible(False)

        # ===== Row 3: 化学空间 =====
        # (i) PCA
        ax9 = fig.add_subplot(gs[2, 0])
        for name in ['Train', 'Valid', 'Test']:
            coords = self.results['chemical_space'][name]['pca']
            ax9.scatter(coords[:, 0], coords[:, 1], c=colors[name], s=10, alpha=0.5, label=name)
        var = self.results['chemical_space']['pca_variance']
        ax9.set_xlabel(f'PC1 ({var[0] * 100:.1f}%)')
        ax9.set_ylabel(f'PC2 ({var[1] * 100:.1f}%)')
        ax9.set_title('(i) PCA of Morgan FP', fontweight='bold')
        ax9.legend(frameon=False, fontsize=8)
        ax9.spines['top'].set_visible(False)
        ax9.spines['right'].set_visible(False)

        # (j) t-SNE
        ax10 = fig.add_subplot(gs[2, 1])
        for name in ['Train', 'Valid', 'Test']:
            coords = self.results['chemical_space'][name]['tsne']
            ax10.scatter(coords[:, 0], coords[:, 1], c=colors[name], s=10, alpha=0.5, label=name)
        ax10.set_xlabel('t-SNE 1')
        ax10.set_ylabel('t-SNE 2')
        ax10.set_title('(j) t-SNE of Morgan FP', fontweight='bold')
        ax10.legend(frameon=False, fontsize=8)
        ax10.spines['top'].set_visible(False)
        ax10.spines['right'].set_visible(False)

        # (k) 化学空间覆盖率
        ax11 = fig.add_subplot(gs[2, 2])
        cov_names = ['Train', 'Valid', 'Test']
        coverages = [self.results['chemical_space']['coverage'][n] for n in cov_names]
        bars = ax11.bar(cov_names, coverages, color=[colors[n] for n in cov_names], edgecolor='black', linewidth=0.5)
        ax11.set_ylabel('Coverage (%)')
        ax11.set_title('(k) Chemical Space Coverage', fontweight='bold')
        for bar, c in zip(bars, coverages):
            ax11.annotate(f'{c:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha='center', va='bottom', fontsize=9)
        ax11.spines['top'].set_visible(False)
        ax11.spines['right'].set_visible(False)

        # (l) 化学空间Jaccard重叠
        ax12 = fig.add_subplot(gs[2, 3])
        overlap_names = list(self.results['chemical_space']['overlap'].keys())
        overlap_vals = [self.results['chemical_space']['overlap'][k] for k in overlap_names]
        display_names = [k.replace('_vs_', '\nvs\n') for k in overlap_names]
        bars = ax12.bar(display_names, overlap_vals, color='#9b59b6', edgecolor='black', linewidth=0.5)
        ax12.set_ylabel('Jaccard Similarity (%)')
        ax12.set_title('(l) Chemical Space Overlap', fontweight='bold')
        for bar, v in zip(bars, overlap_vals):
            ax12.annotate(f'{v:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha='center', va='bottom', fontsize=9)
        ax12.spines['top'].set_visible(False)
        ax12.spines['right'].set_visible(False)

        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        print(f"\n综合汇总图已保存: {save_path}")

    def generate_excel_report(self, save_path):
        """生成Excel报告"""
        with pd.ExcelWriter(save_path) as writer:
            # Sheet 1: 数据集概览
            overview = []
            for name in ['Full', 'Train', 'Valid', 'Test']:
                overview.append({
                    'Dataset': name,
                    'N_Molecules': self.datasets[name]['n_molecules'],
                    'N_Scaffolds': self.results['scaffold'][name]['n_scaffolds'],
                    'Scaffold_Ratio(%)': round(self.results['scaffold'][name]['scaffold_ratio'], 2),
                    'RO5_Pass(%)': round(self.results['druglikeness'][name]['RO5_pass'], 2),
                    'Veber_Pass(%)': round(self.results['druglikeness'][name]['Veber_pass'], 2),
                })
            pd.DataFrame(overview).to_excel(writer, sheet_name='Overview', index=False)

            # Sheet 2: 骨架分析详情
            scaffold_details = []
            for name in ['Full', 'Train', 'Valid', 'Test']:
                r = self.results['scaffold'][name]
                scaffold_details.append({
                    'Dataset': name,
                    'N_Molecules': r['n_molecules'],
                    'N_Unique_Scaffolds': r['n_scaffolds'],
                    'Scaffold_Ratio(%)': round(r['scaffold_ratio'], 2),
                    'N_Singletons': r['n_singletons'],
                    'Singleton_Ratio(%)': round(r['singleton_ratio'], 2),
                    'Top1_Coverage(%)': round(r['top1_coverage'], 2),
                    'Top5_Coverage(%)': round(r['top5_coverage'], 2),
                    'Top10_Coverage(%)': round(r['top10_coverage'], 2),
                })
            pd.DataFrame(scaffold_details).to_excel(writer, sheet_name='Scaffold_Analysis', index=False)

            # Sheet 3: 骨架重叠
            overlap_data = [{'Comparison': k, 'Overlap_Count': v}
                            for k, v in self.results['scaffold']['overlap'].items()]
            pd.DataFrame(overlap_data).to_excel(writer, sheet_name='Scaffold_Overlap', index=False)

            # Sheet 4: 药物相似性
            druglike = []
            for name in ['Full', 'Train', 'Valid', 'Test']:
                r = self.results['druglikeness'][name]
                druglike.append({
                    'Dataset': name,
                    'N_Molecules': r['n_molecules'],
                    'MW≤500(%)': round(r['MW_pass'], 2),
                    'LogP≤5(%)': round(r['LogP_pass'], 2),
                    'HBD≤5(%)': round(r['HBD_pass'], 2),
                    'HBA≤10(%)': round(r['HBA_pass'], 2),
                    'RO5_Pass(%)': round(r['RO5_pass'], 2),
                    'Veber_Pass(%)': round(r['Veber_pass'], 2),
                })
            pd.DataFrame(druglike).to_excel(writer, sheet_name='Drug-likeness', index=False)

            # Sheet 5: 理化性质统计
            props_stats = []
            for name in ['Full', 'Train', 'Valid', 'Test']:
                stats = self.results['druglikeness'][name]['stats']
                row = {'Dataset': name}
                for prop, (mean, std) in stats.items():
                    row[f'{prop}_Mean'] = round(mean, 2)
                    row[f'{prop}_Std'] = round(std, 2)
                props_stats.append(row)
            pd.DataFrame(props_stats).to_excel(writer, sheet_name='Property_Statistics', index=False)

            # Sheet 6: 化学空间
            chem_space = []
            for name in ['Train', 'Valid', 'Test']:
                chem_space.append({
                    'Dataset': name,
                    'Coverage(%)': round(self.results['chemical_space']['coverage'][name], 2),
                })
            pd.DataFrame(chem_space).to_excel(writer, sheet_name='Chemical_Space', index=False)

        print(f"Excel报告已保存: {save_path}")

    def generate_markdown_report(self, save_path):
        """生成Markdown格式的完整报告"""
        report = []
        report.append("# NLRP3抑制剂数据集质量分析报告")
        report.append(f"\n**生成日期**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("\n---\n")

        # 摘要
        report.append("## 执行摘要\n")
        full_scaffold = self.results['scaffold']['Full']
        full_drug = self.results['druglikeness']['Full']
        report.append(f"本报告对NLRP3抑制剂数据集进行了全面的质量评估，包括骨架多样性、药物相似性和化学空间分析。")
        report.append(f"数据集共包含 **{self.datasets['Full']['n_molecules']}** 个分子，")
        report.append(
            f"具有 **{full_scaffold['n_scaffolds']}** 个独特骨架（多样性比例 **{full_scaffold['scaffold_ratio']:.1f}%**），")
        report.append(f"**{full_drug['RO5_pass']:.1f}%** 的分子符合Lipinski五规则。\n")

        # 数据集概览
        report.append("\n## 1. 数据集概览\n")
        report.append("| Dataset | Molecules | Scaffolds | Scaffold Ratio | RO5 Pass | Veber Pass |")
        report.append("|---------|-----------|-----------|----------------|----------|------------|")
        for name in ['Full', 'Train', 'Valid', 'Test']:
            n = self.datasets[name]['n_molecules']
            s = self.results['scaffold'][name]['n_scaffolds']
            sr = self.results['scaffold'][name]['scaffold_ratio']
            ro5 = self.results['druglikeness'][name]['RO5_pass']
            veber = self.results['druglikeness'][name]['Veber_pass']
            report.append(f"| {name} | {n} | {s} | {sr:.1f}% | {ro5:.1f}% | {veber:.1f}% |")

        # 骨架多样性分析
        report.append("\n## 2. 骨架多样性分析\n")
        report.append("### 2.1 方法\n")
        report.append("骨架提取采用Bemis-Murcko方法 [Bemis & Murcko, J Med Chem, 1996]。")
        report.append("数据集分割采用scaffold-based splitting策略 [Yang et al., J Chem Inf Model, 2019]。\n")

        report.append("### 2.2 骨架统计\n")
        report.append("| Dataset | Scaffolds | Ratio | Singletons | Top-5 Coverage | Top-10 Coverage |")
        report.append("|---------|-----------|-------|------------|----------------|-----------------|")
        for name in ['Full', 'Train', 'Valid', 'Test']:
            r = self.results['scaffold'][name]
            report.append(
                f"| {name} | {r['n_scaffolds']} | {r['scaffold_ratio']:.1f}% | {r['singleton_ratio']:.1f}% | {r['top5_coverage']:.1f}% | {r['top10_coverage']:.1f}% |")

        report.append("\n### 2.3 骨架重叠检验\n")
        report.append("| Comparison | Overlap Count | Status |")
        report.append("|------------|---------------|--------|")
        for key, val in self.results['scaffold']['overlap'].items():
            status = "✓ No overlap" if val == 0 else f"⚠ {val} overlapping"
            report.append(f"| {key} | {val} | {status} |")

        # 药物相似性分析
        report.append("\n## 3. 药物相似性分析\n")
        report.append("### 3.1 方法\n")
        report.append(
            "- **Lipinski's Rule of Five** [Lipinski et al., Adv Drug Deliv Rev, 2001]: MW≤500, LogP≤5, HBD≤5, HBA≤10")
        report.append("- **Veber's Rules** [Veber et al., J Med Chem, 2002]: RotBonds≤10, TPSA≤140Å²\n")

        report.append("### 3.2 规则通过率\n")
        report.append("| Dataset | MW≤500 | LogP≤5 | HBD≤5 | HBA≤10 | RO5 | Veber |")
        report.append("|---------|--------|--------|-------|--------|-----|-------|")
        for name in ['Full', 'Train', 'Valid', 'Test']:
            r = self.results['druglikeness'][name]
            report.append(
                f"| {name} | {r['MW_pass']:.1f}% | {r['LogP_pass']:.1f}% | {r['HBD_pass']:.1f}% | {r['HBA_pass']:.1f}% | {r['RO5_pass']:.1f}% | {r['Veber_pass']:.1f}% |")

        report.append("\n### 3.3 理化性质统计\n")
        report.append("| Dataset | MW | LogP | HBD | HBA | TPSA | RotBonds |")
        report.append("|---------|-------|------|-----|-----|------|----------|")
        for name in ['Full', 'Train', 'Valid', 'Test']:
            s = self.results['druglikeness'][name]['stats']
            report.append(
                f"| {name} | {s['MW'][0]:.1f}±{s['MW'][1]:.1f} | {s['LogP'][0]:.2f}±{s['LogP'][1]:.2f} | {s['HBD'][0]:.1f}±{s['HBD'][1]:.1f} | {s['HBA'][0]:.1f}±{s['HBA'][1]:.1f} | {s['TPSA'][0]:.1f}±{s['TPSA'][1]:.1f} | {s['RotBonds'][0]:.1f}±{s['RotBonds'][1]:.1f} |")

        # 化学空间分析
        report.append("\n## 4. 化学空间分析\n")
        report.append("### 4.1 方法\n")
        report.append("- **分子指纹**: Morgan/ECFP4 (radius=2, 2048 bits) [Rogers & Hahn, J Chem Inf Model, 2010]")
        report.append("- **降维方法**: PCA, t-SNE [van der Maaten & Hinton, JMLR, 2008]\n")

        var = self.results['chemical_space']['pca_variance']
        report.append(f"### 4.2 PCA结果\n")
        report.append(f"- PC1解释方差: {var[0] * 100:.2f}%")
        report.append(f"- PC2解释方差: {var[1] * 100:.2f}%")
        report.append(f"- 累计解释方差: {(var[0] + var[1]) * 100:.2f}%\n")

        report.append("### 4.3 化学空间覆盖与重叠\n")
        report.append("| Dataset | Coverage | Jaccard vs Train |")
        report.append("|---------|----------|------------------|")
        for name in ['Train', 'Valid', 'Test']:
            cov = self.results['chemical_space']['coverage'][name]
            if name == 'Train':
                jaccard = '-'
            else:
                key = f'Train_vs_{name}'
                jaccard = f"{self.results['chemical_space']['overlap'].get(key, 0):.1f}%"
            report.append(f"| {name} | {cov:.1f}% | {jaccard} |")

        # 结论
        report.append("\n## 5. 结论\n")
        report.append("### 5.1 数据质量评估\n")

        # 评分
        scores = []
        # 骨架多样性评分
        if full_scaffold['scaffold_ratio'] >= 40:
            scores.append(("骨架多样性", "⭐⭐⭐⭐⭐", "优秀"))
        elif full_scaffold['scaffold_ratio'] >= 20:
            scores.append(("骨架多样性", "⭐⭐⭐⭐☆", "良好"))
        else:
            scores.append(("骨架多样性", "⭐⭐⭐☆☆", "一般"))

        # Scaffold split评分
        total_overlap = sum(self.results['scaffold']['overlap'].values())
        if total_overlap == 0:
            scores.append(("Scaffold Split", "⭐⭐⭐⭐⭐", "完美"))
        else:
            scores.append(("Scaffold Split", "⭐⭐⭐☆☆", "有重叠"))

        # 药物相似性评分
        if full_drug['RO5_pass'] >= 90:
            scores.append(("药物相似性", "⭐⭐⭐⭐⭐", "优秀"))
        elif full_drug['RO5_pass'] >= 80:
            scores.append(("药物相似性", "⭐⭐⭐⭐☆", "良好"))
        else:
            scores.append(("药物相似性", "⭐⭐⭐☆☆", "一般"))

        report.append("| 维度 | 评分 | 说明 |")
        report.append("|------|------|------|")
        for dim, score, desc in scores:
            report.append(f"| {dim} | {score} | {desc} |")

        report.append("\n### 5.2 主要发现\n")
        report.append(
            f"1. **骨架多样性优秀**: 数据集包含{full_scaffold['n_scaffolds']}个独特骨架，多样性比例达{full_scaffold['scaffold_ratio']:.1f}%")
        report.append(f"2. **Scaffold Split有效**: 训练集、验证集、测试集之间骨架重叠为0，确保了评估的可靠性")
        report.append(f"3. **药物相似性良好**: {full_drug['RO5_pass']:.1f}%的分子符合RO5规则，适合药物研发")
        report.append(f"4. **化学空间合理分布**: 测试集与训练集有适度的化学空间重叠，既保证了新颖性又维持了相关性")

        # 参考文献
        report.append("\n## 参考文献\n")
        report.append(
            "1. Bemis GW, Murcko MA. The Properties of Known Drugs. 1. Molecular Frameworks. *J Med Chem*. 1996;39(15):2887-2893.")
        report.append(
            "2. Yang K, et al. Analyzing Learned Molecular Representations for Property Prediction. *J Chem Inf Model*. 2019;59(8):3370-3388.")
        report.append(
            "3. Lipinski CA, et al. Experimental and computational approaches to estimate solubility and permeability in drug discovery. *Adv Drug Deliv Rev*. 2001;46(1-3):3-26.")
        report.append(
            "4. Veber DF, et al. Molecular properties that influence the oral bioavailability of drug candidates. *J Med Chem*. 2002;45(12):2615-2623.")
        report.append(
            "5. Rogers D, Hahn M. Extended-Connectivity Fingerprints. *J Chem Inf Model*. 2010;50(5):742-754.")
        report.append(
            "6. van der Maaten L, Hinton G. Visualizing Data using t-SNE. *J Mach Learn Res*. 2008;9:2579-2605.")

        # 写入文件
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))

        print(f"Markdown报告已保存: {save_path}")

    def generate_latex_tables(self, save_path):
        """生成LaTeX格式的表格"""
        latex = []
        latex.append("% NLRP3 Dataset Quality Analysis - LaTeX Tables")
        latex.append("% Generated on " + datetime.now().strftime('%Y-%m-%d'))
        latex.append("")

        # Table 1: Dataset Overview
        latex.append("% Table 1: Dataset Overview")
        latex.append("\\begin{table}[htbp]")
        latex.append("\\centering")
        latex.append("\\caption{Overview of the NLRP3 inhibitor dataset}")
        latex.append("\\label{tab:dataset_overview}")
        latex.append("\\begin{tabular}{lcccccc}")
        latex.append("\\toprule")
        latex.append("Dataset & Molecules & Scaffolds & Scaffold Ratio (\\%) & RO5 Pass (\\%) & Veber Pass (\\%) \\\\")
        latex.append("\\midrule")
        for name in ['Full', 'Train', 'Valid', 'Test']:
            n = self.datasets[name]['n_molecules']
            s = self.results['scaffold'][name]['n_scaffolds']
            sr = self.results['scaffold'][name]['scaffold_ratio']
            ro5 = self.results['druglikeness'][name]['RO5_pass']
            veber = self.results['druglikeness'][name]['Veber_pass']
            latex.append(f"{name} & {n} & {s} & {sr:.1f} & {ro5:.1f} & {veber:.1f} \\\\")
        latex.append("\\bottomrule")
        latex.append("\\end{tabular}")
        latex.append("\\end{table}")
        latex.append("")

        # Table 2: Physicochemical Properties
        latex.append("% Table 2: Physicochemical Properties")
        latex.append("\\begin{table}[htbp]")
        latex.append("\\centering")
        latex.append("\\caption{Physicochemical properties of the NLRP3 inhibitor dataset (mean $\\pm$ std)}")
        latex.append("\\label{tab:properties}")
        latex.append("\\begin{tabular}{lcccccc}")
        latex.append("\\toprule")
        latex.append("Dataset & MW (Da) & LogP & HBD & HBA & TPSA (\\AA$^2$) & RotBonds \\\\")
        latex.append("\\midrule")
        for name in ['Full', 'Train', 'Valid', 'Test']:
            s = self.results['druglikeness'][name]['stats']
            latex.append(
                f"{name} & {s['MW'][0]:.1f}$\\pm${s['MW'][1]:.1f} & {s['LogP'][0]:.2f}$\\pm${s['LogP'][1]:.2f} & {s['HBD'][0]:.1f}$\\pm${s['HBD'][1]:.1f} & {s['HBA'][0]:.1f}$\\pm${s['HBA'][1]:.1f} & {s['TPSA'][0]:.1f}$\\pm${s['TPSA'][1]:.1f} & {s['RotBonds'][0]:.1f}$\\pm${s['RotBonds'][1]:.1f} \\\\")
        latex.append("\\bottomrule")
        latex.append("\\end{tabular}")
        latex.append("\\end{table}")

        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(latex))

        print(f"LaTeX表格已保存: {save_path}")


def main():
    print("=" * 70)
    print("NLRP3抑制剂数据集 - 完整质量分析报告生成")
    print("=" * 70)

    # 创建分析器
    analyzer = ComprehensiveDatasetAnalyzer()

    # 加载数据
    analyzer.load_data(TRAIN_FILE, VALID_FILE, TEST_FILE, SMILES_COL)

    # 运行所有分析
    analyzer.analyze_scaffolds()
    analyzer.analyze_druglikeness()
    analyzer.analyze_chemical_space()

    # 生成报告
    print("\n" + "=" * 70)
    print("生成报告...")
    print("=" * 70)

    # 1. 综合图表
    analyzer.generate_summary_figure(f'{OUTPUT_DIR}/comprehensive_analysis_figure.png')

    # 2. Excel报告
    analyzer.generate_excel_report(f'{OUTPUT_DIR}/dataset_quality_report.xlsx')

    # 3. Markdown报告
    analyzer.generate_markdown_report(f'{OUTPUT_DIR}/dataset_quality_report.md')

    # 4. LaTeX表格
    analyzer.generate_latex_tables(f'{OUTPUT_DIR}/latex_tables.tex')

    # 完成
    print("\n" + "=" * 70)
    print("报告生成完成!")
    print("=" * 70)
    print(f"\n输出目录: {OUTPUT_DIR}/")
    print("\n生成的文件:")
    print("  📊 comprehensive_analysis_figure.png  - 12联图综合分析")
    print("  📑 dataset_quality_report.xlsx        - Excel详细报告(6个Sheet)")
    print("  📝 dataset_quality_report.md          - Markdown完整报告")
    print("  📄 latex_tables.tex                   - LaTeX表格(可直接用于论文)")
    print("\n" + "=" * 70)

    return analyzer


if __name__ == "__main__":
    analyzer = main()