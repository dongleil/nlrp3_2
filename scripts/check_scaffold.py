"""
分子骨架多样性分析与Lipinski五规则验证
用于验证训练集、验证集、测试集的分子多样性
输出符合论文标准的图表

依赖安装: pip install rdkit pandas numpy matplotlib seaborn scipy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置论文级别的图表样式
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'Arial',
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 1.2,
})

# ============== 1. 数据加载函数 ==============
def load_molecules(file_path, smiles_col='SMILES'):
    """从CSV/TXT文件加载分子SMILES"""
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
        smiles_list = df[smiles_col].tolist()
    else:  # txt文件，每行一个SMILES
        with open(file_path, 'r') as f:
            smiles_list = [line.strip() for line in f if line.strip()]
    return smiles_list

def smiles_to_mol(smiles_list):
    """将SMILES转换为RDKit分子对象"""
    mols = []
    valid_smiles = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
            valid_smiles.append(smi)
    print(f"有效分子: {len(mols)}/{len(smiles_list)} ({100*len(mols)/len(smiles_list):.1f}%)")
    return mols, valid_smiles

# ============== 2. 骨架多样性分析 ==============
def get_murcko_scaffold(mol, generic=False):
    """提取Murcko骨架"""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            core = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(core)
    except:
        return None

def analyze_scaffold_diversity(mols, name="Dataset"):
    """分析骨架多样性"""
    scaffolds = []
    generic_scaffolds = []

    for mol in mols:
        scaf = get_murcko_scaffold(mol, generic=False)
        gen_scaf = get_murcko_scaffold(mol, generic=True)
        if scaf:
            scaffolds.append(scaf)
        if gen_scaf:
            generic_scaffolds.append(gen_scaf)

    # 统计指标
    n_mols = len(mols)
    n_scaffolds = len(set(scaffolds))
    n_generic = len(set(generic_scaffolds))

    scaffold_counts = Counter(scaffolds)
    top_10 = scaffold_counts.most_common(10)

    # 计算多样性指标
    scaffold_ratio = n_scaffolds / n_mols if n_mols > 0 else 0
    generic_ratio = n_generic / n_mols if n_mols > 0 else 0

    # 单例骨架（只出现一次的骨架）
    singletons = sum(1 for c in scaffold_counts.values() if c == 1)
    singleton_ratio = singletons / n_scaffolds if n_scaffolds > 0 else 0

    results = {
        'name': name,
        'n_molecules': n_mols,
        'n_scaffolds': n_scaffolds,
        'n_generic_scaffolds': n_generic,
        'scaffold_ratio': scaffold_ratio,
        'generic_ratio': generic_ratio,
        'singleton_scaffolds': singletons,
        'singleton_ratio': singleton_ratio,
        'top_10_scaffolds': top_10,
        'scaffold_counts': scaffold_counts,
        'scaffolds': scaffolds
    }

    return results

def calculate_internal_diversity(mols, n_samples=1000):
    """计算内部多样性（基于Tanimoto距离）"""
    if len(mols) > n_samples:
        mols = np.random.choice(mols, n_samples, replace=False)

    fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) for mol in mols]

    similarities = []
    for i in range(len(fps)):
        for j in range(i+1, min(i+100, len(fps))):  # 采样计算
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            similarities.append(sim)

    avg_similarity = np.mean(similarities)
    internal_diversity = 1 - avg_similarity

    return internal_diversity, similarities

# ============== 3. Lipinski五规则验证 ==============
def calculate_lipinski_properties(mol):
    """计算Lipinski五规则相关属性"""
    props = {
        'MW': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'HBD': Descriptors.NumHDonors(mol),
        'HBA': Descriptors.NumHAcceptors(mol),
        'RotBonds': Descriptors.NumRotatableBonds(mol),
        'TPSA': Descriptors.TPSA(mol),
        'nRings': Descriptors.RingCount(mol),
        'nHeavyAtoms': Descriptors.HeavyAtomCount(mol)
    }
    return props

def check_lipinski_rules(props):
    """检查是否符合Lipinski五规则"""
    violations = 0
    rules = {
        'MW <= 500': props['MW'] <= 500,
        'LogP <= 5': props['LogP'] <= 5,
        'HBD <= 5': props['HBD'] <= 5,
        'HBA <= 10': props['HBA'] <= 10,
        'RotBonds <= 10': props['RotBonds'] <= 10  # 扩展规则
    }
    violations = sum(1 for v in list(rules.values())[:4] if not v)  # 只计算前4条
    return violations, rules

def analyze_lipinski(mols, name="Dataset"):
    """分析数据集的Lipinski规则符合情况"""
    all_props = []
    violations_count = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    rule_pass = {'MW <= 500': 0, 'LogP <= 5': 0, 'HBD <= 5': 0, 'HBA <= 10': 0, 'RotBonds <= 10': 0}

    for mol in mols:
        props = calculate_lipinski_properties(mol)
        all_props.append(props)
        violations, rules = check_lipinski_rules(props)
        violations_count[violations] += 1
        for rule, passed in rules.items():
            if passed:
                rule_pass[rule] += 1

    df_props = pd.DataFrame(all_props)
    n_mols = len(mols)

    # 计算通过率
    pass_rate = {k: v/n_mols*100 for k, v in rule_pass.items()}
    ro5_pass = (violations_count[0] + violations_count[1]) / n_mols * 100  # 允许1个violation

    results = {
        'name': name,
        'n_molecules': n_mols,
        'properties_df': df_props,
        'violations_count': violations_count,
        'rule_pass_rate': pass_rate,
        'ro5_pass_rate': ro5_pass,
        'stats': df_props.describe()
    }

    return results

# ============== 4. 可视化函数 ==============
def plot_scaffold_diversity_comparison(results_list, save_path='scaffold_diversity.png'):
    """绘制骨架多样性对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    names = [r['name'] for r in results_list]
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    # (a) 骨架数量对比
    ax1 = axes[0]
    x = np.arange(len(names))
    width = 0.35
    bars1 = ax1.bar(x - width/2, [r['n_scaffolds'] for r in results_list], width,
                    label='Murcko Scaffolds', color=colors[0], edgecolor='black', linewidth=1)
    bars2 = ax1.bar(x + width/2, [r['n_generic_scaffolds'] for r in results_list], width,
                    label='Generic Scaffolds', color=colors[1], edgecolor='black', linewidth=1)
    ax1.set_ylabel('Number of Unique Scaffolds')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.legend(frameon=False)
    ax1.set_title('(a) Scaffold Count')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # 添加数值标签
    for bar in bars1:
        ax1.annotate(f'{int(bar.get_height())}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax1.annotate(f'{int(bar.get_height())}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9)

    # (b) 骨架比例
    ax2 = axes[1]
    scaffold_ratios = [r['scaffold_ratio']*100 for r in results_list]
    generic_ratios = [r['generic_ratio']*100 for r in results_list]

    bars1 = ax2.bar(x - width/2, scaffold_ratios, width, label='Scaffold Ratio',
                    color=colors[0], edgecolor='black', linewidth=1)
    bars2 = ax2.bar(x + width/2, generic_ratios, width, label='Generic Ratio',
                    color=colors[1], edgecolor='black', linewidth=1)
    ax2.set_ylabel('Scaffold Ratio (%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.legend(frameon=False)
    ax2.set_title('(b) Scaffold Diversity Ratio')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    for bar in bars1:
        ax2.annotate(f'{bar.get_height():.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=9)

    # (c) Top-10骨架分布（堆叠）
    ax3 = axes[2]
    for i, r in enumerate(results_list):
        counts = [c for _, c in r['top_10_scaffolds']]
        cumsum = np.cumsum(counts) / r['n_molecules'] * 100
        ax3.plot(range(1, len(cumsum)+1), cumsum, 'o-', color=colors[i],
                label=r['name'], linewidth=2, markersize=6)

    ax3.set_xlabel('Top-N Scaffolds')
    ax3.set_ylabel('Cumulative Coverage (%)')
    ax3.set_title('(c) Top Scaffold Coverage')
    ax3.legend(frameon=False)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.set_xticks(range(1, 11))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"图片已保存: {save_path}")

def plot_lipinski_analysis(results_list, save_path='lipinski_analysis.png'):
    """绘制Lipinski规则分析图"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    colors = ['#3498db', '#e74c3c', '#2ecc71']

    # (a) 各规则通过率
    ax1 = axes[0, 0]
    rules = ['MW ≤ 500', 'LogP ≤ 5', 'HBD ≤ 5', 'HBA ≤ 10', 'RotBonds ≤ 10']
    x = np.arange(len(rules))
    width = 0.25

    for i, r in enumerate(results_list):
        rates = list(r['rule_pass_rate'].values())
        ax1.bar(x + i*width, rates, width, label=r['name'], color=colors[i],
                edgecolor='black', linewidth=1)

    ax1.set_ylabel('Pass Rate (%)')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(rules, rotation=45, ha='right')
    ax1.legend(frameon=False)
    ax1.set_title('(a) Rule-wise Pass Rate')
    ax1.set_ylim([0, 105])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.axhline(y=100, color='gray', linestyle='--', alpha=0.5)

    # (b) Violations分布
    ax2 = axes[0, 1]
    x = np.arange(5)
    for i, r in enumerate(results_list):
        violations = [r['violations_count'][v]/r['n_molecules']*100 for v in range(5)]
        ax2.bar(x + i*width, violations, width, label=r['name'], color=colors[i],
                edgecolor='black', linewidth=1)

    ax2.set_xlabel('Number of Violations')
    ax2.set_ylabel('Percentage (%)')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(['0', '1', '2', '3', '4'])
    ax2.legend(frameon=False)
    ax2.set_title('(b) Lipinski Violations Distribution')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # (c) RO5通过率
    ax3 = axes[0, 2]
    ro5_rates = [r['ro5_pass_rate'] for r in results_list]
    names = [r['name'] for r in results_list]
    bars = ax3.bar(names, ro5_rates, color=colors[:len(results_list)], edgecolor='black', linewidth=1)
    ax3.set_ylabel('RO5 Pass Rate (%)')
    ax3.set_title('(c) Rule of Five Compliance')
    ax3.set_ylim([0, 105])
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.axhline(y=90, color='gray', linestyle='--', alpha=0.5, label='90% threshold')

    for bar, rate in zip(bars, ro5_rates):
        ax3.annotate(f'{rate:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     ha='center', va='bottom', fontsize=11, fontweight='bold')

    # (d-f) 属性分布图
    properties = [('MW', 'Molecular Weight (Da)', 500),
                  ('LogP', 'LogP', 5),
                  ('HBD', 'H-Bond Donors', 5)]

    for idx, (prop, label, threshold) in enumerate(properties):
        ax = axes[1, idx]
        for i, r in enumerate(results_list):
            data = r['properties_df'][prop]
            ax.hist(data, bins=50, alpha=0.6, label=r['name'], color=colors[i],
                   edgecolor='white', linewidth=0.5)

        ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold ({threshold})')
        ax.set_xlabel(label)
        ax.set_ylabel('Frequency')
        ax.set_title(f'({chr(100+idx)}) {label} Distribution')
        ax.legend(frameon=False, loc='upper right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"图片已保存: {save_path}")

def plot_property_violin(results_list, save_path='property_violin.png'):
    """绘制属性小提琴图"""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    properties = ['MW', 'LogP', 'HBD', 'HBA', 'TPSA', 'RotBonds']
    labels = ['Molecular Weight', 'LogP', 'H-Bond Donors',
              'H-Bond Acceptors', 'TPSA (Ų)', 'Rotatable Bonds']
    thresholds = [500, 5, 5, 10, 140, 10]
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    for idx, (prop, label, thresh) in enumerate(zip(properties, labels, thresholds)):
        ax = axes[idx//3, idx%3]

        data_list = []
        names = []
        for r in results_list:
            data_list.append(r['properties_df'][prop].values)
            names.append(r['name'])

        parts = ax.violinplot(data_list, positions=range(len(results_list)),
                             showmeans=True, showmedians=True)

        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)

        ax.axhline(y=thresh, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_ylabel(label)
        ax.set_title(f'{label}')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"图片已保存: {save_path}")

def generate_summary_table(scaffold_results, lipinski_results, save_path='summary_table.csv'):
    """生成汇总统计表"""
    summary = []

    for scaf, lip in zip(scaffold_results, lipinski_results):
        row = {
            'Dataset': scaf['name'],
            'N_Molecules': scaf['n_molecules'],
            'N_Scaffolds': scaf['n_scaffolds'],
            'N_Generic_Scaffolds': scaf['n_generic_scaffolds'],
            'Scaffold_Ratio (%)': f"{scaf['scaffold_ratio']*100:.2f}",
            'Singleton_Ratio (%)': f"{scaf['singleton_ratio']*100:.2f}",
            'RO5_Pass_Rate (%)': f"{lip['ro5_pass_rate']:.2f}",
            'MW_Mean': f"{lip['stats']['MW']['mean']:.1f}",
            'MW_Std': f"{lip['stats']['MW']['std']:.1f}",
            'LogP_Mean': f"{lip['stats']['LogP']['mean']:.2f}",
            'LogP_Std': f"{lip['stats']['LogP']['std']:.2f}",
            'HBD_Mean': f"{lip['stats']['HBD']['mean']:.2f}",
            'HBA_Mean': f"{lip['stats']['HBA']['mean']:.2f}",
        }
        summary.append(row)

    df = pd.DataFrame(summary)
    df.to_csv(save_path, index=False)
    print(f"\n汇总表已保存: {save_path}")
    print("\n" + "="*80)
    print("统计汇总表 (Summary Statistics)")
    print("="*80)
    print(df.to_string(index=False))
    return df

# ============== 5. 主函数 ==============
def main():
    """主函数 - 修改文件路径后运行"""

    # ========== 配置文件路径 ==========
    # 方式1: 从文件加载
    # train_file = 'data/train.csv'  # 或 train.txt
    # valid_file = 'data/valid.csv'
    # test_file = 'data/test.csv'
    # smiles_col = 'SMILES'  # CSV中SMILES列的名称

    # 方式2: 直接提供SMILES列表（示例数据）
    train_smiles = [
        'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
        'CC(C)Cc1ccc(cc1)C(C)C(=O)O',  # Ibuprofen
        'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',  # Caffeine
        'CC(=O)Nc1ccc(O)cc1',  # Paracetamol
        'c1ccc2c(c1)ccc1ccccc12',  # Phenanthrene
        'c1ccc(cc1)c2ccccc2',  # Biphenyl
        'CCO',  # Ethanol
        'c1ccc(cc1)N',  # Aniline
        'CC(C)NCC(O)c1ccc(O)c(O)c1',  # Isoproterenol
        'CN(C)CCCN1c2ccccc2Sc3ccc(Cl)cc13',  # Chlorpromazine
        'COc1ccc2nc(nc3ccc(OC)cc23)N4CCN(C)CC4',  # Example drug 1
        'CC(=O)OCC(=O)[C@]1(O)CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)[C@H]3[C@@H](O)C[C@@]12C',
    ] * 50  # 扩展示例数据

    valid_smiles = [
        'COc1ccc2[nH]cc(CCNC(C)=O)c2c1',  # Melatonin
        'CC12CCC(=O)C=C1CCC1C2CCC2(C)C(O)CCC12',  # Testosterone
        'CN1C2CCC1C(C(=O)OC)C(OC(=O)c1ccccc1)C2',  # Cocaine
        'CC(C)(C)NCC(O)c1ccc(O)c(CO)c1',  # Salbutamol
    ] * 30

    test_smiles = [
        'CC(=O)OCC(=O)[C@@]1(O)CCC2C3CCC4=CC(=O)CCC4(C)C3C(O)CC21C',
        'COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC',
        'Cn1c(=O)c2c(ncn2C)n(C)c1=O',  # Theophylline
    ] * 30

    # ========== 加载数据 ==========
    print("="*80)
    print("分子骨架多样性与Lipinski规则验证分析")
    print("="*80)

    # 如果从文件加载，使用以下代码:
    # train_smiles = load_molecules(train_file, smiles_col)
    # valid_smiles = load_molecules(valid_file, smiles_col)
    # test_smiles = load_molecules(test_file, smiles_col)

    print("\n[1] 加载并验证分子...")
    train_mols, train_valid = smiles_to_mol(train_smiles)
    valid_mols, valid_valid = smiles_to_mol(valid_smiles)
    test_mols, test_valid = smiles_to_mol(test_smiles)

    # ========== 骨架多样性分析 ==========
    print("\n[2] 分析骨架多样性...")
    scaffold_train = analyze_scaffold_diversity(train_mols, "Train")
    scaffold_valid = analyze_scaffold_diversity(valid_mols, "Valid")
    scaffold_test = analyze_scaffold_diversity(test_mols, "Test")
    scaffold_results = [scaffold_train, scaffold_valid, scaffold_test]

    # 打印骨架多样性结果
    print("\n" + "-"*60)
    print("骨架多样性统计:")
    print("-"*60)
    for r in scaffold_results:
        print(f"\n{r['name']} Set:")
        print(f"  分子总数: {r['n_molecules']}")
        print(f"  Murcko骨架数: {r['n_scaffolds']}")
        print(f"  Generic骨架数: {r['n_generic_scaffolds']}")
        print(f"  骨架多样性比例: {r['scaffold_ratio']*100:.2f}%")
        print(f"  单例骨架比例: {r['singleton_ratio']*100:.2f}%")

    # ========== Lipinski规则分析 ==========
    print("\n[3] 分析Lipinski五规则...")
    lipinski_train = analyze_lipinski(train_mols, "Train")
    lipinski_valid = analyze_lipinski(valid_mols, "Valid")
    lipinski_test = analyze_lipinski(test_mols, "Test")
    lipinski_results = [lipinski_train, lipinski_valid, lipinski_test]

    # 打印Lipinski规则结果
    print("\n" + "-"*60)
    print("Lipinski五规则统计:")
    print("-"*60)
    for r in lipinski_results:
        print(f"\n{r['name']} Set:")
        print(f"  RO5通过率 (≤1 violation): {r['ro5_pass_rate']:.2f}%")
        print(f"  各规则通过率:")
        for rule, rate in r['rule_pass_rate'].items():
            print(f"    {rule}: {rate:.1f}%")

    # ========== 生成图表 ==========
    print("\n[4] 生成论文级别图表...")

    # 图1: 骨架多样性对比
    plot_scaffold_diversity_comparison(scaffold_results, 'scaffold_diversity.png')

    # 图2: Lipinski规则分析
    plot_lipinski_analysis(lipinski_results, 'lipinski_analysis.png')

    # 图3: 属性小提琴图
    plot_property_violin(lipinski_results, 'property_violin.png')

    # ========== 生成汇总表 ==========
    print("\n[5] 生成汇总统计表...")
    summary_df = generate_summary_table(scaffold_results, lipinski_results, 'summary_table.csv')

    print("\n" + "="*80)
    print("分析完成! 生成的文件:")
    print("  - scaffold_diversity.png  (骨架多样性对比图)")
    print("  - lipinski_analysis.png   (Lipinski规则分析图)")
    print("  - property_violin.png     (属性分布小提琴图)")
    print("  - summary_table.csv       (汇总统计表)")
    print("="*80)

if __name__ == "__main__":
    main()