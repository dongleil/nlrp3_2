#!/usr/bin/env python3
"""
1D/2D/3D方法对比演示脚本
========================

这个脚本用一个简单的例子展示三种方法的本质区别

运行: python compare_1d_2d_3d.py
"""

from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Draw
from rdkit.Chem import rdMolDescriptors
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 示例分子：布洛芬
SMILES = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
mol = Chem.MolFromSmiles(SMILES)

print("=" * 80)
print("🧬 分子: 布洛芬 (Ibuprofen)")
print(f"SMILES: {SMILES}")
print("=" * 80)

# ============================================================================
# 1D方法演示
# ============================================================================

print("\n" + "=" * 80)
print("📏 1D方法：标量分子属性")
print("=" * 80)
print("\n特点：只计算全局性质，不包含结构信息\n")

# 计算1D描述符
descriptors_1d = {
    '分子量 (MW)': Descriptors.MolWt(mol),
    '脂水分配系数 (logP)': Descriptors.MolLogP(mol),
    '氢键供体数': Descriptors.NumHDonors(mol),
    '氢键受体数': Descriptors.NumHAcceptors(mol),
    '拓扑极性表面积 (TPSA)': Descriptors.TPSA(mol),
    '可旋转键数': Descriptors.NumRotatableBonds(mol),
    '芳香环数': Descriptors.NumAromaticRings(mol),
    '重原子数': mol.GetNumHeavyAtoms(mol),
    '分子复杂度 (BertzCT)': Descriptors.BertzCT(mol)
}

print("1D特征（标量）:")
print("-" * 80)
for name, value in descriptors_1d.items():
    print(f"  {name:<30} = {value:>8.2f}")

print("\n💡 解释:")
print("  - 这些是'标量'属性，每个分子一个值")
print("  - ❌ 没有告诉我们哪些原子相连")
print("  - ❌ 不知道分子的形状")
print("  - ✅ 计算极快（毫秒级）")
print("  - ✅ 适合百万级分子库初筛")

# ============================================================================
# 2D方法演示
# ============================================================================

print("\n" + "=" * 80)
print("🕸️  2D方法：拓扑结构（原子连接性）")
print("=" * 80)
print("\n特点：知道哪些原子相连，但不知道空间排列\n")

# 方法1: ECFP4指纹（拓扑编码）
print("方法1: ECFP4拓扑指纹")
print("-" * 80)
ecfp4 = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
ecfp4_arr = np.array(ecfp4)

print(f"  指纹长度: {len(ecfp4_arr)} 位")
print(f"  激活位数: {ecfp4_arr.sum()} 位")
print(f"  前20位: {ecfp4_arr[:20].tolist()}")
print("\n  编码原理:")
print("    1. 从每个原子出发")
print("    2. 扩展到半径2的邻域（因此叫'圆形指纹'）")
print("    3. 哈希编码每个子结构片段")
print("\n  示例邻域:")

# 显示部分原子的邻域
for atom in mol.GetAtoms()[:3]:
    idx = atom.GetIdx()
    symbol = atom.GetSymbol()
    neighbors = [a.GetSymbol() for a in atom.GetNeighbors()]
    print(f"    原子{idx}({symbol})的邻居: {neighbors}")

print("\n方法2: 分子图表示（GNN使用）")
print("-" * 80)

# 构建拓扑图
nodes = []
edges = []

for atom in mol.GetAtoms():
    nodes.append({
        'index': atom.GetIdx(),
        'symbol': atom.GetSymbol(),
        'atomic_num': atom.GetAtomicNum(),
        'degree': atom.GetDegree()
    })

for bond in mol.GetBonds():
    edges.append({
        'from': bond.GetBeginAtomIdx(),
        'to': bond.GetEndAtomIdx(),
        'type': str(bond.GetBondType())
    })

print(f"  节点数: {len(nodes)} (原子)")
print(f"  边数: {len(edges)} (化学键)")
print("\n  前5个节点:")
for node in nodes[:5]:
    print(f"    {node}")
print("\n  前5条边:")
for edge in edges[:5]:
    print(f"    {edge}")

print("\n💡 解释:")
print("  - ✅ 知道原子连接关系（拓扑图）")
print("  - ✅ 可以识别子结构模式")
print("  - ❌ 不知道键角（C-C-O的角度是多少？）")
print("  - ❌ 不知道立体构型（R还是S？）")
print("  - ⚡ 计算适中（秒级）")

# ============================================================================
# 3D方法演示
# ============================================================================

print("\n" + "=" * 80)
print("🌐 3D方法：空间构象（真实的三维几何）")
print("=" * 80)
print("\n特点：包含原子的真实空间坐标\n")

# 生成3D构象
mol_3d = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol_3d, randomSeed=42)
AllChem.MMFFOptimizeMolecule(mol_3d)

print("步骤1: 生成3D构象")
print("-" * 80)
print("  ✓ 添加氢原子")
print("  ✓ 嵌入3D坐标")
print("  ✓ 能量最小化（MMFF力场）")

# 提取3D坐标
conf = mol_3d.GetConformer()
coords_3d = []

print("\n步骤2: 提取原子坐标")
print("-" * 80)
print(f"  {'原子':<5} {'符号':<6} {'X':>8} {'Y':>8} {'Z':>8}")
print("  " + "-" * 38)

for i, atom in enumerate(mol_3d.GetAtoms()[:5]):  # 只显示前5个
    pos = conf.GetAtomPosition(i)
    coords_3d.append([pos.x, pos.y, pos.z])
    print(f"  {i:<5} {atom.GetSymbol():<6} {pos.x:>8.3f} {pos.y:>8.3f} {pos.z:>8.3f}")

coords_3d = np.array(coords_3d)

print("\n步骤3: 计算3D几何特征")
print("-" * 80)

# 计算距离矩阵（前5个原子）
distances = []
for i in range(min(5, len(coords_3d))):
    for j in range(i + 1, min(5, len(coords_3d))):
        dist = np.linalg.norm(coords_3d[i] - coords_3d[j])
        distances.append((i, j, dist))

print("  原子间距离（Å）:")
for i, j, dist in distances[:8]:  # 只显示前8对
    atom_i = mol_3d.GetAtomWithIdx(i).GetSymbol()
    atom_j = mol_3d.GetAtomWithIdx(j).GetSymbol()
    print(f"    {atom_i}{i} -- {atom_j}{j}: {dist:.3f}")

# 计算一些3D描述符
print("\n  3D形状描述符:")
try:
    # 主惯性矩（分子形状指标）
    from rdkit.Chem import rdMolDescriptors

    pmi = rdMolDescriptors.CalcPMI1(mol_3d), rdMolDescriptors.CalcPMI2(mol_3d), rdMolDescriptors.CalcPMI3(mol_3d)
    print(f"    主惯性矩 PMI: {pmi[0]:.2f}, {pmi[1]:.2f}, {pmi[2]:.2f}")

    # 形状指标
    npr1 = rdMolDescriptors.CalcNPR1(mol_3d)
    npr2 = rdMolDescriptors.CalcNPR2(mol_3d)
    print(f"    归一化惯性比 NPR1: {npr1:.3f}")
    print(f"    归一化惯性比 NPR2: {npr2:.3f}")

    # 形状分类
    if npr1 < 0.5 and npr2 < 0.5:
        shape = "棒状 (rod-like)"
    elif npr1 > 0.5 and npr2 > 0.5:
        shape = "球状 (sphere-like)"
    else:
        shape = "盘状 (disc-like)"
    print(f"    分子形状: {shape}")
except Exception as e:
    print(f"    (无法计算部分3D描述符: {e})")

print("\n💡 解释:")
print("  - ✅ 完整的三维几何信息")
print("  - ✅ 可以区分R/S立体异构体")
print("  - ✅ 可以区分顺反异构体")
print("  - ✅ 考虑构象柔性")
print("  - ✅ 适合分子对接打分")
print("  - ❌ 构象生成耗时（分钟级）")
print("  - ❌ 不适合超大规模筛选")

# ============================================================================
# 可视化对比
# ============================================================================

print("\n" + "=" * 80)
print("📊 三种方法的对比总结")
print("=" * 80)

comparison = """
┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
│                  │       1D方法     │      2D方法      │      3D方法      │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ 信息内容         │  标量属性        │   拓扑结构       │   空间构象       │
│                  │  (MW, logP等)    │  (原子连接性)    │  (3D坐标)        │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ 知道原子组成     │       ✓          │       ✓          │       ✓          │
│ 知道原子连接     │       ✗          │       ✓          │       ✓          │
│ 知道键角         │       ✗          │       ✗          │       ✓          │
│ 知道立体化学     │       ✗          │       △*         │       ✓          │
│ 区分构象异构体   │       ✗          │       ✗          │       ✓          │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ 计算速度         │   ⚡⚡⚡          │      🚀🚀        │       🐢         │
│ (分子/秒)        │    ~1000         │      ~100        │      ~0.1        │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ 预期AUC          │   0.75-0.85      │    0.85-0.92     │    0.90-0.95     │
│ 适用规模         │    百万级        │     十万级       │     千-万级      │
│ GPU需求          │       ✗          │    可选(GNN)     │       ✓          │
└──────────────────┴──────────────────┴──────────────────┴──────────────────┘

* 2D方法可以编码部分立体化学信息（如在SMILES中用@表示），但不如3D完整
"""

print(comparison)

print("\n🎯 推荐策略:")
print("  1. 超大规模初筛（100万+）→ 1D方法")
print("  2. 中等规模筛选（10万）  → 2D指纹 + 传统ML")
print("  3. 高精度筛选（1万）     → 2D-GNN")
print("  4. 最终验证（1000）      → 3D方法")

print("\n🔬 核心区别:")
print("  维度指的是'分子信息的空间复杂度'，而非'数据结构的维度'！")
print("\n  • 1D = 全局性质（不知道结构）")
print("  • 2D = 拓扑结构（知道连接，不知道几何）")
print("  • 3D = 空间几何（完整信息）")

print("\n" + "=" * 80)
print("✅ 演示完成！")
print("=" * 80)

# 尝试可视化（如果环境支持）
try:
    # 绘制2D结构
    img = Draw.MolToImage(mol, size=(400, 400))

    # 保存
    img.save('/tmp/molecule_2d.png')
    print(f"\n💾 2D结构图已保存: /tmp/molecule_2d.png")

    # 如果要显示3D（需要3D环境）
    # 这里省略3D可视化代码

except Exception as e:
    print(f"\n⚠️  无法生成可视化: {e}")

print("\n💡 提示:")
print("  要真正理解三种方法的区别，请:")
print("  1. 运行 stage0_1d_descriptors.py   - 体验1D方法")
print("  2. 运行 stage1_2d_fingerprints.py  - 体验2D指纹")
print("  3. 运行 stage2_2d_gnn.py           - 体验2D-GNN")
print("  4. 运行 stage3_3d_conformers.py    - 体验3D方法")
print("\n  然后对比它们的性能和速度！")