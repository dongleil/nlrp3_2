# 📦 NLRP3完整项目包 - 安装指南

## 📋 包含内容

本压缩包包含完整的NLRP3抑制剂筛选系统，共14个文件：

### 🐍 Python脚本（5个）

1. **unified_experiment_manager.py** (15KB) - ⭐ 核心实验管理器
2. **stage1_perfect_experiment.py** (21KB) - Stage 1: 1D分子指纹
3. **stage2_gnn_experiment.py** (24KB) - Stage 2: 2D图神经网络
4. **stage3_3d_experiment.py** (22KB) - Stage 3: 3D构象特征
5. **experiment_comparator.py** (11KB) - 实验对比工具

### 📚 文档（7个）

6. **README.md** (8KB) - 项目总览
7. **QUICK_START.md** (7KB) - 快速启动
8. **QUICK_REFERENCE.md** (2KB) - 一页纸速查
9. **PERFECT_FRAMEWORK_GUIDE.md** (11KB) - 详细指南
10. **ARCHITECTURE_DESIGN.md** (12KB) - 架构设计
11. **DEPLOYMENT_CHECKLIST.md** (10KB) - 部署检查
12. **DELIVERY_SUMMARY.md** (11KB) - 交付总结

### ⚙️ 配置文件（2个）

13. **requirements.txt** (2KB) - Python依赖
14. **config.json** (3KB) - 项目配置

**总大小**: ~105KB

---

## 🚀 快速安装（3步）

### Step 1: 解压文件

```bash
# Windows
# 直接右键解压缩到项目目录

# Linux/Mac
unzip NLRP3_Complete_Package.zip
cd NLRP3_Complete_Package
```

### Step 2: 安装依赖

#### 方案A：最小安装（仅Stage 1）

```bash
# 安装基础包
pip install numpy pandas scikit-learn xgboost lightgbm matplotlib seaborn

# 安装RDKit（化学信息学库）
conda install -c conda-forge rdkit
# 或
pip install rdkit
```

#### 方案B：完整安装（所有Stage）

```bash
# 安装所有依赖
pip install -r requirements.txt

# 安装RDKit
conda install -c conda-forge rdkit

# 安装PyTorch（CPU版）
pip install torch

# 安装PyTorch Geometric
pip install torch-geometric
```

#### 方案C：GPU加速版

```bash
# 基础包
pip install numpy pandas scikit-learn xgboost lightgbm matplotlib seaborn

# RDKit
conda install -c conda-forge rdkit

# PyTorch GPU版（CUDA 11.8）
pip install torch --index-url https://download.pytorch.org/whl/cu118

# PyTorch Geometric
pip install torch-geometric
```

### Step 3: 准备数据

```bash
# 创建数据目录
mkdir -p data/processed

# 将你的数据文件放入
# data/processed/nlrp3_labeled_data.csv
```

**数据格式要求**：
- CSV格式
- 必须包含列：`smiles` (或SMILES) 和 `label` (或activity)
- Label: 0=非活性，1=活性

---

## ✅ 验证安装

运行以下命令验证安装：

```python
# test_installation.py
import numpy as np
import pandas as pd
import sklearn
import xgboost
import lightgbm
from rdkit import Chem
import matplotlib.pyplot as plt

print("✅ NumPy:", np.__version__)
print("✅ Pandas:", pd.__version__)
print("✅ scikit-learn:", sklearn.__version__)
print("✅ XGBoost:", xgboost.__version__)
print("✅ LightGBM:", lightgbm.__version__)
print("✅ RDKit:", Chem.rdBase.rdkitVersion)
print("✅ Matplotlib:", plt.matplotlib.__version__)

# 测试RDKit
mol = Chem.MolFromSmiles("CCO")
if mol:
    print("✅ RDKit工作正常")

print("\n🎉 所有基础包安装成功！")

# 可选：测试深度学习包
try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
    print(f"   CUDA可用: {torch.cuda.is_available()}")
except:
    print("⚠️  PyTorch未安装（Stage 2/3需要）")

try:
    import torch_geometric
    print(f"✅ PyTorch Geometric: {torch_geometric.__version__}")
except:
    print("⚠️  PyTorch Geometric未安装（Stage 2/3需要）")
```

运行验证：

```bash
python test_installation.py
```

---

## 🎯 第一次运行

### 运行Stage 1

```bash
# 确保数据文件存在
ls data/processed/nlrp3_labeled_data.csv

# 运行实验
python stage1_perfect_experiment.py
```

**预期输出**：
```
🚀 STAGE 1: 1D FINGERPRINT COMPARISON EXPERIMENT
✅ Created experiment directory: Exp001_Stage1_1D_MultiFingerprint_...
📊 LOADING DATA
✅ Loaded 2521 molecules
...
🏆 BEST MODEL
Model: LightGBM
Fingerprint: ECFP4
Test ROC-AUC: 0.9548
✅ EXPERIMENT COMPLETED
```

### 查看结果

```bash
# 查看实验摘要
python experiment_comparator.py --summary

# 生成对比报告
python experiment_comparator.py --report
```

---

## 📁 项目结构设置

完整的项目结构应该是：

```
D:\dll\NLRP3_Screening_Project\          # 或你的项目目录
│
├── unified_experiment_manager.py        # 从包中解压的文件
├── stage1_perfect_experiment.py
├── stage2_gnn_experiment.py
├── stage3_3d_experiment.py
├── experiment_comparator.py
├── requirements.txt
├── config.json
├── README.md
├── QUICK_START.md
├── ... (其他文档)
│
├── data/                                # 需要手动创建
│   └── processed/
│       └── nlrp3_labeled_data.csv      # 你的数据
│
└── results/                             # 自动创建
    └── training_experiments/
        ├── .experiment_counter
        └── Exp001_...
```

---

## 🔧 常见问题

### Q1: RDKit安装失败

**问题**：`pip install rdkit` 失败

**解决**：
```bash
# 使用conda安装（推荐）
conda install -c conda-forge rdkit

# 或使用预编译wheel
pip install rdkit-pypi
```

### Q2: PyTorch Geometric安装失败

**问题**：版本不兼容

**解决**：
```bash
# 先安装PyTorch
pip install torch

# 查看PyTorch版本
python -c "import torch; print(torch.__version__)"

# 访问 https://pytorch-geometric.readthedocs.io/
# 根据PyTorch版本安装对应的PyG
```

### Q3: 找不到数据文件

**错误**：`FileNotFoundError: data/processed/nlrp3_labeled_data.csv`

**解决**：
```bash
# 创建目录
mkdir -p data/processed

# 复制你的数据文件
cp /path/to/your/data.csv data/processed/nlrp3_labeled_data.csv
```

### Q4: 内存不足

**问题**：训练时内存溢出

**解决**：
- 减少batch_size
- 减少模型数量
- 使用数据集的子集进行测试

---

## 🎓 学习路径

### 新手路径

1. 阅读 **QUICK_REFERENCE.md** (1分钟)
2. 阅读 **QUICK_START.md** (5分钟)  
3. 运行 **Stage 1** (10分钟)
4. 查看结果 (5分钟)

### 进阶路径

1. 阅读 **PERFECT_FRAMEWORK_GUIDE.md**
2. 理解 **ARCHITECTURE_DESIGN.md**
3. 运行 **Stage 2和3**
4. 自定义修改配置

### 专家路径

1. 研究源代码
2. 修改超参数
3. 添加新的模型
4. 实现Stage 4融合

---

## 📞 技术支持

### 如果遇到问题：

1. 查看 **DEPLOYMENT_CHECKLIST.md**
2. 查看 **PERFECT_FRAMEWORK_GUIDE.md**
3. 检查日志文件
4. 确认环境配置

### 推荐的调试步骤：

```bash
# 1. 检查Python版本
python --version  # 应该 >= 3.8

# 2. 检查包版本
pip list | grep -E 'numpy|pandas|sklearn|rdkit|torch'

# 3. 测试RDKit
python -c "from rdkit import Chem; print(Chem.MolFromSmiles('CCO'))"

# 4. 检查数据
python -c "import pandas as pd; df=pd.read_csv('data/processed/nlrp3_labeled_data.csv'); print(df.head())"

# 5. 运行测试模式
# 在stage1_perfect_experiment.py中添加test_mode=True参数
```

---

## 🎉 开始你的研究！

一切准备就绪后，运行：

```bash
python stage1_perfect_experiment.py
```

**祝你的NLRP3抑制剂筛选研究顺利！** 🚀

---

## 📋 快速命令参考

```bash
# 安装依赖
pip install -r requirements.txt

# 运行Stage 1
python stage1_perfect_experiment.py

# 运行Stage 2
python stage2_gnn_experiment.py

# 运行Stage 3
python stage3_3d_experiment.py

# 查看所有实验
python experiment_comparator.py --list

# 查看摘要
python experiment_comparator.py --summary

# 生成报告
python experiment_comparator.py --report

# 查看特定实验
python experiment_comparator.py --details 1
```

---

**立即开始** → 解压、安装依赖、运行Stage 1！
