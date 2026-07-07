# 🧬 NLRP3 Inhibitor Screening - Perfect Framework

基于机器学习的NLRP3抑制剂虚拟筛选完整实验框架

## 📦 项目结构

```
NLRP3_Perfect_Framework/
├── unified_experiment_manager.py      # ⭐ 核心：统一实验管理器
├── experiment_comparator.py           # 实验对比工具
├── requirements.txt                   # Python依赖
├── README.md                          # 本文件
│
├── experiments/                       # 实验脚本
│   ├── stage1_1d/                    # Stage 1: 1D分子指纹
│   │   └── stage1_perfect_experiment.py
│   ├── stage2_2d/                    # Stage 2: 2D图神经网络
│   │   └── stage2_gnn_experiment.py
│   ├── stage3_3d/                    # Stage 3: 3D构象特征
│   │   └── stage3_3d_experiment.py
│   └── stage4_fusion/                # Stage 4: 多维度融合（待实现）
│
├── src/                              # 源代码模块
│   ├── models/                       # 模型定义
│   ├── features/                     # 特征工程
│   └── utils/                        # 工具函数
│
├── data/                             # 数据目录
│   └── processed/                    # 处理后的数据
│       └── nlrp3_labeled_data.csv
│
├── results/                          # 结果目录
│   └── training_experiments/         # 所有实验结果
│       ├── Exp001_Stage1_1D_...
│       ├── Exp002_Stage2_2D_...
│       └── ...
│
└── docs/                             # 文档
    ├── QUICK_START.md
    ├── PERFECT_FRAMEWORK_GUIDE.md
    ├── ARCHITECTURE_DESIGN.md
    └── DEPLOYMENT_CHECKLIST.md
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将数据文件放到 `data/processed/nlrp3_labeled_data.csv`

数据格式要求：
- 必须包含 `smiles` 列（或 SMILES/Smiles/canonical_smiles）
- 必须包含 `label` 列（或 Label/activity/Activity）

### 3. 运行实验

#### Stage 1: 1D分子指纹

```bash
python experiments/stage1_1d/stage1_perfect_experiment.py
```

训练15个模型（3指纹 × 5模型），预期时间：5-10分钟

#### Stage 2: 2D图神经网络

```bash
python experiments/stage2_2d/stage2_gnn_experiment.py
```

训练3个GNN模型（GCN, GAT, AttentiveFP），预期时间：20-30分钟

#### Stage 3: 3D构象特征

```bash
python experiments/stage3_3d/stage3_3d_experiment.py
```

训练2个3D模型（SchNet, DimeNet），预期时间：30-60分钟
⚠️ 注意：3D构象生成较慢

### 4. 查看结果

```bash
# 查看所有实验摘要
python experiment_comparator.py --summary

# 查看特定实验详情
python experiment_comparator.py --details 1

# 生成对比报告
python experiment_comparator.py --report
```

## 📊 实验结果

每个实验都会生成标准化的输出：

```
Exp{编号}_{阶段}_{方法}_{时间戳}/
├── experiment_metadata.json    # 实验元数据
├── models/                    # 训练的模型
│   ├── Model1.pkl/.pt
│   └── best_model.pkl/.pt
├── results/                   # 结果JSON
│   ├── experiment_summary.json
│   └── Model1.json
├── figures/                   # 可视化图表
│   ├── roc_curves.png
│   └── performance_comparison.png
├── reports/                   # Markdown报告
│   ├── TRAINING_REPORT_{Stage}.md
│   └── COMPARISON_{Stage}.md
└── data/                      # 数据备份
    ├── train.csv
    ├── val.csv
    └── test.csv
```

## 🎯 核心特性

### ✅ 统一管理

- 所有阶段使用相同的管理器
- 自动递增的实验编号（Exp001, Exp002, ...）
- 标准化的目录结构

### ✅ 永不覆盖

- 每次实验都有唯一标识
- 实验编号 + 时间戳
- 历史结果完整保留

### ✅ 方便对比

- 统一的评估指标
- 内置对比工具
- 跨阶段可比较

### ✅ 易于扩展

- 模块化设计
- 清晰的接口
- 添加新方法简单

## 🔬 实验阶段

### Stage 1: 1D分子指纹

**方法**：
- ECFP4 (Morgan Fingerprint)
- MACCS keys
- RDKit Fingerprint

**模型**：
- RandomForest
- XGBoost
- LightGBM
- SVM
- LogisticRegression

**预期性能**：Test ROC-AUC > 0.94

### Stage 2: 2D图神经网络

**方法**：
- GCN (Graph Convolutional Network)
- GAT (Graph Attention Network)
- AttentiveFP (Attentive Fingerprint)

**特征**：
- 节点：原子类型、度数、杂化等
- 边：键类型

**预期性能**：Test ROC-AUC > 0.95

### Stage 3: 3D构象特征

**方法**：
- SchNet (Continuous-filter Convolutional NN)
- DimeNet (Directional Message Passing NN)

**特征**：
- 3D原子坐标
- 原子间距离
- 空间角度信息

**预期性能**：Test ROC-AUC > 0.95

### Stage 4: 多维度融合（待实现）

**融合策略**：
- Early Fusion（特征级融合）
- Late Fusion（决策级融合）
- Attention Fusion（注意力融合）

**目标性能**：Test ROC-AUC > 0.97

## 🛠️ 依赖环境

### 核心依赖

```
python >= 3.8
rdkit >= 2022.09
scikit-learn >= 1.0
xgboost >= 1.6
lightgbm >= 3.3
pandas >= 1.3
numpy >= 1.21
matplotlib >= 3.4
seaborn >= 0.11
```

### Stage 2/3 额外依赖

```
torch >= 1.12
torch-geometric >= 2.1
```

## 📚 文档

详细文档请查看 `docs/` 目录：

1. **QUICK_START.md** - 快速启动指南
2. **PERFECT_FRAMEWORK_GUIDE.md** - 完整使用手册
3. **ARCHITECTURE_DESIGN.md** - 架构设计说明
4. **DEPLOYMENT_CHECKLIST.md** - 部署检查清单

## 🎓 使用示例

### 对比多个实验

```python
from unified_experiment_manager import UnifiedExperimentManager

manager = UnifiedExperimentManager()

# 对比Stage 1、2、3的最佳结果
comparison = manager.compare_experiments([1, 5, 8], metric="test_roc_auc")

for exp in comparison['experiments']:
    print(f"{exp['stage']}: {exp['metric_value']:.4f}")
```

### 加载历史模型

```python
import pickle
from pathlib import Path

manager = UnifiedExperimentManager()

# 获取实验1的目录
exp_dir = manager.get_experiment_by_number(1)

# 加载最佳模型
with open(exp_dir / "models" / "best_model.pkl", 'rb') as f:
    model = pickle.load(f)

# 使用模型预测
predictions = model.predict(new_data)
```

## 🔧 配置修改

### 修改超参数

在各阶段的实验脚本中修改配置：

```python
# Stage 1
config = {
    "fingerprints": {
        "ECFP4": {"radius": 2, "nBits": 2048}  # 只测试ECFP4
    },
    "models": ["RandomForest", "XGBoost"]  # 只测试2个模型
}

# Stage 2
model_config = {
    'hidden_channels': 256,  # 增加隐藏层维度
    'num_layers': 4,         # 增加层数
    'learning_rate': 0.0001  # 降低学习率
}
```

## ⚠️ 注意事项

1. **数据路径**：确保数据文件路径正确
2. **GPU使用**：Stage 2/3建议使用GPU加速
3. **内存占用**：Stage 3生成3D构象会占用较多内存
4. **训练时间**：Stage 3训练时间较长，建议从少量数据开始测试

## 🐛 常见问题

### Q: 找不到数据文件？

```python
# 修改数据路径
run_stage1_experiment(
    data_path="你的路径/nlrp3_labeled_data.csv"
)
```

### Q: GPU内存不足？

```python
# 减小batch size
batch_size = 16  # 从32降到16
```

### Q: 想删除某个实验？

```bash
# 直接删除实验目录
rm -rf results/training_experiments/Exp003_*
```

## 📊 性能基准

基于NLRP3数据集（2521个分子）：

| Stage | 最佳方法 | Test ROC-AUC | 训练时间 |
|-------|---------|--------------|---------|
| Stage 1 | LightGBM + ECFP4 | 0.9548 | ~5分钟 |
| Stage 2 | AttentiveFP | 0.960+ | ~25分钟 |
| Stage 3 | SchNet | 0.958+ | ~45分钟 |

*性能和时间会因硬件而异

## 🤝 贡献

欢迎贡献代码和提出建议！

## 📄 许可证

MIT License

## 📧 联系

如有问题请提issue或联系作者。

---

**开始你的NLRP3抑制剂筛选研究吧！** 🚀
