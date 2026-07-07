# 🚀 快速启动指南

## 📦 文件清单

你收到的完美版实验框架包含以下核心文件：

```
1. unified_experiment_manager.py      # ⭐ 核心：统一实验管理器
2. stage1_perfect_experiment.py      # Stage 1实验脚本
3. experiment_comparator.py           # 实验对比工具
4. PERFECT_FRAMEWORK_GUIDE.md         # 详细使用指南
5. QUICK_START.md                     # 本文件
```

---

## ⚡ 3步快速开始

### Step 1: 部署文件

将文件放到你的项目根目录：

```bash
D:\dll\NLRP3_Screening_Project\
├── unified_experiment_manager.py          # 放这里
├── stage1_perfect_experiment.py          # 放这里  
├── experiment_comparator.py               # 放这里
├── data/
│   └── processed/
│       └── nlrp3_labeled_data.csv        # 确认数据在这里
└── results/
    └── training_experiments/              # 会自动创建
```

### Step 2: 运行Stage 1实验

```bash
cd D:\dll\NLRP3_Screening_Project
python stage1_perfect_experiment.py
```

**预期输出**：
```
================================================================================
🚀 STAGE 1: 1D FINGERPRINT COMPARISON EXPERIMENT
================================================================================
✅ Created experiment directory: Exp001_Stage1_1D_MultiFingerprint_20251105_143022
📊 Experiment Number: 1
🔬 Stage: Stage1_1D
🧪 Method: MultiFingerprint

================================================================================
📊 LOADING DATA
================================================================================
✅ Loaded 2521 molecules
   - Active: 648 (25.7%)
   - Inactive: 1873 (74.3%)

📦 Dataset Split:
   - Train: 1764 (70.0%)
   - Val:   378 (15.0%)
   - Test:  379 (15.0%)

================================================================================
🔬 Processing Fingerprint: ECFP4
================================================================================

🔬 Generating ECFP4 fingerprints...
   Valid molecules: 1764/1764

================================================================================
🔬 Training: RandomForest + ECFP4
================================================================================

📊 Results:
   Train ROC-AUC: 1.0000
   Val   ROC-AUC: 0.9523
   Test  ROC-AUC: 0.9504

... (继续训练其他14个模型) ...

================================================================================
🏆 BEST MODEL
================================================================================
Model: LightGBM
Fingerprint: ECFP4
Test ROC-AUC: 0.9548

================================================================================
📊 GENERATING VISUALIZATIONS
================================================================================
✅ Saved: results/.../figures/roc_curves_all.png
✅ Saved: results/.../figures/performance_comparison.png
✅ Saved: results/.../figures/fingerprint_comparison.png

================================================================================
✅ EXPERIMENT COMPLETED
================================================================================
📁 Results saved to: results/training_experiments/Exp001_Stage1_1D_MultiFingerprint_20251105_143022
🏆 Best Model: LightGBM + ECFP4
📊 Test ROC-AUC: 0.9548
================================================================================

✅ Done! Check the experiment directory for all outputs.
```

### Step 3: 查看结果

```bash
# 查看所有实验摘要
python experiment_comparator.py --summary

# 查看特定实验详情
python experiment_comparator.py --details 1

# 生成对比报告
python experiment_comparator.py --report
```

---

## 📂 实验结果在哪里？

运行完成后，所有结果都在：

```
results/training_experiments/Exp001_Stage1_1D_MultiFingerprint_YYYYMMDD_HHMMSS/
```

### 关键文件：

1. **主报告**：`reports/TRAINING_REPORT_Stage1_1D.md`
2. **对比报告**：`reports/COMPARISON_Stage1_1D.md`
3. **最佳模型**：`models/best_model.pkl`
4. **完整数据**：`results/experiment_summary.json`
5. **可视化**：`figures/` 目录下的所有图表

---

## 🔧 常用操作

### 1. 再次运行实验

```bash
# 每次运行都会创建新的实验编号，不会覆盖
python stage1_perfect_experiment.py

# 第二次运行会创建 Exp002...
# 第三次运行会创建 Exp003...
```

### 2. 对比多个实验

```python
from unified_experiment_manager import UnifiedExperimentManager

manager = UnifiedExperimentManager()

# 对比实验1、2、3
comparison = manager.compare_experiments([1, 2, 3], metric="test_roc_auc")

for exp in comparison['experiments']:
    print(f"Exp{exp['exp_number']:03d}: {exp['stage']} - {exp['method']} = {exp['metric_value']:.4f}")
```

### 3. 加载最佳模型进行预测

```python
import pickle
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. 加载模型
with open('results/.../models/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# 2. 准备新分子
new_smiles = "CCO"  # 乙醇
mol = Chem.MolFromSmiles(new_smiles)
fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)

# 转换为numpy数组
fp_array = np.zeros(2048, dtype=np.int8)
for i in range(2048):
    fp_array[i] = fp[i]

# 3. 预测
X = fp_array.reshape(1, -1)
prediction = model.predict(X)[0]
probability = model.predict_proba(X)[0, 1]

print(f"Prediction: {'Active' if prediction == 1 else 'Inactive'}")
print(f"Probability: {probability:.4f}")
```

---

## 🎯 下一步计划

完成Stage 1后，你可以：

### 1. 分析Stage 1结果

查看哪个指纹 + 模型组合最好，为什么？

### 2. 准备Stage 2（2D图神经网络）

使用相同的框架，只需：
- 创建 `stage2_gnn_experiment.py`
- 使用 `Stage2ExperimentHelper`
- 调用相同的管理器

### 3. 对比Stage 1和Stage 2

使用实验对比工具，看2D方法是否优于1D指纹。

---

## ❓ 常见问题

### Q: 数据路径不对怎么办？

修改 `stage1_perfect_experiment.py` 的最后几行：

```python
if __name__ == "__main__":
    exp_dir, best_result, all_results = run_stage1_experiment(
        data_path="你的数据路径/nlrp3_labeled_data.csv"  # 改这里
    )
```

### Q: 想改模型超参数？

在 `unified_experiment_manager.py` 中修改 `Stage1ExperimentHelper.get_standard_config()`

### Q: 实验太慢了？

可以减少模型数量或指纹类型：

```python
config = {
    "fingerprints": {
        "ECFP4": {"radius": 2, "nBits": 2048}  # 只测试ECFP4
    },
    "models": [
        "RandomForest",   # 只测试3个模型
        "XGBoost",
        "LightGBM"
    ]
}
```

### Q: 想删除某个实验？

```bash
# 直接删除实验目录即可
rm -rf results/training_experiments/Exp003_*

# 或者手动删除对应文件夹
```

---

## 📚 更多信息

详细使用指南请查看：`PERFECT_FRAMEWORK_GUIDE.md`

---

## ✅ 检查清单

运行前确认：

- [ ] 数据文件存在且路径正确
- [ ] 已安装所需库（RDKit, XGBoost, LightGBM, scikit-learn）
- [ ] Python版本 >= 3.8
- [ ] 有足够的磁盘空间（至少1GB）

运行后检查：

- [ ] 实验编号正确递增
- [ ] 所有15个模型都训练成功
- [ ] 生成了3个图表
- [ ] 生成了2个报告
- [ ] Test ROC-AUC > 0.94

---

## 🎉 开始吧！

```bash
python stage1_perfect_experiment.py
```

**祝实验顺利！** 🚀
