# 🎯 完美版实验框架使用指南

## 📋 目录结构

```
NLRP3_Screening_Project/
├── unified_experiment_manager.py          # 统一实验管理器（核心）
├── stage1_perfect_experiment.py          # Stage 1 实验脚本
├── stage2_gnn_experiment.py              # Stage 2 实验脚本（待创建）
├── stage3_3d_experiment.py               # Stage 3 实验脚本（待创建）
├── stage4_fusion_experiment.py           # Stage 4 实验脚本（待创建）
│
├── data/
│   └── processed/
│       └── nlrp3_labeled_data.csv
│
└── results/
    └── training_experiments/
        ├── .experiment_counter               # 自动递增计数器
        ├── Exp001_Stage1_1D_MultiFingerprint_20251105_143022/
        ├── Exp002_Stage2_2D_GCN_20251105_150033/
        ├── Exp003_Stage3_3D_SchNet_20251105_160044/
        └── Exp004_Stage4_Fusion_EarlyFusion_20251105_170055/
```

---

## 🎨 设计理念

### 1. **统一管理，独立存储**
- 所有实验通过 `UnifiedExperimentManager` 统一管理
- 每个实验有唯一编号（自动递增）+ 时间戳
- 永远不会覆盖之前的结果

### 2. **清晰的阶段划分**
- **Stage 1**: 1D分子指纹（ECFP4, MACCS, RDKit）
- **Stage 2**: 2D图神经网络（GCN, GAT, AttentiveFP）
- **Stage 3**: 3D构象特征（SchNet, DimeNet）
- **Stage 4**: 多维度融合（Early/Late/Attention Fusion）

### 3. **标准化输出结构**
每个实验目录都包含相同的子目录：
```
Exp001_Stage1_1D_MultiFingerprint_20251105_143022/
├── experiment_metadata.json          # 实验元数据
├── models/                          # 训练的模型
│   ├── RandomForest_ECFP4.pkl
│   ├── XGBoost_MACCS.pkl
│   └── best_model.pkl               # 最佳模型
├── results/                         # 结果文件
│   ├── experiment_summary.json      # 完整结果摘要
│   ├── RandomForest_ECFP4.json
│   └── XGBoost_MACCS.json
├── figures/                         # 可视化图表
│   ├── roc_curves_all.png
│   ├── performance_comparison.png
│   └── fingerprint_comparison.png
├── reports/                         # Markdown报告
│   ├── TRAINING_REPORT_Stage1_1D.md
│   └── COMPARISON_Stage1_1D.md
├── data/                           # 数据备份
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── logs/                           # 日志（可选）
```

---

## 🚀 快速开始

### Step 1: 运行Stage 1实验

```bash
cd D:\dll\NLRP3_Screening_Project
python stage1_perfect_experiment.py
```

**输出**:
- 实验编号: `Exp001`
- 目录: `results/training_experiments/Exp001_Stage1_1D_MultiFingerprint_YYYYMMDD_HHMMSS/`
- 训练15个模型组合（3指纹 × 5模型）
- 生成完整报告和图表

### Step 2: 查看实验结果

实验完成后，你可以：

1. **查看主报告**:
   ```
   results/.../reports/TRAINING_REPORT_Stage1_1D.md
   ```

2. **查看对比分析**:
   ```
   results/.../reports/COMPARISON_Stage1_1D.md
   ```

3. **查看可视化图表**:
   ```
   results/.../figures/
   ```

4. **加载最佳模型**:
   ```python
   import pickle
   with open('results/.../models/best_model.pkl', 'rb') as f:
       best_model = pickle.load(f)
   ```

### Step 3: 对比多个实验

```python
from unified_experiment_manager import UnifiedExperimentManager

manager = UnifiedExperimentManager()

# 列出所有Stage 1实验
stage1_experiments = manager.list_experiments(stage="Stage1_1D")

# 对比实验1和实验2
comparison = manager.compare_experiments([1, 2], metric="test_roc_auc")
print(comparison)
```

---

## 🔧 核心组件说明

### 1. UnifiedExperimentManager（统一实验管理器）

**功能**:
- 自动管理实验编号
- 创建标准目录结构
- 保存实验元数据
- 方便实验对比

**主要方法**:
```python
# 创建新实验
exp_dir = manager.create_experiment_directory(
    stage="Stage1_1D",
    method_name="MultiFingerprint",
    description="Testing ECFP4, MACCS, RDKit"
)

# 列出所有实验
experiments = manager.list_experiments(stage="Stage1_1D")

# 根据编号获取实验
exp_dir = manager.get_experiment_by_number(1)

# 对比多个实验
comparison = manager.compare_experiments([1, 2, 3])
```

### 2. StageXExperimentHelper（阶段辅助类）

每个阶段都有对应的辅助类，提供标准配置：

```python
from unified_experiment_manager import (
    Stage1ExperimentHelper,
    Stage2ExperimentHelper,
    Stage3ExperimentHelper,
    Stage4ExperimentHelper
)

# 获取Stage 1标准配置
config = Stage1ExperimentHelper.get_standard_config()
# 返回: {'fingerprints': {...}, 'models': [...], ...}

# 生成所有组合
combinations = Stage1ExperimentHelper.generate_model_combinations(config)
```

### 3. 标准化输出函数

```python
from unified_experiment_manager import (
    save_training_report,
    save_comparison_report
)

# 保存训练报告
save_training_report(
    exp_dir=exp_dir,
    stage="Stage1_1D",
    method="MultiFingerprint",
    results=best_results,
    best_config=best_config
)

# 保存对比报告
save_comparison_report(
    exp_dir=exp_dir,
    stage="Stage1_1D",
    all_results=all_results
)
```

---

## 📊 实验结果对比

### 跨阶段对比示例

假设你完成了所有4个阶段，想对比最佳结果：

```python
from unified_experiment_manager import UnifiedExperimentManager
import json

manager = UnifiedExperimentManager()

# 收集每个阶段的最佳结果
stages = ["Stage1_1D", "Stage2_2D", "Stage3_3D", "Stage4_Fusion"]
best_results = {}

for stage in stages:
    experiments = manager.list_experiments(stage=stage)
    
    for exp in experiments:
        exp_dir = manager.get_experiment_by_number(exp['experiment_number'])
        summary_file = exp_dir / "results" / "experiment_summary.json"
        
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                summary = json.load(f)
            
            test_auc = summary['best_model']['test_roc_auc']
            
            if stage not in best_results or test_auc > best_results[stage]['auc']:
                best_results[stage] = {
                    'exp_num': exp['experiment_number'],
                    'method': exp['method_name'],
                    'auc': test_auc
                }

# 打印对比
print("\n🏆 Best Results Across All Stages\n")
print(f"{'Stage':<15} {'Method':<20} {'Test AUC':<10} {'Exp #'}")
print("-" * 60)
for stage, result in best_results.items():
    print(f"{stage:<15} {result['method']:<20} {result['auc']:.4f}     Exp{result['exp_num']:03d}")
```

**预期输出**:
```
🏆 Best Results Across All Stages

Stage           Method               Test AUC   Exp #
------------------------------------------------------------
Stage1_1D       MultiFingerprint     0.9548     Exp001
Stage2_2D       AttentiveFP          0.9620     Exp005
Stage3_3D       SchNet               0.9580     Exp008
Stage4_Fusion   AttentionFusion      0.9705     Exp012
```

---

## 🎯 扩展到Stage 2/3/4

### Stage 2 示例框架（2D图神经网络）

```python
from unified_experiment_manager import (
    UnifiedExperimentManager,
    Stage2ExperimentHelper,
    save_training_report
)

def run_stage2_experiment():
    # 1. 创建管理器
    manager = UnifiedExperimentManager()
    
    # 2. 创建实验目录
    exp_dir = manager.create_experiment_directory(
        stage="Stage2_2D",
        method_name="GCN",
        description="Graph Convolutional Network"
    )
    
    # 3. 获取标准配置
    config = Stage2ExperimentHelper.get_standard_config()
    
    # 4. 训练模型
    # ... your GNN training code ...
    
    # 5. 保存结果
    manager.save_experiment_summary(exp_dir, summary_data)
    save_training_report(exp_dir, "Stage2_2D", "GCN", results, config)
    
    return exp_dir

if __name__ == "__main__":
    run_stage2_experiment()
```

**核心逻辑**:
1. 使用相同的管理器
2. 指定不同的stage和method
3. 遵循相同的输出结构
4. 自动获得唯一的实验编号

---

## ✅ 核心优势

### 1. **永不覆盖**
- 每次运行都创建新目录
- 实验编号自动递增
- 时间戳保证唯一性

### 2. **方便对比**
- 统一的输出格式
- 标准化的指标名称
- 内置对比功能

### 3. **易于扩展**
- 清晰的阶段划分
- 模块化设计
- 遵循相同接口

### 4. **完整记录**
- 实验元数据
- 完整结果
- 可视化图表
- Markdown报告

---

## 🔍 常见问题

### Q1: 如何删除失败的实验？

```bash
# 直接删除目录即可，不影响编号计数
rm -rf results/training_experiments/Exp003_*
```

### Q2: 如何重置实验编号？

```python
# 删除计数器文件
import os
os.remove("results/training_experiments/.experiment_counter")

# 下次运行将从Exp001开始
```

### Q3: 如何备份所有实验？

```bash
# 直接压缩整个目录
tar -czf experiments_backup.tar.gz results/training_experiments/
```

### Q4: 如何查找特定实验？

```python
manager = UnifiedExperimentManager()

# 按阶段查找
stage1_exps = manager.list_experiments(stage="Stage1_1D")

# 按编号查找
exp_dir = manager.get_experiment_by_number(5)
```

---

## 📝 最佳实践

1. **每次实验前检查配置**
   - 确认数据路径正确
   - 检查超参数设置
   - 验证输出目录权限

2. **及时查看结果**
   - 运行后立即检查主报告
   - 对比之前的实验
   - 记录重要发现

3. **定期备份**
   - 重要实验完成后立即备份
   - 保留实验日志
   - 记录实验决策

4. **遵守命名规范**
   - Stage名称: `Stage1_1D`, `Stage2_2D`, ...
   - Method名称: 简洁明了，如 `GCN`, `SchNet`
   - 不要使用特殊字符

---

## 🎓 总结

这个框架为你提供了：

✅ **清晰的逻辑** - 4个阶段，每个阶段独立但统一管理  
✅ **独特的文件** - 实验编号 + 时间戳，永不覆盖  
✅ **完整的输出** - 模型、结果、图表、报告一应俱全  
✅ **标准的结构** - 所有实验遵循相同格式  
✅ **方便的对比** - 内置对比功能，轻松分析  

**现在可以开始你的Stage 1实验了！** 🚀

```bash
python stage1_perfect_experiment.py
```
