# 🏗️ 完美版实验框架 - 架构设计

## 🎯 设计理念

### 核心思想：**统一管理 + 独立存储 + 清晰逻辑**

```
┌─────────────────────────────────────────────────────────────┐
│                  统一实验管理器                               │
│            (UnifiedExperimentManager)                        │
│                                                              │
│  功能：                                                       │
│  ✓ 自动递增实验编号                                          │
│  ✓ 创建标准目录结构                                          │
│  ✓ 保存实验元数据                                            │
│  ✓ 提供对比分析功能                                          │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│   Stage 1    │   │   Stage 2    │   │   Stage 3    │
│  1D指纹方法   │   │  2D图神经网络 │   │  3D构象特征   │
└──────────────┘   └──────────────┘   └──────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │   Stage 4    │
                    │  多维度融合   │
                    └──────────────┘
```

---

## 📂 目录结构设计

### 1. 标准化的实验目录

每个实验都遵循**完全相同**的目录结构：

```
Exp{编号}_{阶段}_{方法}_{时间戳}/
│
├── experiment_metadata.json        # 实验元数据
│   ├── experiment_number          # 实验编号
│   ├── stage                      # 所属阶段
│   ├── method_name                # 使用方法
│   ├── description                # 实验描述
│   ├── timestamp                  # 时间戳
│   └── created_at                 # 创建时间
│
├── models/                        # 训练的所有模型
│   ├── Model1_Config1.pkl
│   ├── Model2_Config2.pkl
│   └── best_model.pkl             # 最佳模型（软链接）
│
├── results/                       # 结果文件
│   ├── experiment_summary.json    # 实验摘要
│   ├── Model1_Config1.json        # 单个模型结果
│   └── Model2_Config2.json
│
├── figures/                       # 可视化图表
│   ├── roc_curves_all.png
│   ├── performance_comparison.png
│   └── stage_specific_plots.png
│
├── reports/                       # Markdown报告
│   ├── TRAINING_REPORT_{Stage}.md
│   └── COMPARISON_{Stage}.md
│
├── data/                          # 数据备份
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
└── logs/                          # 运行日志（可选）
    └── training.log
```

**优势**：
- ✅ 任何阶段的实验都是相同结构
- ✅ 方便自动化脚本处理
- ✅ 易于查找和对比
- ✅ 完整保留实验信息

---

## 🔄 实验编号机制

### 自动递增 + 永不覆盖

```python
# 第一次运行
run_stage1_experiment()
→ 创建: Exp001_Stage1_1D_MultiFingerprint_20251105_143022/

# 第二次运行（相同stage相同method）
run_stage1_experiment()
→ 创建: Exp002_Stage1_1D_MultiFingerprint_20251105_150033/

# 第三次运行（不同stage）
run_stage2_experiment()
→ 创建: Exp003_Stage2_2D_GCN_20251105_160044/

# 结果：每个实验都有唯一标识
```

**实现原理**：

```
results/training_experiments/
├── .experiment_counter           # 计数器文件
│   内容: "3"                     # 当前已有3个实验
│
├── Exp001_...
├── Exp002_...
└── Exp003_...
```

每次创建新实验时：
1. 读取 `.experiment_counter` 文件
2. 当前值 +1 作为新实验编号
3. 写回新的值
4. 创建带有新编号的目录

**优势**：
- ✅ 简单可靠
- ✅ 跨session持久化
- ✅ 不依赖数据库
- ✅ 易于手动重置

---

## 🧩 模块化设计

### 1. 核心管理器（UnifiedExperimentManager）

**职责**：
- 管理实验编号
- 创建标准目录
- 保存元数据
- 提供查询接口

**接口**：
```python
class UnifiedExperimentManager:
    def get_next_experiment_number() -> int
    def create_experiment_directory(stage, method, desc) -> Path
    def save_experiment_summary(exp_dir, summary)
    def list_experiments(stage=None) -> List[Dict]
    def get_experiment_by_number(exp_num) -> Path
    def compare_experiments(exp_numbers, metric) -> Dict
```

### 2. 阶段辅助类（StageXExperimentHelper）

**职责**：
- 提供各阶段标准配置
- 生成超参数组合
- 定义实验流程

**设计模式**：策略模式

```python
# Stage 1
config = Stage1ExperimentHelper.get_standard_config()
# → {'fingerprints': {...}, 'models': [...]}

# Stage 2
config = Stage2ExperimentHelper.get_standard_config()
# → {'gnn_models': [...], 'hidden_dims': [...]}

# Stage 3
config = Stage3ExperimentHelper.get_standard_config()
# → {'3d_models': [...], 'conformer_method': ...}
```

### 3. 实验脚本（stageX_experiment.py）

**职责**：
- 实现具体训练逻辑
- 调用管理器创建实验
- 保存结果和报告

**模板结构**：
```python
def run_stageX_experiment():
    # 1. 创建管理器
    manager = UnifiedExperimentManager()
    
    # 2. 创建实验目录
    exp_dir = manager.create_experiment_directory(stage, method, desc)
    
    # 3. 获取配置
    config = StageXExperimentHelper.get_standard_config()
    
    # 4. 训练模型
    for model_config in configs:
        train_model(...)
        save_model(...)
    
    # 5. 保存结果
    manager.save_experiment_summary(exp_dir, summary)
    save_training_report(...)
    
    return exp_dir
```

---

## 🔀 数据流

### 完整的实验数据流：

```
1. 输入数据
   data/processed/nlrp3_labeled_data.csv
   │
   ▼
2. 划分数据集
   train_df (70%) │ val_df (15%) │ test_df (15%)
   │
   ▼
3. 特征工程
   ┌─────────────┬─────────────┬─────────────┐
   │  Stage 1    │  Stage 2    │  Stage 3    │
   │  指纹特征    │  图特征      │  3D特征     │
   └─────────────┴─────────────┴─────────────┘
   │
   ▼
4. 模型训练
   多个模型并行训练
   │
   ▼
5. 评估对比
   选出最佳模型
   │
   ▼
6. 保存结果
   models/ │ results/ │ figures/ │ reports/
```

---

## 🎨 扩展性设计

### 如何添加新的Stage？

**步骤**：

1. **在管理器中添加辅助类**

```python
# unified_experiment_manager.py

class Stage5ExperimentHelper:
    """Stage 5 (新方法) 实验辅助类"""
    
    @staticmethod
    def get_standard_config() -> Dict[str, Any]:
        return {
            "new_method_params": {...},
            # ...
        }
```

2. **创建实验脚本**

```python
# stage5_new_method_experiment.py

def run_stage5_experiment():
    manager = UnifiedExperimentManager()
    exp_dir = manager.create_experiment_directory(
        stage="Stage5_NewMethod",
        method_name="YourMethod",
        description="..."
    )
    
    config = Stage5ExperimentHelper.get_standard_config()
    
    # ... 你的训练逻辑 ...
    
    manager.save_experiment_summary(exp_dir, summary)
    return exp_dir
```

3. **运行**

```bash
python stage5_new_method_experiment.py
```

自动获得：
- ✅ 唯一的实验编号
- ✅ 标准的目录结构
- ✅ 完整的元数据记录
- ✅ 与其他实验的可比性

---

## 📊 对比分析设计

### 多层次对比

```
1. 单阶段内对比
   └─ 同一阶段的不同配置
      例：Stage1中ECFP4 vs MACCS vs RDKit

2. 跨阶段对比
   └─ 不同阶段的最佳结果
      例：Stage1最佳 vs Stage2最佳 vs Stage3最佳

3. 融合效果对比
   └─ Stage4的融合方法 vs 单一方法
      例：Early Fusion vs Late Fusion vs Stage1最佳
```

### 统一的指标体系

**所有阶段使用相同的评估指标**：

```python
metrics = {
    'roc_auc': ...,      # 主要指标
    'accuracy': ...,
    'precision': ...,
    'recall': ...,
    'f1': ...
}
```

**为什么这样设计？**
- ✅ 方便跨阶段对比
- ✅ 统一的可视化
- ✅ 自动化分析

---

## 🛡️ 错误处理

### 设计原则：失败友好

```python
# 单个模型失败不影响整个实验
try:
    result = train_model(...)
    all_results.append(result)
except Exception as e:
    print(f"❌ Model training failed: {e}")
    continue  # 继续训练其他模型

# 实验完成后总结
print(f"✅ Completed: {len(all_results)}/{total_models} models")
```

### 实验恢复

如果实验中断：
1. 检查已完成的模型（`models/`目录）
2. 检查已保存的结果（`results/`目录）
3. 从断点继续或重新运行

---

## 💡 最佳实践

### 1. 命名规范

```python
# Stage命名
"Stage1_1D"          # ✅ 清晰
"Stage2_2D"          # ✅ 清晰
"stage_one"          # ❌ 不统一

# Method命名
"MultiFingerprint"   # ✅ 简洁明了
"GCN"               # ✅ 标准缩写
"my_new_method_v2"  # ❌ 太随意
```

### 2. 配置管理

```python
# 推荐：使用辅助类提供默认配置
config = Stage1ExperimentHelper.get_standard_config()

# 可以根据需要修改
config['models'] = ['RandomForest', 'XGBoost']  # 只测试2个模型

# 不推荐：硬编码配置
config = {
    "fingerprints": {"ECFP4": {...}},  # 难以维护
    ...
}
```

### 3. 结果记录

```python
# 推荐：完整记录
summary = {
    'experiment_info': {...},
    'best_model': {...},
    'all_results': [...],
    'dataset_info': {...}
}

# 不推荐：只记录最佳结果
summary = {'best_auc': 0.95}  # 信息丢失
```

---

## 🎯 设计目标达成

### ✅ 已实现

| 目标 | 实现方式 | 状态 |
|------|---------|------|
| 逻辑清晰 | 四阶段分离 + 统一接口 | ✅ |
| 文件独特 | 自动递增编号 + 时间戳 | ✅ |
| 输出完整 | 标准目录结构 | ✅ |
| 不自作聪明 | 严格遵守标准，无隐藏逻辑 | ✅ |
| 尽可能完美 | 全面的功能 + 清晰的文档 | ✅ |

### 🚀 扩展路径

```
当前: Stage 1 完美实现
  ↓
下一步: Stage 2 (2D图神经网络)
  ↓
然后: Stage 3 (3D构象特征)
  ↓
最后: Stage 4 (多维度融合)
  ↓
目标: ROC-AUC > 0.97
```

---

## 📚 总结

这个框架的核心优势：

1. **清晰的架构**：四阶段 → 统一管理 → 独立存储
2. **灵活的扩展**：添加新方法只需遵循接口
3. **完整的记录**：每个实验都有详细的元数据和结果
4. **方便的对比**：标准化的输出格式
5. **可靠的运行**：自动编号，永不覆盖

**现在你可以放心地运行实验，每次结果都会被完整保存，方便后续对比分析！** 🎉
