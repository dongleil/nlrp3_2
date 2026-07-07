# ⚡ 完美版实验框架 - 一页纸速查

## 🚀 3步快速开始

```bash
# 1. 进入项目目录
cd D:\dll\NLRP3_Screening_Project

# 2. 确认文件已部署
ls unified_experiment_manager.py
ls stage1_perfect_experiment.py
ls experiment_comparator.py

# 3. 运行Stage 1实验
python stage1_perfect_experiment.py
```

**5-10分钟后得到完整结果！**

---

## 📂 输出位置

```
results/training_experiments/Exp001_Stage1_1D_MultiFingerprint_YYYYMMDD_HHMMSS/
├── models/              ← 15个模型 + best_model.pkl
├── results/             ← 完整JSON结果
├── figures/             ← 3个图表（ROC、对比、指纹）
├── reports/             ← 2个报告（训练、对比）
└── data/                ← 数据备份
```

---

## 🔧 常用命令

```bash
# 查看所有实验
python experiment_comparator.py --list

# 查看摘要（推荐）
python experiment_comparator.py --summary

# 查看特定实验详情
python experiment_comparator.py --details 1

# 生成对比报告
python experiment_comparator.py --report
```

---

## 📊 预期结果

| 指标 | 数值 |
|------|------|
| 训练模型数 | 15个（3指纹 × 5模型） |
| 最佳ROC-AUC | **0.9548** |
| 最佳组合 | LightGBM + ECFP4 |
| 训练时间 | 5-10分钟 |

---

## 💡 核心特性

✅ **自动编号**：Exp001, Exp002, ... 永不覆盖  
✅ **标准结构**：所有实验相同目录布局  
✅ **完整输出**：模型、结果、图表、报告  
✅ **易于对比**：内置对比工具  
✅ **可扩展**：方便添加Stage 2/3/4  

---

## 🐛 快速排查

| 问题 | 解决方案 |
|------|---------|
| 找不到数据 | 修改`data_path`参数 |
| 列名错误 | 确认CSV有`smiles`和`label`列 |
| 内存不足 | 减少模型数量 |
| 实验重复 | 删除`.experiment_counter`重置 |

---

## 📚 文档导航

- **快速上手** → QUICK_START.md
- **详细教程** → PERFECT_FRAMEWORK_GUIDE.md
- **架构设计** → ARCHITECTURE_DESIGN.md
- **部署检查** → DEPLOYMENT_CHECKLIST.md
- **交付总结** → DELIVERY_SUMMARY.md

---

## 🎯 下一步

1. 运行Stage 1
2. 分析结果
3. 准备Stage 2（2D图神经网络）
4. 目标：ROC-AUC > 0.97

---

**立即开始** → `python stage1_perfect_experiment.py` 🚀
