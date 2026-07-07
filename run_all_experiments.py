#!/usr/bin/env python
"""
快速运行所有阶段实验的脚本
========================================

使用方法：
    python run_all_experiments.py --stage 1    # 只运行Stage 1
    python run_all_experiments.py --all        # 运行所有阶段
    python run_all_experiments.py --compare    # 对比所有结果

Author: Research Team
Date: 2025-11-05
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from unified_experiment_manager import UnifiedExperimentManager
from experiment_comparator import ExperimentComparator


def run_stage1():
    """运行Stage 1实验"""
    print("\n" + "="*80)
    print("🚀 RUNNING STAGE 1: 1D FINGERPRINT METHODS")
    print("="*80 + "\n")
    
    # 导入Stage 1脚本
    sys.path.insert(0, str(Path(__file__).parent / "experiments" / "stage1_1d"))
    from stage1_perfect_experiment import run_stage1_experiment
    
    exp_dir, best_result, all_results = run_stage1_experiment()
    
    print(f"\n✅ Stage 1 completed!")
    print(f"   Best Model: {best_result['model_name']} + {best_result['fingerprint_type']}")
    print(f"   Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
    
    return exp_dir


def run_stage2():
    """运行Stage 2实验"""
    print("\n" + "="*80)
    print("🚀 RUNNING STAGE 2: 2D GRAPH NEURAL NETWORKS")
    print("="*80 + "\n")
    
    try:
        import torch
        import torch_geometric
    except ImportError:
        print("❌ Error: PyTorch and PyTorch Geometric are required for Stage 2")
        print("   Install with: pip install torch torch-geometric")
        return None
    
    sys.path.insert(0, str(Path(__file__).parent / "experiments" / "stage2_2d"))
    from stage2_gnn_experiment import run_stage2_experiment
    
    exp_dir, best_result, all_results = run_stage2_experiment()
    
    print(f"\n✅ Stage 2 completed!")
    print(f"   Best Model: {best_result['model_name']}")
    print(f"   Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
    
    return exp_dir


def run_stage3():
    """运行Stage 3实验"""
    print("\n" + "="*80)
    print("🚀 RUNNING STAGE 3: 3D CONFORMER FEATURES")
    print("="*80 + "\n")
    
    try:
        import torch
        import torch_geometric
    except ImportError:
        print("❌ Error: PyTorch and PyTorch Geometric are required for Stage 3")
        print("   Install with: pip install torch torch-geometric")
        return None
    
    sys.path.insert(0, str(Path(__file__).parent / "experiments" / "stage3_3d"))
    from stage3_3d_experiment import run_stage3_experiment
    
    exp_dir, best_result, all_results = run_stage3_experiment()
    
    print(f"\n✅ Stage 3 completed!")
    print(f"   Best Model: {best_result['model_name']}")
    print(f"   Test ROC-AUC: {best_result['test_metrics']['roc_auc']:.4f}")
    
    return exp_dir


def compare_all_results():
    """对比所有实验结果"""
    print("\n" + "="*80)
    print("📊 COMPARING ALL EXPERIMENTS")
    print("="*80 + "\n")
    
    comparator = ExperimentComparator()
    comparator.print_summary()
    
    # 生成对比报告
    comparator.generate_comparison_report("FULL_EXPERIMENT_COMPARISON.md")
    
    print(f"\n✅ Comparison report generated: FULL_EXPERIMENT_COMPARISON.md")


def main():
    parser = argparse.ArgumentParser(
        description="Run NLRP3 screening experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--stage',
        type=int,
        choices=[1, 2, 3],
        help='Run specific stage (1, 2, or 3)'
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all stages sequentially'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare all experiment results'
    )
    
    args = parser.parse_args()
    
    # 记录开始时间
    start_time = datetime.now()
    print(f"\n{'='*80}")
    print(f"🎯 NLRP3 SCREENING EXPERIMENT RUNNER")
    print(f"{'='*80}")
    print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    if args.compare:
        # 只对比结果
        compare_all_results()
    
    elif args.stage:
        # 运行特定阶段
        if args.stage == 1:
            run_stage1()
        elif args.stage == 2:
            run_stage2()
        elif args.stage == 3:
            run_stage3()
    
    elif args.all:
        # 运行所有阶段
        print("Running all stages sequentially...\n")
        
        run_stage1()
        run_stage2()
        run_stage3()
        
        # 自动对比
        print("\n" + "="*80)
        print("Running comparison...")
        compare_all_results()
    
    else:
        # 默认显示帮助
        parser.print_help()
        return
    
    # 记录结束时间
    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"\n{'='*80}")
    print(f"✅ COMPLETED")
    print(f"{'='*80}")
    print(f"Finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {duration}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
