"""
实验结果对比分析工具
==================================================
方便查看和对比所有实验的结果

功能：
1. 列出所有实验
2. 对比多个实验
3. 生成跨阶段对比报告
4. 可视化性能趋势

Author: Research Team
Date: 2025-11-05
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from unified_experiment_manager import UnifiedExperimentManager


class ExperimentComparator:
    """实验对比分析工具"""
    
    def __init__(self, base_dir: str = "results/training_experiments"):
        """初始化对比工具"""
        self.manager = UnifiedExperimentManager(base_dir=base_dir)
        self.base_dir = Path(base_dir)
    
    def list_all_experiments(self) -> pd.DataFrame:
        """列出所有实验（表格形式）"""
        experiments = self.manager.list_experiments()
        
        if not experiments:
            print("❌ No experiments found!")
            return pd.DataFrame()
        
        data = []
        for exp in experiments:
            # 读取结果摘要
            exp_dir = self.manager.get_experiment_by_number(exp['experiment_number'])
            summary_file = exp_dir / "results" / "experiment_summary.json"
            
            test_auc = "N/A"
            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
                    test_auc = summary.get('best_model', {}).get('test_roc_auc', 'N/A')
                    if test_auc != "N/A":
                        test_auc = f"{test_auc:.4f}"
            
            data.append({
                'Exp #': f"Exp{exp['experiment_number']:03d}",
                'Stage': exp['stage'],
                'Method': exp['method_name'],
                'Test AUC': test_auc,
                'Date': exp['timestamp']
            })
        
        df = pd.DataFrame(data)
        return df
    
    def compare_by_stage(self) -> Dict[str, Dict]:
        """按阶段对比，找出每个阶段的最佳结果"""
        experiments = self.manager.list_experiments()
        
        stage_best = {}
        
        for exp in experiments:
            stage = exp['stage']
            exp_dir = self.manager.get_experiment_by_number(exp['experiment_number'])
            summary_file = exp_dir / "results" / "experiment_summary.json"
            
            if not summary_file.exists():
                continue
            
            with open(summary_file, 'r') as f:
                summary = json.load(f)
            
            test_auc = summary.get('best_model', {}).get('test_roc_auc', 0)
            
            if stage not in stage_best or test_auc > stage_best[stage]['auc']:
                stage_best[stage] = {
                    'exp_number': exp['experiment_number'],
                    'method': exp['method_name'],
                    'auc': test_auc,
                    'timestamp': exp['timestamp']
                }
        
        return stage_best
    
    def generate_comparison_report(self, output_file: str = "EXPERIMENT_COMPARISON.md"):
        """生成完整的对比报告"""
        
        print("\n" + "="*80)
        print("📊 GENERATING EXPERIMENT COMPARISON REPORT")
        print("="*80 + "\n")
        
        # 1. 所有实验列表
        all_experiments = self.list_all_experiments()
        
        # 2. 按阶段最佳
        stage_best = self.compare_by_stage()
        
        # 3. 写入报告
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("# 🔬 Experiment Comparison Report\n\n")
            f.write(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Total Experiments**: {len(all_experiments)}\n\n")
            f.write("---\n\n")
            
            # 所有实验表格
            f.write("## 📋 All Experiments\n\n")
            f.write(all_experiments.to_markdown(index=False))
            f.write("\n\n---\n\n")
            
            # 最佳结果汇总
            f.write("## 🏆 Best Results by Stage\n\n")
            
            if stage_best:
                f.write("| Stage | Method | Test ROC-AUC | Experiment # |\n")
                f.write("|-------|--------|--------------|-------------|\n")
                
                for stage in sorted(stage_best.keys()):
                    best = stage_best[stage]
                    f.write(f"| {stage} | {best['method']} | {best['auc']:.4f} | Exp{best['exp_number']:03d} |\n")
            else:
                f.write("No completed experiments with results.\n")
            
            f.write("\n---\n\n")
            
            # 详细分析
            f.write("## 📈 Detailed Analysis\n\n")
            
            for stage in sorted(stage_best.keys()):
                f.write(f"### {stage}\n\n")
                
                # 获取该阶段所有实验
                stage_exps = [exp for exp in self.manager.list_experiments() 
                             if exp['stage'] == stage]
                
                if stage_exps:
                    f.write(f"**Total Experiments**: {len(stage_exps)}\n\n")
                    
                    # 收集该阶段所有结果
                    stage_results = []
                    for exp in stage_exps:
                        exp_dir = self.manager.get_experiment_by_number(exp['experiment_number'])
                        summary_file = exp_dir / "results" / "experiment_summary.json"
                        
                        if summary_file.exists():
                            with open(summary_file, 'r') as sf:
                                summary = json.load(sf)
                                test_auc = summary.get('best_model', {}).get('test_roc_auc', 0)
                                stage_results.append({
                                    'Exp #': f"Exp{exp['experiment_number']:03d}",
                                    'Method': exp['method_name'],
                                    'Test AUC': f"{test_auc:.4f}" if test_auc else "N/A"
                                })
                    
                    if stage_results:
                        stage_df = pd.DataFrame(stage_results)
                        f.write(stage_df.to_markdown(index=False))
                        f.write("\n\n")
                
                f.write("\n")
        
        print(f"✅ Comparison report saved to: {output_file}\n")
        
        return output_file
    
    def print_summary(self):
        """在终端打印简洁摘要"""
        print("\n" + "="*80)
        print("🔬 EXPERIMENT SUMMARY")
        print("="*80 + "\n")
        
        # 所有实验
        all_experiments = self.list_all_experiments()
        
        if all_experiments.empty:
            print("❌ No experiments found.\n")
            return
        
        print("📋 All Experiments:")
        print(all_experiments.to_string(index=False))
        print()
        
        # 按阶段最佳
        stage_best = self.compare_by_stage()
        
        if stage_best:
            print("\n🏆 Best Results by Stage:\n")
            print(f"{'Stage':<20} {'Method':<20} {'Test AUC':<12} {'Exp #'}")
            print("-" * 70)
            
            for stage in sorted(stage_best.keys()):
                best = stage_best[stage]
                print(f"{stage:<20} {best['method']:<20} {best['auc']:.4f}       Exp{best['exp_number']:03d}")
        
        print("\n" + "="*80 + "\n")
    
    def get_experiment_details(self, exp_number: int):
        """获取特定实验的详细信息"""
        exp_dir = self.manager.get_experiment_by_number(exp_number)
        
        if exp_dir is None:
            print(f"❌ Experiment {exp_number} not found.")
            return None
        
        # 读取元数据
        metadata_file = exp_dir / "experiment_metadata.json"
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # 读取结果摘要
        summary_file = exp_dir / "results" / "experiment_summary.json"
        summary = None
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                summary = json.load(f)
        
        print(f"\n{'='*80}")
        print(f"📊 Experiment {exp_number} Details")
        print(f"{'='*80}\n")
        
        print(f"🔬 **Stage**: {metadata['stage']}")
        print(f"🧪 **Method**: {metadata['method_name']}")
        print(f"📁 **Directory**: {metadata['directory']}")
        print(f"📅 **Created**: {metadata['created_at']}")
        print(f"📝 **Description**: {metadata.get('description', 'N/A')}")
        
        if summary:
            print(f"\n🏆 **Best Model**:")
            best = summary.get('best_model', {})
            print(f"   - Model: {best.get('model_name', 'N/A')}")
            if 'fingerprint_type' in best:
                print(f"   - Fingerprint: {best.get('fingerprint_type', 'N/A')}")
            print(f"   - Test ROC-AUC: {best.get('test_roc_auc', 'N/A'):.4f}")
            print(f"   - Test Accuracy: {best.get('test_accuracy', 'N/A'):.4f}")
            print(f"   - Test F1: {best.get('test_f1', 'N/A'):.4f}")
        
        print(f"\n{'='*80}\n")
        
        return {
            'metadata': metadata,
            'summary': summary,
            'directory': exp_dir
        }


# ============================================================================
# 命令行工具
# ============================================================================

def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Experiment Comparison Tool")
    parser.add_argument('--list', action='store_true', help='List all experiments')
    parser.add_argument('--summary', action='store_true', help='Print summary')
    parser.add_argument('--report', action='store_true', help='Generate comparison report')
    parser.add_argument('--details', type=int, metavar='EXP_NUM', help='Show details of experiment')
    
    args = parser.parse_args()
    
    comparator = ExperimentComparator()
    
    if args.list:
        df = comparator.list_all_experiments()
        print("\n" + df.to_string(index=False) + "\n")
    
    elif args.summary:
        comparator.print_summary()
    
    elif args.report:
        comparator.generate_comparison_report()
    
    elif args.details:
        comparator.get_experiment_details(args.details)
    
    else:
        # 默认显示摘要
        comparator.print_summary()


if __name__ == "__main__":
    main()
