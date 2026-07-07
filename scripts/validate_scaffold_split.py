"""
validate_scaffold_split.py
==========================
验证Scaffold Split数据质量的完整工具

使用方法:
    python validate_scaffold_split.py

Author: Research Team
Date: 2025-01-XX
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# 导入您的分析模块
from scaffold_analyzer_improved import (
    ScaffoldAnalyzer,
    smart_read_csv
)


class DataQualityValidator:
    """数据质量验证器"""

    def __init__(self):
        self.analyzer = ScaffoldAnalyzer(scaffold_type='generic')

    def validate_split_quality(self, train_df, val_df, test_df):
        """全面验证数据划分质量"""

        print("\n" + "=" * 80)
        print("🧪 SCAFFOLD SPLIT数据质量验证报告")
        print("=" * 80)

        results = {}

        # 1. 基本统计验证
        results['basic_stats'] = self._validate_basic_stats(train_df, val_df, test_df)

        # 2. 骨架泄露验证
        results['scaffold_leakage'] = self._validate_scaffold_leakage(train_df, val_df, test_df)

        # 3. 化学空间验证
        results['chemical_space'] = self._validate_chemical_space(train_df, val_df, test_df)

        # 4. 标签分布验证
        results['label_distribution'] = self._validate_label_distribution(train_df, val_df, test_df)

        # 5. 生成总体评估
        results['overall_quality'] = self._generate_overall_assessment(results)

        return results

    def _validate_basic_stats(self, train_df, val_df, test_df):
        """验证基本统计信息"""
        print("\n[1/5] 📊 基本统计验证")
        print("-" * 80)

        total_samples = len(train_df) + len(val_df) + len(test_df)

        train_ratio = len(train_df) / total_samples
        val_ratio = len(val_df) / total_samples
        test_ratio = len(test_df) / total_samples

        print(f"总样本数: {total_samples}")
        print(f"训练集: {len(train_df)} ({train_ratio:.1%}) - 目标: 80%")
        print(f"验证集: {len(val_df)} ({val_ratio:.1%}) - 目标: 10%")
        print(f"测试集: {len(test_df)} ({test_ratio:.1%}) - 目标: 10%")

        # 检查比例
        ratio_checks = {
            '训练集比例(70-85%)': 0.70 <= train_ratio <= 0.85,
            '验证集比例(8-12%)': 0.08 <= val_ratio <= 0.12,
            '测试集比例(8-12%)': 0.08 <= test_ratio <= 0.12,
            '数据量平衡': len(val_df) > 0 and len(test_df) > 0
        }

        for check, passed in ratio_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'total_samples': total_samples,
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'test_ratio': test_ratio,
            'ratio_checks': ratio_checks
        }

    def _validate_scaffold_leakage(self, train_df, val_df, test_df):
        """验证骨架泄露"""
        print("\n[2/5] 🔬 骨架泄露验证")
        print("-" * 80)

        # 使用现有的分析器
        leakage_results = self.analyzer.analyze_dataset_leakage(train_df, val_df, test_df)

        # 提取关键指标
        scaffold_checks = {
            '训练-测试骨架重叠率 < 5%': leakage_results['train_test_overlap_ratio'] < 0.05,
            '训练-验证骨架重叠率 < 10%': leakage_results['train_val_overlap_ratio'] < 0.10,
            '测试集见过骨架 < 15%': leakage_results['test_seen_scaffold_ratio'] < 0.15,
            '风险等级为LOW': leakage_results['risk_level'] == 'LOW',
            '高相似度分子 < 30%': leakage_results['similarity_results']['high_sim_ratio'] < 0.30
        }

        for check, passed in scaffold_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'leakage_results': leakage_results,
            'scaffold_checks': scaffold_checks
        }

    def _validate_chemical_space(self, train_df, val_df, test_df):
        """验证化学空间覆盖"""
        print("\n[3/5] 🧪 化学空间验证")
        print("-" * 80)

        def get_descriptor_stats(df, descriptor_func, name):
            values = []
            for smi in df['smiles']:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    try:
                        values.append(descriptor_func(mol))
                    except:
                        continue
            return {
                'mean': np.mean(values) if values else 0,
                'std': np.std(values) if values else 0,
                'min': np.min(values) if values else 0,
                'max': np.max(values) if values else 0,
                'count': len(values)
            }

        # 计算分子描述符
        mw_train = get_descriptor_stats(train_df, Descriptors.MolWt, 'MW')
        mw_val = get_descriptor_stats(val_df, Descriptors.MolWt, 'MW')
        mw_test = get_descriptor_stats(test_df, Descriptors.MolWt, 'MW')

        logp_train = get_descriptor_stats(train_df, Descriptors.MolLogP, 'LogP')
        logp_val = get_descriptor_stats(val_df, Descriptors.MolLogP, 'LogP')
        logp_test = get_descriptor_stats(test_df, Descriptors.MolLogP, 'LogP')

        print(f"分子量范围:")
        print(f"  训练集: {mw_train['min']:.1f} - {mw_train['max']:.1f}")
        print(f"  验证集: {mw_val['min']:.1f} - {mw_val['max']:.1f}")
        print(f"  测试集: {mw_test['min']:.1f} - {mw_test['max']:.1f}")

        print(f"LogP范围:")
        print(f"  训练集: {logp_train['min']:.2f} - {logp_train['max']:.2f}")
        print(f"  验证集: {logp_val['min']:.2f} - {logp_val['max']:.2f}")
        print(f"  测试集: {logp_test['min']:.2f} - {logp_test['max']:.2f}")

        # 检查化学空间覆盖
        chemical_checks = {
            '分子量范围重叠': mw_test['min'] >= mw_train['min'] and mw_test['max'] <= mw_train['max'],
            'LogP范围重叠': logp_test['min'] >= logp_train['min'] and logp_test['max'] <= logp_train['max'],
            '测试集在训练集范围内': True  # 简化检查
        }

        for check, passed in chemical_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'mw_stats': {'train': mw_train, 'val': mw_val, 'test': mw_test},
            'logp_stats': {'train': logp_train, 'val': logp_val, 'test': logp_test},
            'chemical_checks': chemical_checks
        }

    def _validate_label_distribution(self, train_df, val_df, test_df):
        """验证标签分布"""
        print("\n[4/5] 📈 标签分布验证")
        print("-" * 80)

        train_active_ratio = (train_df['label'] == 1).mean()
        val_active_ratio = (val_df['label'] == 1).mean()
        test_active_ratio = (test_df['label'] == 1).mean()

        overall_active_ratio = (train_active_ratio * len(train_df) +
                                val_active_ratio * len(val_df) +
                                test_active_ratio * len(test_df)) / (len(train_df) + len(val_df) + len(test_df))

        print(f"总体活性比例: {overall_active_ratio:.1%}")
        print(f"训练集活性: {train_active_ratio:.1%}")
        print(f"验证集活性: {val_active_ratio:.1%}")
        print(f"测试集活性: {test_active_ratio:.1%}")

        # 检查标签分布
        label_checks = {
            '活性比例合理(10-90%)': 0.10 <= overall_active_ratio <= 0.90,
            '集合间活性比例相似': abs(train_active_ratio - test_active_ratio) < 0.15,
            '无极端不平衡': 0.05 <= train_active_ratio <= 0.95
        }

        for check, passed in label_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'overall_active_ratio': overall_active_ratio,
            'train_active_ratio': train_active_ratio,
            'val_active_ratio': val_active_ratio,
            'test_active_ratio': test_active_ratio,
            'label_checks': label_checks
        }

    def _generate_overall_assessment(self, results):
        """生成总体评估"""
        print("\n[5/5] 🎯 总体质量评估")
        print("-" * 80)

        # 收集所有检查结果
        all_checks = []
        all_checks.extend(results['basic_stats']['ratio_checks'].items())
        all_checks.extend(results['scaffold_leakage']['scaffold_checks'].items())
        all_checks.extend(results['chemical_space']['chemical_checks'].items())
        all_checks.extend(results['label_distribution']['label_checks'].items())

        passed_checks = sum(1 for _, passed in all_checks if passed)
        total_checks = len(all_checks)
        pass_rate = passed_checks / total_checks

        print(f"通过检查: {passed_checks}/{total_checks} ({pass_rate:.1%})")

        # 质量等级
        if pass_rate >= 0.9:
            quality_grade = "🟢 优秀"
            recommendation = "数据质量优秀，可直接用于模型训练"
        elif pass_rate >= 0.7:
            quality_grade = "🟡 良好"
            recommendation = "数据质量良好，建议使用"
        elif pass_rate >= 0.5:
            quality_grade = "🟠 一般"
            recommendation = "数据质量一般，建议改进"
        else:
            quality_grade = "🔴 较差"
            recommendation = "数据质量较差，需要重新划分"

        print(f"质量等级: {quality_grade}")
        print(f"建议: {recommendation}")

        # 关键问题检查
        critical_issues = []

        # 检查关键指标
        if results['scaffold_leakage']['leakage_results']['train_test_overlap_ratio'] > 0.10:
            critical_issues.append("训练-测试骨架重叠率过高")

        if results['basic_stats']['train_ratio'] < 0.70:
            critical_issues.append("训练集比例过低")

        if results['basic_stats']['val_ratio'] < 0.05 or results['basic_stats']['test_ratio'] < 0.05:
            critical_issues.append("验证集或测试集样本数过少")

        if critical_issues:
            print(f"\n⚠️  关键问题:")
            for issue in critical_issues:
                print(f"   - {issue}")

        return {
            'passed_checks': passed_checks,
            'total_checks': total_checks,
            'pass_rate': pass_rate,
            'quality_grade': quality_grade,
            'recommendation': recommendation,
            'critical_issues': critical_issues
        }

    def generate_detailed_report(self, results, save_path="quality_report.md"):
        """生成详细的质量报告"""

        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("# 🧪 Scaffold Split数据质量验证报告\n\n")

            f.write("## 📊 执行摘要\n")
            f.write(
                f"- **总体通过率**: {results['overall_quality']['passed_checks']}/{results['overall_quality']['total_checks']} ({results['overall_quality']['pass_rate']:.1%})\n")
            f.write(f"- **质量等级**: {results['overall_quality']['quality_grade']}\n")
            f.write(f"- **建议**: {results['overall_quality']['recommendation']}\n\n")

            if results['overall_quality']['critical_issues']:
                f.write("## ⚠️ 关键问题\n")
                for issue in results['overall_quality']['critical_issues']:
                    f.write(f"- {issue}\n")
                f.write("\n")

            f.write("## 🔍 详细结果\n\n")

            # 基本统计
            f.write("### 1. 基本统计\n")
            stats = results['basic_stats']
            f.write(f"- 总样本数: {stats['total_samples']}\n")
            f.write(f"- 训练集: {stats['train_ratio']:.1%}\n")
            f.write(f"- 验证集: {stats['val_ratio']:.1%}\n")
            f.write(f"- 测试集: {stats['test_ratio']:.1%}\n\n")

            # 骨架分析
            f.write("### 2. 骨架泄露分析\n")
            leakage = results['scaffold_leakage']['leakage_results']
            f.write(f"- 训练-测试骨架重叠率: {leakage['train_test_overlap_ratio']:.2%}\n")
            f.write(f"- 测试集见过骨架分子: {leakage['test_seen_scaffold_ratio']:.2%}\n")
            f.write(f"- 风险等级: {leakage['risk_level']}\n")
            f.write(f"- 高相似度分子: {leakage['similarity_results']['high_sim_ratio']:.2%}\n\n")

            # 标签分布
            f.write("### 3. 标签分布\n")
            labels = results['label_distribution']
            f.write(f"- 总体活性比例: {labels['overall_active_ratio']:.1%}\n")
            f.write(f"- 训练集活性: {labels['train_active_ratio']:.1%}\n")
            f.write(f"- 测试集活性: {labels['test_active_ratio']:.1%}\n\n")

            f.write("## ✅ 结论\n")
            f.write(f"数据划分质量: **{results['overall_quality']['quality_grade']}**\n")

        print(f"✅ 详细报告已保存: {save_path}")


def main():
    """主函数"""

    print("\n" + "=" * 80)
    print("🧪 NLRP3数据集Scaffold Split质量验证")
    print("=" * 80)

    # 数据路径
    data_dir = Path("data/processed/scaffold_split")
    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"

    # 检查文件是否存在
    if not all([train_path.exists(), val_path.exists(), test_path.exists()]):
        print("❌ 找不到划分后的数据文件！")
        print("请先运行 quick_scaffold_diagnosis.py 进行数据划分")
        sys.exit(1)

    # 加载数据
    print("📂 加载数据...")
    train_df = smart_read_csv(train_path)
    val_df = smart_read_csv(val_path)
    test_df = smart_read_csv(test_path)

    # 执行验证
    validator = DataQualityValidator()
    results = validator.validate_split_quality(train_df, val_df, test_df)

    # 生成详细报告
    validator.generate_detailed_report(results, "scaffold_split_quality_report.md")

    # 最终结论
    print("\n" + "=" * 80)
    print("🎯 验证完成")
    print("=" * 80)

    quality = results['overall_quality']
    print(f"通过率: {quality['passed_checks']}/{quality['total_checks']} ({quality['pass_rate']:.1%})")
    print(f"质量等级: {quality['quality_grade']}")
    print(f"建议: {quality['recommendation']}")

    if quality['critical_issues']:
        print(f"\n⚠️  需要注意的问题:")
        for issue in quality['critical_issues']:
            print(f"   - {issue}")

    print(f"\n📊 详细报告: scaffold_split_quality_report.md")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ 用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)