"""
validate_enhanced_dataset.py
============================
专门验证增强数据集 enhanced_dataset_with_decoys.csv 的质量

使用方法:
    python validate_enhanced_dataset.py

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
    smart_read_csv,
    perform_scaffold_split_improved
)


class EnhancedDatasetValidator:
    """增强数据集验证器"""

    def __init__(self):
        self.analyzer = ScaffoldAnalyzer(scaffold_type='generic')

    def validate_enhanced_dataset(self, enhanced_path, original_path):
        """全面验证增强数据集质量"""

        print("\n" + "=" * 80)
        print("🧪 增强数据集质量验证报告")
        print("=" * 80)

        # 1. 加载数据
        print("\n[1/5] 📂 加载数据...")
        enhanced_df = smart_read_csv(enhanced_path)
        original_df = smart_read_csv(original_path)

        results = {}

        # 2. 基本增强效果验证
        results['enhancement_effect'] = self._validate_enhancement_effect(enhanced_df, original_df)

        # 3. 骨架质量验证
        results['scaffold_quality'] = self._validate_scaffold_quality(enhanced_df, original_df)

        # 4. 化学空间验证
        results['chemical_space'] = self._validate_chemical_space(enhanced_df, original_df)

        # 5. 标签分布验证
        results['label_distribution'] = self._validate_label_distribution(enhanced_df, original_df)

        # 6. 生成总体评估
        results['overall_quality'] = self._generate_overall_assessment(results)

        return results, enhanced_df, original_df

    def _validate_enhancement_effect(self, enhanced_df, original_df):
        """验证增强效果"""
        print("\n[2/5] 📈 增强效果验证")
        print("-" * 80)

        # 基本统计
        original_size = len(original_df)
        enhanced_size = len(enhanced_df)
        size_increase = enhanced_size - original_size
        size_increase_ratio = size_increase / original_size

        print(f"原始数据集: {original_size} 分子")
        print(f"增强数据集: {enhanced_size} 分子")
        print(f"增加数量: {size_increase} 分子 (+{size_increase_ratio:.1%})")

        # 检查是否有新增分子
        original_smiles = set(original_df['smiles'])
        enhanced_smiles = set(enhanced_df['smiles'])
        new_smiles = enhanced_smiles - original_smiles
        preserved_smiles = enhanced_smiles & original_smiles

        print(f"新增分子: {len(new_smiles)}")
        print(f"保留分子: {len(preserved_smiles)}")

        # 标签统计
        original_active = (original_df['label'] == 1).sum()
        enhanced_active = (enhanced_df['label'] == 1).sum()
        active_increase = enhanced_active - original_active

        print(f"原始活性分子: {original_active}")
        print(f"增强活性分子: {enhanced_active}")
        print(f"活性分子变化: {active_increase}")

        # 增强效果检查
        enhancement_checks = {
            '有新增分子': len(new_smiles) > 0,
            '分子数量增加 > 10%': size_increase_ratio > 0.10,
            '活性分子数量不变': active_increase == 0,  # DUD-E应该只增加非活性
            '无数据丢失': len(preserved_smiles) == len(original_smiles)
        }

        for check, passed in enhancement_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'original_size': original_size,
            'enhanced_size': enhanced_size,
            'size_increase': size_increase,
            'size_increase_ratio': size_increase_ratio,
            'new_smiles_count': len(new_smiles),
            'preserved_smiles_count': len(preserved_smiles),
            'active_increase': active_increase,
            'enhancement_checks': enhancement_checks
        }

    def _validate_scaffold_quality(self, enhanced_df, original_df):
        """验证骨架质量"""
        print("\n[3/5] 🔬 骨架质量验证")
        print("-" * 80)

        # 提取骨架
        original_scaffolds = self.analyzer.extract_scaffolds(original_df)
        enhanced_scaffolds = self.analyzer.extract_scaffolds(enhanced_df)

        original_unique = set(original_scaffolds.values())
        enhanced_unique = set(enhanced_scaffolds.values())

        new_scaffolds = enhanced_unique - original_unique
        preserved_scaffolds = enhanced_unique & original_unique

        scaffold_increase = len(enhanced_unique) - len(original_unique)
        scaffold_increase_ratio = scaffold_increase / len(original_unique) if len(original_unique) > 0 else 0

        print(f"原始唯一骨架: {len(original_unique)}")
        print(f"增强唯一骨架: {len(enhanced_unique)}")
        print(f"新增骨架: {len(new_scaffolds)} (+{scaffold_increase_ratio:.1%})")

        # 骨架分布分析
        enhanced_scaffold_counts = {}
        for scaffold in enhanced_scaffolds.values():
            enhanced_scaffold_counts[scaffold] = enhanced_scaffold_counts.get(scaffold, 0) + 1

        max_scaffold_size = max(enhanced_scaffold_counts.values()) if enhanced_scaffold_counts else 0
        avg_scaffold_size = sum(enhanced_scaffold_counts.values()) / len(enhanced_scaffold_counts) if enhanced_scaffold_counts else 0

        print(f"最大骨架大小: {max_scaffold_size}")
        print(f"平均骨架大小: {avg_scaffold_size:.2f}")

        # 按标签分析骨架
        enhanced_active = enhanced_df[enhanced_df['label'] == 1]
        enhanced_inactive = enhanced_df[enhanced_df['label'] == 0]

        active_scaffolds = self.analyzer.extract_scaffolds(enhanced_active)
        inactive_scaffolds = self.analyzer.extract_scaffolds(enhanced_inactive)

        active_unique = set(active_scaffolds.values())
        inactive_unique = set(inactive_scaffolds.values())

        overlap_ratio = len(active_unique & inactive_unique) / len(active_unique) if active_unique else 0

        print(f"活性分子唯一骨架: {len(active_unique)}")
        print(f"非活性分子唯一骨架: {len(inactive_unique)}")
        print(f"活性/非活性骨架重叠率: {overlap_ratio:.2%}")

        # 骨架质量检查
        scaffold_checks = {
            '有新增骨架': len(new_scaffolds) > 0,
            '骨架多样性增加 > 5%': scaffold_increase_ratio > 0.05,
            '最大骨架大小 < 50': max_scaffold_size < 50,
            '分子/骨架比合理(1.5-5.0)': 1.5 <= (len(enhanced_df)/len(enhanced_unique)) <= 5.0,
            '活性/非活性骨架重叠 < 40%': overlap_ratio < 0.40
        }

        for check, passed in scaffold_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'original_unique_scaffolds': len(original_unique),
            'enhanced_unique_scaffolds': len(enhanced_unique),
            'new_scaffolds_count': len(new_scaffolds),
            'scaffold_increase_ratio': scaffold_increase_ratio,
            'max_scaffold_size': max_scaffold_size,
            'avg_scaffold_size': avg_scaffold_size,
            'active_inactive_overlap': overlap_ratio,
            'scaffold_checks': scaffold_checks
        }

    def _validate_chemical_space(self, enhanced_df, original_df):
        """验证化学空间"""
        print("\n[4/5] 🧪 化学空间验证")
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
                'max': np.max(values) if values else 0
            }

        # 计算分子描述符
        mw_original = get_descriptor_stats(original_df, Descriptors.MolWt, 'MW')
        mw_enhanced = get_descriptor_stats(enhanced_df, Descriptors.MolWt, 'MW')

        logp_original = get_descriptor_stats(original_df, Descriptors.MolLogP, 'LogP')
        logp_enhanced = get_descriptor_stats(enhanced_df, Descriptors.MolLogP, 'LogP')

        print(f"分子量范围:")
        print(f"  原始: {mw_original['min']:.1f} - {mw_original['max']:.1f}")
        print(f"  增强: {mw_enhanced['min']:.1f} - {mw_enhanced['max']:.1f}")

        print(f"LogP范围:")
        print(f"  原始: {logp_original['min']:.2f} - {logp_original['max']:.2f}")
        print(f"  增强: {logp_enhanced['min']:.2f} - {logp_enhanced['max']:.2f}")

        # 化学空间检查
        chemical_checks = {
            '分子量范围合理': mw_enhanced['min'] >= 100 and mw_enhanced['max'] <= 800,
            'LogP范围合理': logp_enhanced['min'] >= -5 and logp_enhanced['max'] <= 8,
            '化学空间扩展': mw_enhanced['max'] - mw_enhanced['min'] >= mw_original['max'] - mw_original['min']
        }

        for check, passed in chemical_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'mw_stats': {'original': mw_original, 'enhanced': mw_enhanced},
            'logp_stats': {'original': logp_original, 'enhanced': logp_enhanced},
            'chemical_checks': chemical_checks
        }

    def _validate_label_distribution(self, enhanced_df, original_df):
        """验证标签分布"""
        print("\n[5/5] 📊 标签分布验证")
        print("-" * 80)

        original_active_ratio = (original_df['label'] == 1).mean()
        enhanced_active_ratio = (enhanced_df['label'] == 1).mean()

        print(f"原始数据集活性比例: {original_active_ratio:.1%}")
        print(f"增强数据集活性比例: {enhanced_active_ratio:.1%}")

        # 检查新增分子的标签分布（应该主要是非活性）
        original_smiles = set(original_df['smiles'])
        new_molecules = enhanced_df[~enhanced_df['smiles'].isin(original_smiles)]

        if len(new_molecules) > 0:
            new_active_ratio = (new_molecules['label'] == 1).mean()
            print(f"新增分子中活性比例: {new_active_ratio:.1%}")
        else:
            new_active_ratio = 0
            print(f"新增分子中活性比例: 无新增分子")

        # 标签分布检查
        label_checks = {
            '活性比例合理(10-50%)': 0.10 <= enhanced_active_ratio <= 0.50,
            '新增分子主要为非活性': new_active_ratio < 0.10,  # DUD-E诱饵应该是非活性
            '标签分布平衡': enhanced_active_ratio > 0.05 and enhanced_active_ratio < 0.95
        }

        for check, passed in label_checks.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check}")

        return {
            'original_active_ratio': original_active_ratio,
            'enhanced_active_ratio': enhanced_active_ratio,
            'new_active_ratio': new_active_ratio,
            'label_checks': label_checks
        }

    def _generate_overall_assessment(self, results):
        """生成总体评估"""
        print("\n" + "=" * 80)
        print("🎯 总体质量评估")
        print("=" * 80)

        # 收集所有检查结果
        all_checks = []
        all_checks.extend(results['enhancement_effect']['enhancement_checks'].items())
        all_checks.extend(results['scaffold_quality']['scaffold_checks'].items())
        all_checks.extend(results['chemical_space']['chemical_checks'].items())
        all_checks.extend(results['label_distribution']['label_checks'].items())

        passed_checks = sum(1 for _, passed in all_checks if passed)
        total_checks = len(all_checks)
        pass_rate = passed_checks / total_checks

        print(f"通过检查: {passed_checks}/{total_checks} ({pass_rate:.1%})")

        # 质量等级
        if pass_rate >= 0.8:
            quality_grade = "🟢 优秀"
            recommendation = "增强数据集质量优秀，可直接用于模型训练"
        elif pass_rate >= 0.6:
            quality_grade = "🟡 良好"
            recommendation = "增强数据集质量良好，建议使用"
        elif pass_rate >= 0.4:
            quality_grade = "🟠 一般"
            recommendation = "增强数据集质量一般，建议改进"
        else:
            quality_grade = "🔴 较差"
            recommendation = "增强数据集质量较差，需要重新生成"

        print(f"质量等级: {quality_grade}")
        print(f"建议: {recommendation}")

        # 关键问题检查
        critical_issues = []

        enhancement = results['enhancement_effect']
        scaffold = results['scaffold_quality']
        labels = results['label_distribution']

        if enhancement['new_smiles_count'] == 0:
            critical_issues.append("没有新增分子，增强失败")
        if enhancement['size_increase_ratio'] < 0.10:
            critical_issues.append("分子数量增加不足10%")
        if scaffold['max_scaffold_size'] > 100:
            critical_issues.append("存在过大的骨架(>100个分子)")
        if labels['new_active_ratio'] > 0.20:
            critical_issues.append("新增分子中活性比例过高")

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

    def test_scaffold_split(self, enhanced_df):
        """测试对增强数据集进行Scaffold Split"""
        print("\n" + "=" * 80)
        print("🧪 测试增强数据集的Scaffold Split")
        print("=" * 80)

        print(f"数据集大小: {len(enhanced_df)} 分子")

        # 执行Scaffold Split
        train_df, val_df, test_df = perform_scaffold_split_improved(
            enhanced_df,
            test_size=0.1,
            val_size=0.1,
            random_state=42,
            max_scaffold_size=20
        )

        print(f"\n✅ Scaffold Split成功:")
        print(f"   训练集: {len(train_df)} ({len(train_df)/len(enhanced_df)*100:.1f}%)")
        print(f"   验证集: {len(val_df)} ({len(val_df)/len(enhanced_df)*100:.1f}%)")
        print(f"   测试集: {len(test_df)} ({len(test_df)/len(enhanced_df)*100:.1f}%)")

        # 验证骨架不重叠
        train_scaffolds = set(self.analyzer.get_scaffold(s) for s in train_df['smiles'] if self.analyzer.get_scaffold(s))
        test_scaffolds = set(self.analyzer.get_scaffold(s) for s in test_df['smiles'] if self.analyzer.get_scaffold(s))

        overlap = train_scaffolds & test_scaffolds
        print(f"\n🔍 骨架不重叠验证:")
        print(f"   训练集骨架: {len(train_scaffolds)}")
        print(f"   测试集骨架: {len(test_scaffolds)}")
        print(f"   重叠骨架: {len(overlap)}")

        if len(overlap) == 0:
            print("   ✅ 完美! 训练集和测试集骨架完全不重叠")
            return True
        else:
            print(f"   ⚠️  有 {len(overlap)} 个重叠骨架")
            return False

    def generate_detailed_report(self, results, save_path="enhanced_dataset_quality_report.md"):
        """生成详细的质量报告"""

        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("# 🧪 增强数据集质量验证报告\n\n")

            f.write("## 📊 执行摘要\n")
            f.write(f"- **总体通过率**: {results['overall_quality']['passed_checks']}/{results['overall_quality']['total_checks']} ({results['overall_quality']['pass_rate']:.1%})\n")
            f.write(f"- **质量等级**: {results['overall_quality']['quality_grade']}\n")
            f.write(f"- **建议**: {results['overall_quality']['recommendation']}\n\n")

            if results['overall_quality']['critical_issues']:
                f.write("## ⚠️ 关键问题\n")
                for issue in results['overall_quality']['critical_issues']:
                    f.write(f"- {issue}\n")
                f.write("\n")

            f.write("## 🔍 详细结果\n\n")

            # 增强效果
            f.write("### 1. 增强效果\n")
            enhancement = results['enhancement_effect']
            f.write(f"- 原始数据集: {enhancement['original_size']} 分子\n")
            f.write(f"- 增强数据集: {enhancement['enhanced_size']} 分子\n")
            f.write(f"- 增加数量: {enhancement['size_increase']} 分子 (+{enhancement['size_increase_ratio']:.1%})\n")
            f.write(f"- 新增分子: {enhancement['new_smiles_count']}\n\n")

            # 骨架质量
            f.write("### 2. 骨架质量\n")
            scaffold = results['scaffold_quality']
            f.write(f"- 原始唯一骨架: {scaffold['original_unique_scaffolds']}\n")
            f.write(f"- 增强唯一骨架: {scaffold['enhanced_unique_scaffolds']}\n")
            f.write(f"- 新增骨架: {scaffold['new_scaffolds_count']} (+{scaffold['scaffold_increase_ratio']:.1%})\n")
            f.write(f"- 最大骨架大小: {scaffold['max_scaffold_size']}\n")
            f.write(f"- 活性/非活性骨架重叠: {scaffold['active_inactive_overlap']:.2%}\n\n")

            # 标签分布
            f.write("### 3. 标签分布\n")
            labels = results['label_distribution']
            f.write(f"- 原始活性比例: {labels['original_active_ratio']:.1%}\n")
            f.write(f"- 增强活性比例: {labels['enhanced_active_ratio']:.1%}\n")
            f.write(f"- 新增分子活性比例: {labels['new_active_ratio']:.1%}\n\n")

            f.write("## ✅ 结论\n")
            f.write(f"增强数据集质量: **{results['overall_quality']['quality_grade']}**\n")

        print(f"✅ 详细报告已保存: {save_path}")


def main():
    """主函数"""

    print("\n" + "=" * 80)
    print("🧪 NLRP3增强数据集质量验证")
    print("=" * 80)

    # 数据路径
    data_dir = Path("data/processed")
    enhanced_path = data_dir / "enhanced_dataset_with_decoys.csv"
    original_path = data_dir / "nlrp3_labeled_data.csv"

    # 检查文件是否存在
    if not enhanced_path.exists():
        print(f"❌ 增强数据集不存在: {enhanced_path}")
        print("请先运行 custom_dude_decoy_generator.py 生成增强数据集")
        sys.exit(1)

    if not original_path.exists():
        print(f"❌ 原始数据集不存在: {original_path}")
        sys.exit(1)

    # 执行验证
    validator = EnhancedDatasetValidator()
    results, enhanced_df, original_df = validator.validate_enhanced_dataset(enhanced_path, original_path)

    # 生成详细报告
    validator.generate_detailed_report(results, "enhanced_dataset_quality_report.md")

    # 测试Scaffold Split
    choice = input("\n是否测试增强数据集的Scaffold Split? (y/n): ").strip().lower()
    if choice == 'y':
        split_success = validator.test_scaffold_split(enhanced_df)
        if split_success:
            print("✅ Scaffold Split测试通过!")
        else:
            print("⚠️ Scaffold Split存在骨架重叠")

    # 最终结论
    print("\n" + "=" * 80)
    print("🎯 验证完成")
    print("=" * 80)

    quality = results['overall_quality']
    print(f"通过率: {quality['passed_checks']}/{quality['total_checks']} ({quality['pass_rate']:.1%})")
    print(f"质量等级: {quality['quality_grade']}")
    print(f"建议: {quality['recommendation']}")

    if quality['critical_issues']:
        print(f"\n⚠️  关键问题:")
        for issue in quality['critical_issues']:
            print(f"   - {issue}")

    print(f"\n📊 详细报告: enhanced_dataset_quality_report.md")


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