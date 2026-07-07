"""
quick_scaffold_diagnosis.py
===========================
快速诊断NLRP3数据集的骨架泄露问题 - 改进版

使用方法:
    python quick_scaffold_diagnosis.py

Author: Research Team
Date: 2025-01-XX
Version: 2.0 - 支持8:1:1精确划分
"""

import sys
from pathlib import Path
import pandas as pd

# ✅ 导入改进版模块
from scaffold_analyzer_improved import (
    ScaffoldAnalyzer,
    smart_read_csv,
    perform_scaffold_split_improved  # 使用改进版本
)


def main():
    """主函数"""

    print("\n" + "="*80)
    print("🔬 NLRP3数据集骨架泄露诊断工具 (改进版 - 8:1:1划分)")
    print("="*80)

    # 1. 检查数据文件
    data_dir = Path("data/processed")
    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"
    full_data_path = data_dir / "nlrp3_labeled_data.csv"

    print("\n[1/4] 检查数据文件...")

    # 检查是否有已划分的数据
    has_split_files = all([train_path.exists(), val_path.exists(), test_path.exists()])

    if not has_split_files:
        print("❌ 未找到已划分的数据集！")
        print(f"   需要: train.csv, val.csv, test.csv")
        print(f"   位置: {data_dir}")

        # 检查是否有完整数据集
        if full_data_path.exists():
            print(f"\n✅ 找到完整数据集: {full_data_path}")

            choice = input("\n是否现在执行改进版Scaffold Split划分数据? (y/n): ").strip().lower()
            if choice == 'y':
                print("\n正在使用改进版算法划分数据...")
                df = smart_read_csv(full_data_path)

                # ✅ 使用改进版函数，精确8:1:1划分
                train_df, val_df, test_df = perform_scaffold_split_improved(
                    df,
                    test_size=0.1,      # 测试集10%
                    val_size=0.1,       # 验证集10%
                    random_state=42,
                    max_scaffold_size=20  # 限制最大骨架大小
                )

                # 保存
                train_df.to_csv(train_path, index=False)
                val_df.to_csv(val_path, index=False)
                test_df.to_csv(test_path, index=False)

                print(f"\n✅ 数据已保存到 {data_dir}")
                print(f"📊 最终比例:")
                print(f"   训练集: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
                print(f"   验证集: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
                print(f"   测试集: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
            else:
                print("\n❌ 无法继续诊断，请先划分数据")
                sys.exit(0)
        else:
            print(f"\n❌ 也未找到完整数据集: {full_data_path}")
            sys.exit(1)

    print("✅ 数据文件检查通过")

    # 2. 加载数据（✅ 使用 smart_read_csv）
    print("\n[2/4] 加载数据...")
    train_df = smart_read_csv(train_path)
    val_df = smart_read_csv(val_path)
    test_df = smart_read_csv(test_path)

    print(f"\n   标签分布:")
    print(f"   训练集 - Active: {(train_df['label']==1).sum()} ({(train_df['label']==1).sum()/len(train_df)*100:.1f}%)")
    print(f"   验证集 - Active: {(val_df['label']==1).sum()} ({(val_df['label']==1).sum()/len(val_df)*100:.1f}%)")
    print(f"   测试集 - Active: {(test_df['label']==1).sum()} ({(test_df['label']==1).sum()/len(test_df)*100:.1f}%)")

    # 3. 执行骨架分析
    print("\n[3/4] 执行骨架泄露分析...")

    analyzer = ScaffoldAnalyzer(scaffold_type='generic')

    save_dir = Path("results/scaffold_diagnosis")
    save_dir.mkdir(parents=True, exist_ok=True)

    results = analyzer.analyze_dataset_leakage(
        train_df, val_df, test_df,
        save_dir=save_dir
    )

    # 4. 生成诊断报告
    print("\n[4/4] 生成诊断报告...")

    report_path = save_dir / "diagnosis_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("NLRP3数据集骨架泄露诊断报告 (改进版)\n")
        f.write("="*80 + "\n\n")

        f.write("1. 数据集信息\n")
        f.write("-"*80 + "\n")
        f.write(f"训练集: {len(train_df)} 分子, {results['train_unique_scaffolds']} 唯一骨架\n")
        f.write(f"验证集: {len(val_df)} 分子, {results['val_unique_scaffolds']} 唯一骨架\n")
        f.write(f"测试集: {len(test_df)} 分子, {results['test_unique_scaffolds']} 唯一骨架\n\n")

        f.write("2. 骨架重叠分析\n")
        f.write("-"*80 + "\n")
        f.write(f"训练-测试骨架重叠率: {results['train_test_overlap_ratio']:.2%}\n")
        f.write(f"训练-验证骨架重叠率: {results['train_val_overlap_ratio']:.2%}\n")
        f.write(f"测试集见过骨架的分子占比: {results['test_seen_scaffold_ratio']:.2%}\n\n")

        f.write("3. 风险评估\n")
        f.write("-"*80 + "\n")
        f.write(f"风险等级: {results['risk_level']}\n\n")

        if results['risk_level'] == 'CRITICAL':
            f.write("🚨🚨🚨 严重警告！\n")
            f.write("必须使用Scaffold Split重新划分数据集。\n\n")
        elif results['risk_level'] == 'HIGH':
            f.write("⚠️⚠️ 高风险警告！\n")
            f.write("强烈建议使用Scaffold Split。\n\n")

        f.write("="*80 + "\n")

    print(f"✅ 诊断报告已保存到: {report_path}")

    # 5. 交互
    print("\n" + "="*80)
    print("📋 诊断完成")
    print("="*80)

    print(f"\n🎯 关键结果:")
    print(f"   风险等级: {results['risk_level']}")
    print(f"   训练-测试骨架重叠率: {results['train_test_overlap_ratio']:.2%}")
    print(f"   测试集见过骨架占比: {results['test_seen_scaffold_ratio']:.2%}")

    if results['risk_level'] in ['CRITICAL', 'HIGH']:
        print("\n⚠️  严重警告：检测到数据泄露！")
        print("\n💡 建议: 使用改进版Scaffold Split重新划分数据")

        choice = input("\n是否现在重新划分? (y/n): ").strip().lower()

        if choice == 'y':
            print("\n正在使用改进版算法重新划分数据...")
            df = smart_read_csv(full_data_path)

            # ✅ 使用改进版函数
            train_df_new, val_df_new, test_df_new = perform_scaffold_split_improved(
                df,
                test_size=0.1,
                val_size=0.1,
                random_state=42,
                max_scaffold_size=20
            )

            # 保存为新文件
            scaffold_dir = data_dir / "scaffold_split_improved"
            scaffold_dir.mkdir(exist_ok=True)

            train_df_new.to_csv(scaffold_dir / "train.csv", index=False)
            val_df_new.to_csv(scaffold_dir / "val.csv", index=False)
            test_df_new.to_csv(scaffold_dir / "test.csv", index=False)

            print(f"\n✅ 改进版Scaffold Split数据已保存到: {scaffold_dir}")
            print(f"📊 最终比例:")
            print(f"   训练集: {len(train_df_new)} ({len(train_df_new)/len(df)*100:.1f}%)")
            print(f"   验证集: {len(val_df_new)} ({len(val_df_new)/len(df)*100:.1f}%)")
            print(f"   测试集: {len(test_df_new)} ({len(test_df_new)/len(df)*100:.1f}%)")

    else:
        print("\n✅ 数据质量良好！")

    print("\n📊 完整报告位置:")
    print(f"   - JSON: {save_dir / 'scaffold_leakage_report.json'}")
    print(f"   - 文本: {report_path}")
    print(f"   - 可视化: {save_dir / 'scaffold_distribution.png'}")

    print("\n✅ 诊断完成！")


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