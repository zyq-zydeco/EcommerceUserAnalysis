"""
电商用户消费行为数据挖掘分析项目 - 主程序入口
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 添加src目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import DataProcessor
from src.feature_engineering import FeatureEngineer
from src.clustering import UserClustering
from src.apriori_analysis import AprioriAnalyzer
from src.analysis_metrics import MetricsAnalyzer
from src.visualization import Visualizer
from src.ai_assistant import AIAssistant

# 配置路径
DATA_PATH = "data/user_behavior.csv"
OUTPUT_DIR = "output"


def ensure_directories():
    """确保必要的目录存在"""
    try:
        # 检查并创建目录
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)

        figures_dir = os.path.join(OUTPUT_DIR, "figures")
        if not os.path.exists(figures_dir):
            os.makedirs(figures_dir)

        data_dir = "data"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

        print("目录检查完成")
    except Exception as e:
        print(f"创建目录时出现警告: {e}")
        # 如果目录已存在，继续运行
        pass


def generate_sample_data():
    """如果没有数据文件，生成示例数据"""
    if os.path.exists(DATA_PATH):
        print(f"数据文件已存在: {DATA_PATH}")
        return

    print("未找到数据文件，正在生成示例数据...")

    try:
        np.random.seed(42)
        n_records = 50000

        # 生成模拟数据
        data = {
            'user_id': np.random.randint(1, 5000, n_records),
            'item_id': np.random.randint(1, 500, n_records),
            'category_id': np.random.randint(1, 50, n_records),
            'behavior_type': np.random.choice(['pv', 'fav', 'cart', 'buy'], n_records, p=[0.7, 0.1, 0.1, 0.1]),
            'timestamp': pd.Timestamp('2024-01-01').timestamp() + np.random.randint(0, 90 * 24 * 3600, n_records)
        }

        df = pd.DataFrame(data)
        df.to_csv(DATA_PATH, index=False)
        print(f"示例数据已生成: {DATA_PATH}")
        print(f"数据量: {len(df):,} 条记录")
    except Exception as e:
        print(f"生成示例数据失败: {e}")
        print("请手动准备数据文件或运行 generate_data.py 生成数据")


def main():
    """主函数"""
    print("=" * 60)
    print("电商用户消费行为数据挖掘分析系统")
    print("=" * 60)

    # 确保目录和数据存在
    ensure_directories()
    generate_sample_data()

    # 检查数据文件是否存在
    if not os.path.exists(DATA_PATH):
        print(f"\n错误: 数据文件不存在: {DATA_PATH}")
        print("请运行 python generate_data.py 生成数据文件")
        return None

    # ==================== 1. 数据处理 ====================
    print("\n" + "=" * 50)
    print("第一步：数据处理")
    print("=" * 50)

    try:
        processor = DataProcessor(DATA_PATH)
        df, initial_user_features = processor.run_pipeline()

        if df is None or df.empty:
            print("错误: 数据加载失败")
            return None

    except Exception as e:
        print(f"数据处理失败: {e}")
        return None

    # ==================== 2. 特征工程 ====================
    print("\n" + "=" * 50)
    print("第二步：特征工程")
    print("=" * 50)

    try:
        engineer = FeatureEngineer(df, initial_user_features)
        user_features, clustering_cols = engineer.run_pipeline()

        if user_features is None or user_features.empty:
            print("错误: 特征工程失败")
            return None

    except Exception as e:
        print(f"特征工程失败: {e}")
        return None

    # AI辅助特征工程建议（可选）
    try:
        df_info = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': {str(k): str(v) for k, v in df.dtypes.to_dict().items()},
            'missing': df.isnull().sum().to_dict()
        }

        ai = AIAssistant(api_key=None)  # 如需使用AI，请填入API密钥
        ai.suggest_feature_engineering(df_info)
    except Exception as e:
        print(f"AI辅助建议生成失败: {e}")

    # ==================== 3. 用户聚类 ====================
    print("\n" + "=" * 50)
    print("第三步：用户聚类分析")
    print("=" * 50)

    try:
        if len(clustering_cols) == 0:
            print("警告: 没有可用的聚类特征，跳过聚类分析")
            clustered_users = user_features
            cluster_centers = None
            cluster_profile = None
        else:
            clustering = UserClustering(user_features, clustering_cols, OUTPUT_DIR)
            clustered_users, cluster_centers, cluster_profile = clustering.run_pipeline()
    except Exception as e:
        print(f"聚类分析失败: {e}")
        clustered_users = user_features
        cluster_centers = None
        cluster_profile = None

    # ==================== 4. 关联规则挖掘 ====================
    print("\n" + "=" * 50)
    print("第四步：关联规则挖掘")
    print("=" * 50)

    rules = None
    recommendations = None
    try:
        if len(df) > 1000:  # 数据量足够时才进行关联分析
            apriori = AprioriAnalyzer(df, OUTPUT_DIR)
            rules, recommendations = apriori.run_pipeline(min_support=0.01, min_confidence=0.3)
        else:
            print("数据量不足，跳过关联规则挖掘")
    except Exception as e:
        print(f"关联规则挖掘失败: {e}")

    # ==================== 5. 指标计算 ====================
    # ==================== 5. 指标计算 ====================
    print("\n" + "=" * 50)
    print("第五步：指标计算与分析")
    print("=" * 50)

    try:
        metrics = MetricsAnalyzer(df, clustered_users)

        # Top-N商品
        top_products = metrics.analyze_top_products(10)

        # 高价值用户
        high_value_users = metrics.find_high_value_customers(20)

        # 统计指标
        stats = metrics.compute_statistics()

        # 结果验证
        validation = metrics.validate_results()

        # 打印统计结果以便调试
        print(f"\n【调试】统计结果: {stats}")

    except Exception as e:
        print(f"指标计算失败: {e}")
        import traceback
        traceback.print_exc()
        top_products = None
        high_value_users = None
        stats = {
            'total_purchases': len(df[df['behavior_type'] == 'buy']),
            'unique_buyers': df[df['behavior_type'] == 'buy']['user_id'].nunique(),
            'unique_products': df[df['behavior_type'] == 'buy']['item_id'].nunique(),
            'avg_purchases_per_user': 0,
            'avg_purchases_all_users': 0,
            'total_users': len(clustered_users) if clustered_users is not None else df['user_id'].nunique()
        }

    # ==================== 6. 可视化 ====================
    print("\n" + "=" * 50)
    print("第六步：生成可视化图表")
    print("=" * 50)

    try:
        visualizer = Visualizer(df, clustered_users, OUTPUT_DIR)
        visualizer.generate_all_plots()
    except Exception as e:
        print(f"可视化生成失败: {e}")

    # ==================== 7. AI辅助生成报告 ====================
    print("\n" + "=" * 50)
    print("第七步：生成分析报告")
    print("=" * 50)

    try:
        # 直接计算购买统计数据（确保数据正确）
        purchase_df = df[df['behavior_type'] == 'buy']
        total_purchases = len(purchase_df)
        unique_buyers = purchase_df['user_id'].nunique() if not purchase_df.empty else 0
        total_users = len(clustered_users) if clustered_users is not None else df['user_id'].nunique()

        # 计算人均购买次数
        if total_users > 0:
            avg_purchases = total_purchases / total_users
        else:
            avg_purchases = 0

        print(f"\n【调试】直接计算: 总购买次数={total_purchases}, 总用户数={total_users}, 人均={avg_purchases:.2f}")

        # 准备分析结果摘要
        analysis_summary = {
            'total_users': total_users,
            'total_purchases': total_purchases,
            'avg_purchases': avg_purchases,
            'top_products': top_products.head(
                5).index.tolist() if top_products is not None and not top_products.empty else [],
            'high_value_count': len(high_value_users) if high_value_users is not None else 0,
            'clusters': cluster_profile.to_dict() if cluster_profile is not None else {}
        }

        print(f"\n【调试】分析摘要: {analysis_summary}")

        # 生成分析结论
        conclusion = ai.generate_analysis_conclusions(analysis_summary)

    except Exception as e:
        print(f"报告生成失败: {e}")
        import traceback
        traceback.print_exc()
        analysis_summary = {
            'total_users': len(df['user_id'].unique()),
            'total_purchases': len(df[df['behavior_type'] == 'buy']),
            'avg_purchases': 0,
            'top_products': [],
            'high_value_count': 0,
            'clusters': {}
        }
        conclusion = "分析报告生成失败"

    # ==================== 8. 保存最终报告 ====================
    print("\n" + "=" * 50)
    print("保存分析结果")
    print("=" * 50)

    try:
        # 保存聚类结果
        if clustered_users is not None and not clustered_users.empty:
            clustered_users.to_csv(f"{OUTPUT_DIR}/clustering_results.csv", index=False)
            print(f"聚类结果已保存: {OUTPUT_DIR}/clustering_results.csv")

        # 保存关联规则
        if rules is not None and not rules.empty:
            rules.to_csv(f"{OUTPUT_DIR}/association_rules.csv", index=False)
            print(f"关联规则已保存: {OUTPUT_DIR}/association_rules.csv")

        # 保存分析报告（文本格式）
        with open(f"{OUTPUT_DIR}/analysis_report.txt", 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("电商用户消费行为数据挖掘分析报告\n")
            f.write("=" * 60 + "\n\n")

            f.write("【数据概览】\n")
            f.write(f"总用户数: {analysis_summary['total_users']}\n")
            f.write(f"总购买次数: {analysis_summary['total_purchases']}\n")
            f.write(f"人均购买次数: {analysis_summary['avg_purchases']:.2f}\n\n")

            f.write("【Top商品】\n")
            for i, product in enumerate(analysis_summary['top_products'], 1):
                f.write(f"{i}. {product}\n")
            if not analysis_summary['top_products']:
                f.write("无数据\n")
            f.write("\n")

            f.write("【用户聚类结果】\n")
            f.write(f"高价值用户数: {analysis_summary['high_value_count']}\n\n")

            f.write("【分析结论】\n")
            f.write(str(conclusion) if conclusion else "分析结论生成失败\n")

        print(f"文本报告已保存: {OUTPUT_DIR}/analysis_report.txt")

        # 尝试生成HTML报告
        try:
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>电商用户分析报告</title>
                <meta charset="utf-8">
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    h1 {{ color: #2c3e50; }}
                    h2 {{ color: #34495e; border-bottom: 1px solid #ccc; }}
                    .summary {{ background: #ecf0f1; padding: 20px; border-radius: 5px; }}
                    .metric {{ display: inline-block; margin: 20px; text-align: center; }}
                    .metric-value {{ font-size: 36px; font-weight: bold; color: #2c3e50; }}
                    .metric-label {{ font-size: 14px; color: #7f8c8d; }}
                    table {{ border-collapse: collapse; width: 100%; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #2c3e50; color: white; }}
                </style>
            </head>
            <body>
                <h1>电商用户消费行为数据挖掘分析报告</h1>
                <div class="summary">
                    <h2>数据概览</h2>
                    <div class="metric">
                        <div class="metric-value">{analysis_summary['total_users']}</div>
                        <div class="metric-label">总用户数</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{analysis_summary['total_purchases']}</div>
                        <div class="metric-label">总购买次数</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{analysis_summary['avg_purchases']:.2f}</div>
                        <div class="metric-label">人均购买次数</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{analysis_summary['high_value_count']}</div>
                        <div class="metric-label">高价值用户数</div>
                    </div>
                </div>
                <h2>Top商品</h2>
                <ul>
                    {''.join([f'<li>{p}</li>' for p in analysis_summary['top_products']]) if analysis_summary['top_products'] else '<li>无数据</li>'}
                </ul>
                <h2>分析结论</h2>
                <pre style="white-space: pre-wrap; word-wrap: break-word;">{conclusion}</pre>
                <hr>
                <p>生成时间: {pd.Timestamp.now()}</p>
            </body>
            </html>
            """
            with open(f"{OUTPUT_DIR}/report.html", 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"HTML报告已保存: {OUTPUT_DIR}/report.html")
        except Exception as e:
            print(f"HTML报告生成失败: {e}")

    except Exception as e:
        print(f"保存结果失败: {e}")
        import traceback
        traceback.print_exc()

    # ==================== 8. 保存最终报告 ====================
    print("\n" + "=" * 50)
    print("保存分析结果")
    print("=" * 50)

    try:
        # 保存聚类结果
        if clustered_users is not None and not clustered_users.empty:
            clustered_users.to_csv(f"{OUTPUT_DIR}/clustering_results.csv", index=False)
            print(f"聚类结果已保存: {OUTPUT_DIR}/clustering_results.csv")

        # 保存关联规则
        if rules is not None and not rules.empty:
            rules.to_csv(f"{OUTPUT_DIR}/association_rules.csv", index=False)
            print(f"关联规则已保存: {OUTPUT_DIR}/association_rules.csv")

        # 保存分析报告（文本格式）
        with open(f"{OUTPUT_DIR}/analysis_report.txt", 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("电商用户消费行为数据挖掘分析报告\n")
            f.write("=" * 60 + "\n\n")

            f.write("【数据概览】\n")
            f.write(f"总用户数: {analysis_summary.get('total_users', 0)}\n")
            f.write(f"总购买次数: {analysis_summary.get('total_purchases', 0)}\n")
            f.write(f"人均购买次数: {analysis_summary.get('avg_purchases', 0):.2f}\n\n")

            f.write("【Top商品】\n")
            for i, product in enumerate(analysis_summary.get('top_products', []), 1):
                f.write(f"{i}. {product}\n")
            f.write("\n")

            f.write("【用户聚类结果】\n")
            f.write(f"高价值用户数: {analysis_summary.get('high_value_count', 0)}\n\n")

            f.write("【分析结论】\n")
            f.write(str(conclusion) if conclusion else "分析结论生成失败\n")

        print(f"文本报告已保存: {OUTPUT_DIR}/analysis_report.txt")

        # 尝试生成HTML报告
        try:
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>电商用户分析报告</title>
                <meta charset="utf-8">
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    h1 {{ color: #2c3e50; }}
                    h2 {{ color: #34495e; border-bottom: 1px solid #ccc; }}
                    .summary {{ background: #ecf0f1; padding: 20px; border-radius: 5px; }}
                    table {{ border-collapse: collapse; width: 100%; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #2c3e50; color: white; }}
                </style>
            </head>
            <body>
                <h1>电商用户消费行为数据挖掘分析报告</h1>
                <div class="summary">
                    <h2>数据概览</h2>
                    <p>总用户数: {analysis_summary.get('total_users', 0)}</p>
                    <p>总购买次数: {analysis_summary.get('total_purchases', 0)}</p>
                    <p>人均购买次数: {analysis_summary.get('avg_purchases', 0):.2f}</p>
                    <p>高价值用户数: {analysis_summary.get('high_value_count', 0)}</p>
                </div>
                <h2>Top商品</h2>
                <ul>
                    {''.join([f'<li>{p}</li>' for p in analysis_summary.get('top_products', [])])}
                </ul>
                <h2>分析结论</h2>
                <pre>{conclusion}</pre>
                <hr>
                <p>生成时间: {pd.Timestamp.now()}</p>
            </body>
            </html>
            """
            with open(f"{OUTPUT_DIR}/report.html", 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"HTML报告已保存: {OUTPUT_DIR}/report.html")
        except Exception as e:
            print(f"HTML报告生成失败: {e}")

    except Exception as e:
        print(f"保存结果失败: {e}")

    print("\n" + "=" * 60)
    print("分析完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    return {
        'user_features': clustered_users,
        'rules': rules,
        'recommendations': recommendations,
        'stats': stats
    }


if __name__ == "__main__":
    results = main()