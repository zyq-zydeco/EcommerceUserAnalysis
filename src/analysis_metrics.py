"""
数据分析与指标计算模块：Top-N商品、高价值用户筛选、统计分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler


class MetricsAnalyzer:
    def __init__(self, input_df, input_user_features):
        """初始化指标分析器"""
        self.df = input_df
        self.user_features = input_user_features

    def analyze_top_products(self, top_n=10):
        """Top-N商品分析"""
        print("\n=== Top-N商品分析 ===")

        # 筛选购买行为
        purchase_df = self.df[self.df['behavior_type'] == 'buy']

        if purchase_df.empty:
            print("没有购买数据")
            return None

        # 按商品统计
        product_stats = purchase_df.groupby('item_id').agg({
            'user_id': 'count',  # 购买次数
        }).rename(columns={'user_id': 'purchase_count'})

        # 独立购买用户数
        unique_buyers = purchase_df.groupby('item_id')['user_id'].nunique()
        product_stats['unique_buyers'] = unique_buyers

        # 排序获取Top N
        top_products = product_stats.nlargest(top_n, 'purchase_count')

        print(f"\nTop {top_n} 热销商品:")
        print(top_products)

        # 可视化
        if not top_products.empty:
            self._plot_top_products(top_products, top_n)

        return top_products

    @staticmethod
    def _plot_top_products(top_products, top_n):
        """绘制Top N商品柱状图"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 购买次数
        axes[0].barh(range(top_n), top_products['purchase_count'].values[::-1], color='steelblue')
        axes[0].set_yticks(range(top_n))
        axes[0].set_yticklabels(top_products.index[::-1])
        axes[0].set_xlabel('购买次数')
        axes[0].set_title(f'Top {top_n} 热销商品（按购买次数）')
        axes[0].invert_yaxis()

        # 独立购买用户数
        axes[1].barh(range(top_n), top_products['unique_buyers'].values[::-1], color='coral')
        axes[1].set_yticks(range(top_n))
        axes[1].set_yticklabels(top_products.index[::-1])
        axes[1].set_xlabel('独立购买用户数')
        axes[1].set_title(f'Top {top_n} 商品（按用户覆盖）')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig("../output/figures/top_products.png", dpi=150, bbox_inches='tight')
        plt.show()

    def find_high_value_customers(self, top_percent=20):
        """高价值用户筛选"""
        print(f"\n=== 高价值用户筛选 (Top {top_percent}%) ===")

        if self.user_features is None or self.user_features.empty:
            print("用户特征数据为空")
            return None

        # 计算综合价值得分
        # 使用 frequency 字段（购买次数）
        if 'frequency' in self.user_features.columns:
            self.user_features['value_score'] = self.user_features['frequency'].fillna(0)
        elif 'purchase_frequency' in self.user_features.columns:
            self.user_features['value_score'] = self.user_features['purchase_frequency'].fillna(0)
        else:
            print("没有找到购买频次字段")
            return None

        # 找出高价值用户
        threshold = np.percentile(self.user_features['value_score'], 100 - top_percent)
        high_value_users = self.user_features[self.user_features['value_score'] >= threshold].copy()

        print(f"高价值用户数量: {len(high_value_users)}")
        print(f"占用户总数比例: {len(high_value_users) / len(self.user_features):.1%}")

        # 高价值用户特征
        if not high_value_users.empty:
            print("\n高价值用户特征统计:")
            stats_cols = ['frequency', 'value_score'] if 'frequency' in high_value_users.columns else ['value_score']
            stats_cols = [col for col in stats_cols if col in high_value_users.columns]
            if stats_cols:
                print(high_value_users[stats_cols].describe())

        return high_value_users

    def compute_statistics(self):
        """统计分析"""
        print("\n=== 统计分析 ===")

        # 1. 整体购买行为统计
        purchase_df = self.df[self.df['behavior_type'] == 'buy']

        print("【购买行为整体统计】")
        total_purchases = len(purchase_df)
        unique_buyers = purchase_df['user_id'].nunique() if not purchase_df.empty else 0
        unique_products = purchase_df['item_id'].nunique() if not purchase_df.empty else 0

        # 修正：正确计算人均购买次数
        if unique_buyers > 0:
            avg_purchases_per_user = total_purchases / unique_buyers
        else:
            avg_purchases_per_user = 0

        # 所有用户的人均购买次数（包括未购买用户）
        total_users = len(self.user_features) if self.user_features is not None else self.df['user_id'].nunique()
        avg_purchases_all_users = total_purchases / total_users if total_users > 0 else 0

        print(f"总购买次数: {total_purchases:,}")
        print(f"独立购买用户数: {unique_buyers:,}")
        print(f"独立商品数: {unique_products:,}")
        print(f"购买用户人均购买次数: {avg_purchases_per_user:.2f}")
        print(f"所有用户人均购买次数: {avg_purchases_all_users:.2f}")

        # 2. 用户购买频次分布
        print("\n【用户购买频次分布】")
        if self.user_features is not None:
            if 'frequency' in self.user_features.columns:
                freq_dist = self.user_features['frequency'].value_counts().sort_index()
                print(f"购买0次的用户: {(self.user_features['frequency'] == 0).sum()}")
                print(f"购买1次的用户: {(self.user_features['frequency'] == 1).sum()}")
                print(
                    f"购买2-5次的用户: {((self.user_features['frequency'] >= 2) & (self.user_features['frequency'] <= 5)).sum()}")
                print(
                    f"购买5-10次的用户: {((self.user_features['frequency'] > 5) & (self.user_features['frequency'] <= 10)).sum()}")
                print(f"购买10次以上的用户: {(self.user_features['frequency'] > 10).sum()}")
            elif 'purchase_frequency' in self.user_features.columns:
                print(f"购买0次的用户: {(self.user_features['purchase_frequency'] == 0).sum()}")
                print(f"购买1次的用户: {(self.user_features['purchase_frequency'] == 1).sum()}")
                print(
                    f"购买2-5次的用户: {((self.user_features['purchase_frequency'] >= 2) & (self.user_features['purchase_frequency'] <= 5)).sum()}")

        # 3. 时间维度分析
        if 'datetime' in self.df.columns:
            print("\n【时间维度分析】")
            self.df['date'] = self.df['datetime'].dt.date
            daily_purchases = self.df[self.df['behavior_type'] == 'buy'].groupby('date').size()
            if not daily_purchases.empty:
                print(f"日均购买次数: {daily_purchases.mean():.2f}")
                print(f"最高单日购买: {daily_purchases.max():,}")

        return {
            'total_purchases': total_purchases,
            'unique_buyers': unique_buyers,
            'unique_products': unique_products,
            'avg_purchases_per_user': avg_purchases_per_user,
            'avg_purchases_all_users': avg_purchases_all_users,
            'total_users': total_users
        }

    def validate_results(self):
        """验证分析结果的合理性"""
        print("\n=== 验证分析结果 ===")

        validation_results = {}

        # 1. 验证帕累托法则（80/20规则）
        if self.user_features is not None:
            freq_col = 'frequency' if 'frequency' in self.user_features.columns else 'purchase_frequency'
            if freq_col in self.user_features.columns:
                # 只考虑有购买的用户
                buying_users = self.user_features[self.user_features[freq_col] > 0]
                if not buying_users.empty:
                    # 按购买频次排序
                    sorted_users = buying_users.sort_values(freq_col, ascending=False)
                    cumulative_pct = sorted_users[freq_col].cumsum() / sorted_users[freq_col].sum()

                    # 找出贡献80%购买的用户比例
                    top_80_idx = (cumulative_pct <= 0.8).sum()
                    top_80_pct = top_80_idx / len(sorted_users)

                    print(f"帕累托检验: {top_80_pct:.1%} 的购买用户贡献了80%的购买量")
                    validation_results['pareto_ratio'] = top_80_pct

                    if 0.1 <= top_80_pct <= 0.4:
                        print("✓ 帕累托检验通过")
                    else:
                        print("⚠ 帕累托检验异常")

        # 2. 验证RFM分布合理性
        if self.user_features is not None and 'RFM_score' in self.user_features.columns:
            rfm_mean = self.user_features['RFM_score'].mean()
            rfm_std = self.user_features['RFM_score'].std()
            print(f"RFM得分均值: {rfm_mean:.2f}, 标准差: {rfm_std:.2f}")

            if 1 <= rfm_mean <= 5:
                print("✓ RFM得分范围合理")

        print("\n验证完成")
        return validation_results


if __name__ == "__main__":
    from src.data_processing import DataProcessor
    from src.feature_engineering import FeatureEngineer

    processor = DataProcessor("../data/user_behavior.csv")
    df, user_features = processor.run_pipeline()

    engineer = FeatureEngineer(df, user_features)
    user_features, _ = engineer.run_pipeline()

    analyzer = MetricsAnalyzer(df, user_features)

    analyzer.analyze_top_products(10)
    high_value = analyzer.find_high_value_customers(20)
    stats = analyzer.compute_statistics()
    validation = analyzer.validate_results()

    print(f"\n统计结果: {stats}")