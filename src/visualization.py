"""
可视化模块：综合图表绘制
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class Visualizer:
    def __init__(self, input_df, input_user_features, output_dir="../output"):
        """初始化可视化器"""
        self.df = input_df
        self.user_features = input_user_features
        self.output_dir = output_dir

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 设置样式
        sns.set_style("whitegrid")
        sns.set_palette("husl")

    def plot_user_distribution(self):
        """用户分布图"""
        print("\n=== 绘制用户分布图 ===")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 用户购买频次分布
        if 'purchase_frequency' in self.user_features.columns:
            freq_data = self.user_features['purchase_frequency']
            freq_data = freq_data[freq_data <= freq_data.quantile(0.95)]  # 去除极端值

            axes[0, 0].hist(freq_data, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            axes[0, 0].set_xlabel('购买频次')
            axes[0, 0].set_ylabel('用户数量')
            axes[0, 0].set_title('用户购买频次分布（去除极端值）')
            axes[0, 0].axvline(freq_data.mean(), color='red', linestyle='--', label=f'均值: {freq_data.mean():.2f}')
            axes[0, 0].axvline(freq_data.median(), color='green', linestyle='--',
                               label=f'中位数: {freq_data.median():.2f}')
            axes[0, 0].legend()

        # 2. 用户价值分布
        if 'value_score' in self.user_features.columns:
            axes[0, 1].hist(self.user_features['value_score'], bins=30, edgecolor='black', alpha=0.7, color='coral')
            axes[0, 1].set_xlabel('用户价值得分')
            axes[0, 1].set_ylabel('用户数量')
            axes[0, 1].set_title('用户价值分布')

        # 3. RFM得分分布
        if 'RFM_score' in self.user_features.columns:
            axes[1, 0].hist(self.user_features['RFM_score'], bins=20, edgecolor='black', alpha=0.7, color='forestgreen')
            axes[1, 0].set_xlabel('RFM综合得分')
            axes[1, 0].set_ylabel('用户数量')
            axes[1, 0].set_title('RFM得分分布')

        # 4. 用户活跃度分布
        if 'activity_level' in self.user_features.columns:
            activity_counts = self.user_features['activity_level'].value_counts()
            axes[1, 1].pie(activity_counts.values, labels=activity_counts.index, autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title('用户活跃度分布')

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/user_distribution.png", dpi=150, bbox_inches='tight')
        plt.show()

    def plot_sales_ranking(self):
        """商品销售排行可视化"""
        print("\n=== 绘制商品销售排行 ===")

        purchase_df = self.df[self.df['behavior_type'] == 'buy']

        # 商品销售排行
        product_sales = purchase_df.groupby('item_id').size().sort_values(ascending=False).head(20)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 柱状图
        axes[0].barh(range(len(product_sales)), product_sales.values[::-1], color='teal')
        axes[0].set_yticks(range(len(product_sales)))
        axes[0].set_yticklabels(product_sales.index[::-1])
        axes[0].set_xlabel('销售数量')
        axes[0].set_title('Top 20 热销商品')
        axes[0].invert_yaxis()

        # 品类销售排行
        if 'category_id' in purchase_df.columns:
            category_sales = purchase_df.groupby('category_id').size().sort_values(ascending=False).head(15)
            axes[1].bar(range(len(category_sales)), category_sales.values, color='skyblue')
            axes[1].set_xticks(range(len(category_sales)))
            axes[1].set_xticklabels(category_sales.index, rotation=45, ha='right')
            axes[1].set_xlabel('品类ID')
            axes[1].set_ylabel('销售数量')
            axes[1].set_title('Top 15 热销品类')

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/sales_ranking.png", dpi=150, bbox_inches='tight')
        plt.show()

    def plot_behavior_funnel(self):
        """用户行为漏斗图"""
        print("\n=== 绘制用户行为漏斗 ===")

        if 'behavior_type' not in self.df.columns:
            print("无行为类型数据")
            return

        # 统计各行为数量
        behavior_counts = self.df['behavior_type'].value_counts()

        # 定义行为顺序
        behavior_order = ['pv', 'fav', 'cart', 'buy']
        behaviors = [b for b in behavior_order if b in behavior_counts.index]
        counts = [behavior_counts[b] for b in behaviors]

        # 计算转化率
        conversions = []
        for i in range(1, len(counts)):
            if counts[i - 1] > 0:
                conv = counts[i] / counts[i - 1]
                conversions.append(conv)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 漏斗图
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

        y_pos = np.arange(len(behaviors))
        axes[0].barh(y_pos, counts, color=colors[:len(behaviors)])
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(behaviors)
        axes[0].set_xlabel('行为数量')
        axes[0].set_title('用户行为漏斗')

        # 添加数值标签
        for i, (y, val) in enumerate(zip(y_pos, counts)):
            axes[0].text(val + max(counts) * 0.01, y, f'{val:,}', va='center')

        # 转化率条形图
        conv_labels = []
        for i in range(len(conversions)):
            conv_labels.append(f'{behaviors[i]}→{behaviors[i + 1]}')

        axes[1].bar(conv_labels, conversions, color='coral')
        axes[1].set_ylabel('转化率')
        axes[1].set_title('各阶段转化率')
        axes[1].set_ylim(0, 1)

        # 添加百分比标签
        for i, (label, val) in enumerate(zip(conv_labels, conversions)):
            axes[1].text(i, val + 0.02, f'{val:.1%}', ha='center')

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/behavior_funnel.png", dpi=150, bbox_inches='tight')
        plt.show()

    def plot_time_analysis(self):
        """时间维度分析"""
        print("\n=== 绘制时间分析图 ===")

        if 'datetime' not in self.df.columns:
            print("无时间数据")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 小时行为分布
        if 'hour' in self.df.columns:
            hourly_behavior = self.df.groupby(['hour', 'behavior_type']).size().unstack(fill_value=0)
            hourly_behavior.plot(kind='bar', stacked=True, ax=axes[0, 0], colormap='viridis')
            axes[0, 0].set_xlabel('小时')
            axes[0, 0].set_ylabel('行为数量')
            axes[0, 0].set_title('各小时用户行为分布')
            axes[0, 0].legend(title='行为类型')

        # 2. 日购买趋势
        self.df['date'] = self.df['datetime'].dt.date
        daily_purchases = self.df[self.df['behavior_type'] == 'buy'].groupby('date').size()

        axes[0, 1].plot(daily_purchases.index, daily_purchases.values, 'b-', linewidth=1)
        axes[0, 1].set_xlabel('日期')
        axes[0, 1].set_ylabel('购买次数')
        axes[0, 1].set_title('每日购买趋势')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # 3. 周几分析
        self.df['weekday'] = self.df['datetime'].dt.dayofweek
        weekday_behavior = self.df.groupby(['weekday', 'behavior_type']).size().unstack(fill_value=0)
        weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']

        axes[1, 0].bar(weekday_names, weekday_behavior['buy'] if 'buy' in weekday_behavior.columns else [0] * 7,
                       color='steelblue')
        axes[1, 0].set_xlabel('星期')
        axes[1, 0].set_ylabel('购买次数')
        axes[1, 0].set_title('各星期购买分布')

        # 4. 热力图 - 小时×星期
        if 'hour' in self.df.columns:
            pivot_table = self.df[self.df['behavior_type'] == 'buy'].pivot_table(
                index='weekday', columns='hour', aggfunc='size', fill_value=0
            )
            sns.heatmap(pivot_table, ax=axes[1, 1], cmap='YlOrRd', cbar_kws={'label': '购买次数'})
            axes[1, 1].set_xlabel('小时')
            axes[1, 1].set_ylabel('星期')
            axes[1, 1].set_title('购买行为热力图（星期×小时）')
            axes[1, 1].set_yticklabels(weekday_names)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/time_analysis.png", dpi=150, bbox_inches='tight')
        plt.show()

    def plot_correlation_heatmap(self):
        """特征相关性热力图"""
        print("\n=== 绘制相关性热力图 ===")

        # 选择数值特征
        numeric_cols = self.user_features.select_dtypes(include=[np.number]).columns

        # 排除ID类列
        exclude_cols = ['user_id', 'cluster']
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols and col in self.user_features.columns]

        if len(numeric_cols) < 2:
            print("数值特征不足")
            return

        corr_matrix = self.user_features[numeric_cols].corr()

        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
        plt.title('用户特征相关性热力图', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/correlation_heatmap.png", dpi=150, bbox_inches='tight')
        plt.show()

    def generate_all_plots(self):
        """生成所有图表"""
        print("\n" + "=" * 50)
        print("开始生成所有可视化图表")
        print("=" * 50)

        self.plot_user_distribution()
        self.plot_sales_ranking()
        self.plot_behavior_funnel()
        self.plot_time_analysis()
        self.plot_correlation_heatmap()

        print("\n所有图表已保存到 output/figures/ 目录")
        return True


if __name__ == "__main__":
    from src.data_processing import DataProcessor
    from src.feature_engineering import FeatureEngineer

    processor = DataProcessor("../data/user_behavior.csv")
    df, user_features = processor.run_pipeline()

    engineer = FeatureEngineer(df, user_features)
    user_features, _ = engineer.run_pipeline()

    viz = Visualizer(df, user_features)
    viz.generate_all_plots()