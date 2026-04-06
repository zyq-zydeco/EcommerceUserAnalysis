"""
用户聚类模块：K-Means聚类，肘部法则选K，用户画像分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
import os


class UserClustering:
    def __init__(self, input_user_features, input_clustering_cols, output_dir="../output"):
        """初始化聚类器"""
        self.user_features = input_user_features
        self.clustering_cols = input_clustering_cols
        self.output_dir = output_dir
        self.kmeans = None
        self.labels = None

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/figures", exist_ok=True)

    def find_optimal_k(self, max_k=10):
        """使用肘部法则寻找最优K值"""
        print("\n=== 寻找最优K值 ===")

        # 准备数据
        X = self.user_features[self.clustering_cols].values
        X = np.nan_to_num(X)  # 处理NaN

        inertias = []
        silhouette_scores = []

        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)

            # 计算轮廓系数
            if k >= 2:
                score = silhouette_score(X, kmeans.labels_)
                silhouette_scores.append(score)
                print(f"K={k}, Inertia={kmeans.inertia_:.2f}, Silhouette={score:.4f}")

        # 绘制肘部图
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(range(2, max_k + 1), inertias, 'bo-')
        axes[0].set_xlabel('K值')
        axes[0].set_ylabel('惯性（Inertia）')
        axes[0].set_title('肘部法则 - K值选择')
        axes[0].grid(True)

        axes[1].plot(range(2, max_k + 1), silhouette_scores, 'ro-')
        axes[1].set_xlabel('K值')
        axes[1].set_ylabel('轮廓系数')
        axes[1].set_title('轮廓系数法 - K值选择')
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/elbow_method.png", dpi=150, bbox_inches='tight')
        plt.show()

        # 自动选择K值（选择拐点）
        # 简单方法：选择轮廓系数最大的K
        optimal_k = silhouette_scores.index(max(silhouette_scores)) + 2
        print(f"\n推荐最优K值: {optimal_k}")

        return optimal_k

    def perform_clustering(self, n_clusters=5):
        """执行K-Means聚类"""
        print(f"\n=== 执行K-Means聚类 (K={n_clusters}) ===")

        X = self.user_features[self.clustering_cols].values
        X = np.nan_to_num(X)

        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.labels = self.kmeans.fit_predict(X)

        # 添加聚类标签
        self.user_features['cluster'] = self.labels

        # 计算每个聚类的中心
        cluster_centers = pd.DataFrame(
            self.kmeans.cluster_centers_,
            columns=self.clustering_cols
        )
        cluster_centers['cluster'] = range(n_clusters)

        print(f"聚类完成，各簇样本数:")
        print(self.user_features['cluster'].value_counts().sort_index())

        return self.user_features, cluster_centers

    def analyze_cluster_profiles(self):
        """分析每类用户的特征画像"""
        print("\n=== 用户聚类画像分析 ===")

        # 选择用于画像分析的特征
        profile_cols = ['purchase_frequency', 'monetary', 'recency_days',
                        'total_actions', 'conversion_rate', 'RFM_score', 'cluster']

        existing_cols = [col for col in profile_cols if col in self.user_features.columns]

        # 计算每个聚类的统计特征
        cluster_profile = self.user_features[existing_cols].groupby('cluster').agg({
            'purchase_frequency': ['mean', 'count'],
            'monetary': 'mean',
            'recency_days': 'mean',
            'total_actions': 'mean',
            'conversion_rate': 'mean',
            'RFM_score': 'mean'
        }).round(2)

        print("\n=== 聚类特征统计 ===")
        print(cluster_profile)

        # 用户类型标签
        cluster_labels = {}
        for cluster_id in self.user_features['cluster'].unique():
            cluster_data = self.user_features[self.user_features['cluster'] == cluster_id]
            avg_rfm = cluster_data['RFM_score'].mean() if 'RFM_score' in cluster_data.columns else 0
            avg_freq = cluster_data['purchase_frequency'].mean() if 'purchase_frequency' in cluster_data.columns else 0
            avg_monetary = cluster_data['monetary'].mean() if 'monetary' in cluster_data.columns else 0

            if avg_rfm > 4 and avg_freq > 10:
                label = "高价值活跃用户"
            elif avg_rfm > 3 and avg_freq > 5:
                label = "中价值用户"
            elif avg_freq == 0:
                label = "流失用户"
            elif avg_rfm > 3:
                label = "潜在高价值用户"
            elif avg_monetary > 0:
                label = "普通购买用户"
            else:
                label = "低频用户"

            cluster_labels[cluster_id] = label
            print(f"\n簇 {cluster_id}: {label}")
            print(f"  用户数: {len(cluster_data)}")
            print(f"  平均购买频次: {avg_freq:.2f}")
            print(f"  平均消费: {avg_monetary:.2f}")

        self.user_features['user_segment'] = self.user_features['cluster'].map(cluster_labels)

        return cluster_profile, cluster_labels

    def visualize_clusters_2d(self):
        """二维降维可视化聚类结果"""
        print("\n=== 可视化聚类结果 ===")

        X = self.user_features[self.clustering_cols].values
        X = np.nan_to_num(X)

        # PCA降维
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        # 创建DataFrame用于绘图
        plot_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
        plot_df['cluster'] = self.labels

        # 绘制散点图
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 散点图 - 使用标准颜色列表
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        for cluster_id in plot_df['cluster'].unique():
            cluster_data = plot_df[plot_df['cluster'] == cluster_id]
            axes[0].scatter(cluster_data['PC1'], cluster_data['PC2'],
                            c=colors[cluster_id % len(colors)], label=f'簇 {cluster_id}',
                            alpha=0.6, s=30)

        axes[0].set_title('K-Means聚类结果（PCA降维）')
        axes[0].legend(title='聚类')
        axes[0].set_xlabel('PC1')
        axes[0].set_ylabel('PC2')

        # 簇大小条形图
        cluster_sizes = self.user_features['cluster'].value_counts().sort_index()
        axes[1].bar(cluster_sizes.index, cluster_sizes.values, color=colors[:len(cluster_sizes)])
        axes[1].set_xlabel('聚类编号')
        axes[1].set_ylabel('用户数量')
        axes[1].set_title('各聚类用户数量分布')
        axes[1].grid(axis='y', alpha=0.3)

        # 添加数值标签
        for i, (idx, val) in enumerate(cluster_sizes.items()):
            axes[1].text(idx, val + 5, str(val), ha='center', fontsize=10)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/clustering_results.png", dpi=150, bbox_inches='tight')
        plt.show()

        # 雷达图展示聚类特征
        self._plot_cluster_radar()

        return X_pca

    def _plot_cluster_radar(self):
        """绘制聚类特征雷达图"""
        # 选择特征
        radar_cols = ['purchase_frequency', 'monetary', 'conversion_rate', 'RFM_score']
        radar_cols = [col for col in radar_cols if col in self.user_features.columns]

        if len(radar_cols) < 3:
            print("雷达图所需特征不足，跳过")
            return

        # 计算每个聚类的均值
        cluster_means = self.user_features.groupby('cluster')[radar_cols].mean()

        # 标准化数据（0-1范围）
        scaler = MinMaxScaler()
        cluster_means_scaled = scaler.fit_transform(cluster_means)

        # 绘制雷达图
        angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
        angles += angles[:1]  # 闭合

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

        # 使用标准颜色列表
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, (idx, row) in enumerate(cluster_means.iterrows()):
            values = cluster_means_scaled[i].tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=f'簇 {idx}', color=colors[i % len(colors)])
            ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(radar_cols)
        ax.set_title('各聚类特征对比雷达图', size=14, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/cluster_radar.png", dpi=150, bbox_inches='tight')
        plt.show()

    def save_results(self):
        """保存聚类结果"""
        # 保存用户聚类结果
        output_cols = ['user_id', 'cluster', 'user_segment', 'RFM_score',
                       'purchase_frequency', 'monetary', 'recency_days']
        existing_output = [col for col in output_cols if col in self.user_features.columns]

        if existing_output:
            results = self.user_features[existing_output].copy()
            results.to_csv(f"{self.output_dir}/clustering_results.csv", index=False)
            print(f"\n聚类结果已保存到: {self.output_dir}/clustering_results.csv")

        return self.user_features

    def run_pipeline(self, n_clusters=None):
        """运行完整的聚类流程"""
        # 自动选择K值
        if n_clusters is None:
            n_clusters = self.find_optimal_k()

        # 执行聚类
        self.user_features, cluster_centers = self.perform_clustering(n_clusters)

        # 分析画像
        cluster_profile, cluster_labels = self.analyze_cluster_profiles()

        # 可视化
        self.visualize_clusters_2d()

        # 保存结果
        self.save_results()

        return self.user_features, cluster_centers, cluster_profile


if __name__ == "__main__":
    from src.data_processing import DataProcessor
    from src.feature_engineering import FeatureEngineer

    # 数据处理
    processor = DataProcessor("../data/user_behavior.csv")
    df, user_features = processor.run_pipeline()

    # 特征工程
    engineer = FeatureEngineer(df, user_features)
    user_features, clustering_feature_cols = engineer.run_pipeline()

    # 聚类分析
    clustering = UserClustering(user_features, clustering_feature_cols)
    final_features, centers, profile = clustering.run_pipeline()