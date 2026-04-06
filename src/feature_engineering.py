"""
特征工程模块：构建RFM模型、用户画像特征、标准化处理
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


class FeatureEngineer:
    def __init__(self, input_df, input_user_features):
        """初始化特征工程器"""
        self.df = input_df
        # 确保user_features是DataFrame
        if input_user_features is None or input_user_features.empty:
            # 如果为空，创建基础的user_id列表
            all_users = self.df['user_id'].unique()
            self.user_features = pd.DataFrame({'user_id': all_users})
        else:
            self.user_features = input_user_features.copy()

        self.scaler = StandardScaler()

    def build_rfm_features(self):
        """构建RFM模型特征"""
        print("\n=== 构建RFM模型 ===")

        # 获取购买数据
        purchase_df = self.df[self.df['behavior_type'] == 'buy'].copy()

        if purchase_df.empty:
            print("警告：没有购买数据")
            # 添加默认列
            self.user_features['recency_days'] = 999
            self.user_features['frequency'] = 0
            self.user_features['monetary'] = 0
            self.user_features['R_score'] = 1
            self.user_features['F_score'] = 1
            self.user_features['M_score'] = 1
            self.user_features['RFM_score'] = 1
            return self.user_features

        print(f"购买记录数: {len(purchase_df)}")
        print(f"购买用户数: {purchase_df['user_id'].nunique()}")

        # 计算RFM指标
        max_timestamp = self.df['timestamp'].max()

        # 按用户分组计算
        rfm_dict = {
            'recency_days': [],
            'frequency': [],
            'monetary': []
        }

        user_ids = []

        for user_id in self.user_features['user_id'].unique():
            user_purchases = purchase_df[purchase_df['user_id'] == user_id]

            if len(user_purchases) > 0:
                # Recency: 最近一次购买距离现在的天数
                last_purchase = user_purchases['timestamp'].max()
                recency = (max_timestamp - last_purchase) / (24 * 3600)

                # Frequency: 购买次数
                frequency = len(user_purchases)

                # Monetary: 购买商品数量（用购买次数代替）
                monetary = len(user_purchases)

                user_ids.append(user_id)
                rfm_dict['recency_days'].append(recency)
                rfm_dict['frequency'].append(frequency)
                rfm_dict['monetary'].append(monetary)
            else:
                # 没有购买的用户
                user_ids.append(user_id)
                rfm_dict['recency_days'].append(999)
                rfm_dict['frequency'].append(0)
                rfm_dict['monetary'].append(0)

        # 创建RFM DataFrame
        rfm_df = pd.DataFrame({
            'user_id': user_ids,
            'recency_days': rfm_dict['recency_days'],
            'frequency': rfm_dict['frequency'],
            'monetary': rfm_dict['monetary']
        })

        # 合并到user_features
        self.user_features = rfm_df.copy()

        print(f"RFM字段创建完成:")
        print(
            f"  recency_days: min={self.user_features['recency_days'].min():.1f}, max={self.user_features['recency_days'].max():.1f}")
        print(f"  frequency: min={self.user_features['frequency'].min()}, max={self.user_features['frequency'].max()}")
        print(f"  monetary: min={self.user_features['monetary'].min()}, max={self.user_features['monetary'].max()}")

        # 计算RFM分数
        # 只对有购买的用户计算分数
        purchase_users = self.user_features[self.user_features['frequency'] > 0].index

        # R分数（Recency）
        self.user_features['R_score'] = 1
        if len(purchase_users) > 0:
            # 按recency排序，越小越好
            sorted_recency = self.user_features.loc[purchase_users, 'recency_days'].sort_values()
            n_users = len(purchase_users)
            for idx, user_idx in enumerate(sorted_recency.index):
                # 将用户分为5组，最近购买的得分最高
                score = 5 - int(idx * 5 / n_users)
                if score < 1:
                    score = 1
                self.user_features.loc[user_idx, 'R_score'] = score

        # F分数（Frequency）
        self.user_features['F_score'] = 1
        if len(purchase_users) > 0:
            sorted_freq = self.user_features.loc[purchase_users, 'frequency'].sort_values(ascending=False)
            n_users = len(purchase_users)
            for idx, user_idx in enumerate(sorted_freq.index):
                score = 5 - int(idx * 5 / n_users)
                if score < 1:
                    score = 1
                self.user_features.loc[user_idx, 'F_score'] = score

        # M分数（Monetary）
        self.user_features['M_score'] = 1
        if len(purchase_users) > 0:
            sorted_monetary = self.user_features.loc[purchase_users, 'monetary'].sort_values(ascending=False)
            n_users = len(purchase_users)
            for idx, user_idx in enumerate(sorted_monetary.index):
                score = 5 - int(idx * 5 / n_users)
                if score < 1:
                    score = 1
                self.user_features.loc[user_idx, 'M_score'] = score

        # 综合RFM得分
        self.user_features['RFM_score'] = (
                self.user_features['R_score'] * 0.4 +
                self.user_features['F_score'] * 0.3 +
                self.user_features['M_score'] * 0.3
        )

        print(f"\nRFM分数计算完成:")
        print(f"  R_score: {self.user_features['R_score'].min()}-{self.user_features['R_score'].max()}")
        print(f"  F_score: {self.user_features['F_score'].min()}-{self.user_features['F_score'].max()}")
        print(f"  M_score: {self.user_features['M_score'].min()}-{self.user_features['M_score'].max()}")
        print(f"  RFM_score: {self.user_features['RFM_score'].mean():.2f}")

        return self.user_features

    def build_user_activity_features(self):
        """构建用户活跃度特征"""
        print("\n=== 构建用户活跃度特征 ===")

        # 用户总行为次数
        total_actions = self.df.groupby('user_id').size().reset_index()
        total_actions.columns = ['user_id', 'total_actions']
        self.user_features = self.user_features.merge(total_actions, on='user_id', how='left')

        # 用户浏览次数
        if 'behavior_type' in self.df.columns:
            views = self.df[self.df['behavior_type'] == 'pv'].groupby('user_id').size().reset_index()
            views.columns = ['user_id', 'view_count']
            self.user_features = self.user_features.merge(views, on='user_id', how='left')

            # 购买转化率
            self.user_features['conversion_rate'] = (
                    self.user_features['frequency'] / self.user_features['view_count']
            ).fillna(0)

        # 加购次数
        if 'behavior_type' in self.df.columns:
            carts = self.df[self.df['behavior_type'] == 'cart'].groupby('user_id').size().reset_index()
            carts.columns = ['user_id', 'cart_count']
            self.user_features = self.user_features.merge(carts, on='user_id', how='left')

            # 加购转化率
            self.user_features['cart_to_buy_rate'] = (
                    self.user_features['frequency'] / self.user_features['cart_count']
            ).fillna(0)

        # 填充缺失值
        fill_cols = ['total_actions', 'view_count', 'cart_count', 'conversion_rate', 'cart_to_buy_rate']
        for col in fill_cols:
            if col in self.user_features.columns:
                self.user_features[col] = self.user_features[col].fillna(0)

        # 活跃度等级
        if 'total_actions' in self.user_features.columns:
            self.user_features['activity_level'] = pd.cut(
                self.user_features['total_actions'],
                bins=[0, 10, 50, 100, 200, float('inf')],
                labels=['极低', '低', '中', '高', '极高']
            )

        print(f"活跃度特征构建完成")
        return self.user_features

    def build_purchase_preference(self):
        """构建购买偏好特征"""
        print("\n=== 构建购买偏好特征 ===")

        # 用户购买品类偏好
        if 'category_id' in self.df.columns:
            purchase_df = self.df[self.df['behavior_type'] == 'buy']

            if not purchase_df.empty:
                category_pref = purchase_df.groupby(['user_id', 'category_id']).size().reset_index()
                category_pref.columns = ['user_id', 'category_id', 'purchase_count']

                # 获取每个用户最偏好的品类
                top_category = category_pref.loc[
                    category_pref.groupby('user_id')['purchase_count'].idxmax()
                ]
                top_category = top_category[['user_id', 'category_id']]
                top_category.columns = ['user_id', 'preferred_category']

                self.user_features = self.user_features.merge(top_category, on='user_id', how='left')
                self.user_features['preferred_category'] = self.user_features['preferred_category'].fillna(-1)

        # 购买时段偏好
        if 'hour' in self.df.columns:
            purchase_hours = self.df[self.df['behavior_type'] == 'buy'].groupby('user_id')['hour'].mean().reset_index()
            purchase_hours.columns = ['user_id', 'avg_purchase_hour']
            self.user_features = self.user_features.merge(purchase_hours, on='user_id', how='left')
            self.user_features['avg_purchase_hour'] = self.user_features['avg_purchase_hour'].fillna(12)

            # 时段分类
            self.user_features['time_preference'] = pd.cut(
                self.user_features['avg_purchase_hour'],
                bins=[0, 6, 12, 18, 24],
                labels=['深夜', '上午', '下午', '晚上']
            )

        print(f"购买偏好特征构建完成")
        return self.user_features

    def standardize_features(self):
        """标准化处理"""
        print("\n=== 标准化处理 ===")

        # 选择需要标准化的数值列
        numeric_cols = ['frequency', 'monetary', 'total_actions',
                        'view_count', 'conversion_rate', 'recency_days']

        existing_cols = []
        for col in numeric_cols:
            if col in self.user_features.columns:
                existing_cols.append(col)

        if existing_cols:
            print(f"将标准化的列: {existing_cols}")
            # 填充缺失值
            for col in existing_cols:
                self.user_features[col] = self.user_features[col].fillna(0)

            # 标准化
            scaled_features = self.scaler.fit_transform(self.user_features[existing_cols])
            for i, col in enumerate(existing_cols):
                self.user_features[f'{col}_scaled'] = scaled_features[:, i]

            print(f"标准化完成，共处理 {len(existing_cols)} 个特征")
        else:
            print("没有需要标准化的特征")

        return self.user_features

    def select_clustering_features(self):
        """选择用于聚类的特征"""
        clustering_cols = []

        # RFM得分
        if 'RFM_score' in self.user_features.columns:
            clustering_cols.append('RFM_score')

        # 标准化后的特征
        for col in self.user_features.columns:
            if col.endswith('_scaled'):
                clustering_cols.append(col)

        # 如果没有标准化特征，使用原始数值特征
        if not clustering_cols:
            fallback_cols = ['frequency', 'monetary', 'recency_days', 'conversion_rate']
            for col in fallback_cols:
                if col in self.user_features.columns and self.user_features[col].nunique() > 1:
                    clustering_cols.append(col)

        if not clustering_cols:
            # 最后的选择
            clustering_cols = ['RFM_score'] if 'RFM_score' in self.user_features.columns else ['frequency']

        print(f"用于聚类的特征: {clustering_cols}")
        return clustering_cols

    def run_pipeline(self):
        """运行完整的特征工程流程"""
        self.build_rfm_features()
        self.build_user_activity_features()
        self.build_purchase_preference()
        self.standardize_features()
        clustering_features = self.select_clustering_features()

        print(f"\n特征工程完成，共 {len(self.user_features.columns)} 个特征")
        print(f"特征列: {self.user_features.columns.tolist()}")
        return self.user_features, clustering_features


if __name__ == "__main__":
    # 测试代码
    from src.data_processing import DataProcessor

    processor = DataProcessor("../data/user_behavior.csv")
    df, user_features = processor.run_pipeline()

    engineer = FeatureEngineer(df, user_features)
    final_features, clustering_cols = engineer.run_pipeline()
    print(f"\n最终特征 shape: {final_features.shape}")
    print(f"最终特征列: {final_features.columns.tolist()}")