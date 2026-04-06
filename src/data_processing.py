"""
数据处理模块：读取数据、清洗、缺失值处理、异常值检测、类型转换、特征构建
"""

import pandas as pd
import numpy as np
import os


class DataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None

    def load_data(self):
        """加载CSV数据"""
        print("正在加载数据...")
        self.df = pd.read_csv(self.data_path)
        print(f"数据加载完成，共 {self.df.shape[0]} 行，{self.df.shape[1]} 列")
        print(f"列名: {self.df.columns.tolist()}")
        return self.df

    def explore_data(self):
        """数据探索性分析"""
        print("\n=== 数据基本信息 ===")
        print(self.df.info())
        print("\n=== 缺失值统计 ===")
        print(self.df.isnull().sum())
        print("\n=== 描述性统计 ===")
        print(self.df.describe())

        # 查看数据类型
        print("\n=== 数据类型 ===")
        print(self.df.dtypes)

    def handle_missing_values(self):
        """处理缺失值"""
        print("\n=== 处理缺失值 ===")
        missing_before = self.df.isnull().sum().sum()

        # 对于电商数据，缺失值处理策略
        # 如果是用户ID、商品ID等关键字段，删除
        key_cols = ['user_id', 'item_id', 'category_id']
        for col in key_cols:
            if col in self.df.columns:
                self.df = self.df.dropna(subset=[col])

        # 对于非关键字段，用默认值填充
        if 'behavior_type' in self.df.columns:
            self.df['behavior_type'] = self.df['behavior_type'].fillna('unknown')

        if 'timestamp' in self.df.columns:
            self.df['timestamp'] = self.df['timestamp'].fillna(0)

        missing_after = self.df.isnull().sum().sum()
        print(f"缺失值数量: {missing_before} -> {missing_after}")

    def detect_outliers_iqr(self, column):
        """使用IQR方法检测异常值"""
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        return outliers, lower_bound, upper_bound

    def handle_outliers(self):
        """处理异常值"""
        print("\n=== 处理异常值 ===")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            outliers, lower, upper = self.detect_outliers_iqr(col)
            if len(outliers) > 0:
                print(f"列 '{col}' 检测到 {len(outliers)} 个异常值")
                # 对异常值进行截尾处理
                self.df[col] = self.df[col].clip(lower=lower, upper=upper)

    def convert_dtypes(self):
        """数据类型转换"""
        print("\n=== 数据类型转换 ===")

        # 时间戳转换
        if 'timestamp' in self.df.columns:
            self.df['datetime'] = pd.to_datetime(self.df['timestamp'], unit='s')
            self.df['date'] = self.df['datetime'].dt.date
            self.df['hour'] = self.df['datetime'].dt.hour

        # 分类字段转换
        if 'behavior_type' in self.df.columns:
            self.df['behavior_type'] = self.df['behavior_type'].astype('category')

        # 整数类型转换
        int_cols = ['user_id', 'item_id', 'category_id']
        for col in int_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype('int64')

    def build_features(self):
        """构建分析所需字段"""
        print("\n=== 构建特征 ===")

        # 确保有datetime列
        if 'datetime' not in self.df.columns and 'timestamp' in self.df.columns:
            self.df['datetime'] = pd.to_datetime(self.df['timestamp'], unit='s')

        # 用户消费频次（按用户统计）
        if 'user_id' in self.df.columns and 'behavior_type' in self.df.columns:
            # 购买行为频次
            purchase_df = self.df[self.df['behavior_type'] == 'buy']
            user_freq = purchase_df.groupby('user_id').size().reset_index()
            user_freq.columns = ['user_id', 'purchase_frequency']

            # 客单价（假设有价格字段，如果没有则用商品数量代替）
            if 'price' in self.df.columns:
                user_monetary = purchase_df.groupby('user_id')['price'].sum().reset_index()
                user_monetary.columns = ['user_id', 'monetary']
            else:
                # 如果没有价格字段，用购买商品种类数代替
                user_monetary = purchase_df.groupby('user_id')['item_id'].nunique().reset_index()
                user_monetary.columns = ['user_id', 'monetary']

            # 最近购买时间
            if 'datetime' in self.df.columns:
                max_date = self.df['datetime'].max()
                user_recency = purchase_df.groupby('user_id')['datetime'].max().reset_index()
                user_recency.columns = ['user_id', 'last_purchase_date']
                user_recency['recency_days'] = (max_date - user_recency['last_purchase_date']).dt.days

            # 合并用户特征
            self.user_features = user_freq.merge(user_monetary, on='user_id', how='outer')
            if 'recency_days' in locals():
                self.user_features = self.user_features.merge(user_recency[['user_id', 'recency_days']], on='user_id',
                                                              how='outer')

            # 填充缺失值
            self.user_features = self.user_features.fillna(0)
            print(f"构建用户特征完成，共 {len(self.user_features)} 个用户")

            return self.user_features

        return None

    def run_pipeline(self):
        """运行完整的数据处理流程"""
        self.load_data()
        self.explore_data()
        self.handle_missing_values()
        self.handle_outliers()
        self.convert_dtypes()
        user_features = self.build_features()
        return self.df, user_features


if __name__ == "__main__":
    # 测试代码
    processor = DataProcessor("../data/user_behavior.csv")
    df, user_features = processor.run_pipeline()