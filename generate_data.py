"""
电商用户行为数据生成脚本
生成真实感较强的用户行为数据用于分析
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# 设置随机种子，确保结果可复现
np.random.seed(42)
random.seed(42)


def generate_user_behavior_data(n_users=5000, n_days=90, output_path="data/user_behavior.csv"):
    """
    生成电商用户行为数据

    参数:
    - n_users: 用户数量
    - n_days: 数据天数
    - output_path: 输出文件路径
    """

    print("=" * 60)
    print("开始生成电商用户行为数据")
    print("=" * 60)

    # 设置日期范围
    end_date = datetime(2024, 3, 1)
    start_date = end_date - timedelta(days=n_days)

    # 生成商品和品类数据
    n_items = 1000
    n_categories = 50

    # 商品-品类映射（模拟真实场景）
    item_categories = {}
    for item_id in range(1, n_items + 1):
        # 每个商品属于1-3个品类，但主品类只有一个
        main_category = np.random.randint(1, n_categories + 1)
        item_categories[item_id] = main_category

    # 用户购买力分层（影响消费行为）
    user_tiers = {
        'high': {'prob': 0.15, 'frequency_mult': 2.5, 'price_sensitivity': 0.3},
        'medium': {'prob': 0.35, 'frequency_mult': 1.2, 'price_sensitivity': 0.6},
        'low': {'prob': 0.50, 'frequency_mult': 0.6, 'price_sensitivity': 0.9}
    }

    # 为用户分配分层
    user_tier_map = {}
    for user_id in range(1, n_users + 1):
        rand = np.random.random()
        cumulative = 0
        for tier, info in user_tiers.items():
            cumulative += info['prob']
            if rand <= cumulative:
                user_tier_map[user_id] = tier
                break

    # 用户活跃度（影响行为频率）
    user_activity = {}
    for user_id in range(1, n_users + 1):
        tier = user_tier_map[user_id]
        base_activity = np.random.exponential(scale=1.0)
        if tier == 'high':
            base_activity *= 3
        elif tier == 'medium':
            base_activity *= 1.5
        user_activity[user_id] = min(base_activity, 5)

    # 生成时间序列数据
    records = []
    current_date = start_date

    # 每周活跃模式（工作日 vs 周末）
    weekday_multipliers = {
        0: 0.8,  # 周一
        1: 0.9,  # 周二
        2: 0.9,  # 周三
        3: 0.9,  # 周四
        4: 1.0,  # 周五
        5: 1.3,  # 周六
        6: 1.2  # 周日
    }

    # 每小时活跃模式
    hour_multipliers = {
        0: 0.2, 1: 0.1, 2: 0.05, 3: 0.05, 4: 0.05, 5: 0.1,
        6: 0.3, 7: 0.5, 8: 0.7, 9: 0.9, 10: 1.0, 11: 1.1,
        12: 1.2, 13: 1.0, 14: 1.0, 15: 1.1, 16: 1.1, 17: 1.0,
        18: 1.2, 19: 1.5, 20: 1.8, 21: 1.9, 22: 1.5, 23: 0.8
    }

    print(f"生成时间范围: {start_date.date()} 到 {end_date.date()}")
    print(f"用户数量: {n_users}")
    print(f"商品数量: {n_items}")
    print(f"品类数量: {n_categories}")

    # 记录每个用户的累计行为，用于生成更真实的序列
    user_behavior_history = {user_id: {'last_action_time': start_date, 'action_count': 0}
                             for user_id in range(1, n_users + 1)}

    # 生成每个用户的行为记录
    for user_id in range(1, n_users + 1):
        if user_id % 500 == 0:
            print(f"正在生成用户 {user_id}/{n_users} 的行为数据...")

        tier = user_tier_map[user_id]
        activity_level = user_activity[user_id]

        # 计算该用户的总行为次数（基于活跃度和用户分层）
        base_actions = int(activity_level * 50 * user_tiers[tier]['frequency_mult'])
        # 添加随机波动
        total_actions = max(10, int(np.random.normal(base_actions, base_actions * 0.3)))

        # 生成该用户的时间戳（按时间顺序）
        user_timestamps = []
        current_time = start_date

        for _ in range(total_actions):
            # 基于时间和活跃模式计算下一个行为的时间间隔
            weekday = current_time.weekday()
            hour = current_time.hour

            # 计算基础间隔（小时）
            base_interval_hours = 24 / (activity_level * 2)

            # 根据活跃模式调整
            weekday_factor = weekday_multipliers[weekday]
            hour_factor = hour_multipliers[hour]

            # 实际间隔（添加随机性）
            interval_hours = base_interval_hours / (weekday_factor * hour_factor)
            interval_hours = np.random.exponential(scale=interval_hours)

            # 确保间隔不会太大
            interval_hours = min(interval_hours, 48)

            # 更新时间
            current_time += timedelta(hours=interval_hours)

            if current_time > end_date:
                break

            user_timestamps.append(current_time)

        # 为该用户生成行为记录
        for timestamp in user_timestamps:
            # 确定行为类型（浏览、收藏、加购、购买）
            # 购买转化率受用户分层影响
            rand = np.random.random()

            # 基础行为概率
            if rand < 0.6:  # 60% 浏览
                behavior = 'pv'
            elif rand < 0.75:  # 15% 收藏
                behavior = 'fav'
            elif rand < 0.85:  # 10% 加购
                behavior = 'cart'
            else:  # 15% 购买
                behavior = 'buy'

            # 高价值用户购买概率更高
            if tier == 'high' and behavior == 'cart':
                if np.random.random() < 0.6:  # 60% 加购后购买
                    behavior = 'buy'

            # 选择商品（基于热门商品分布）
            # 创建热门商品（帕累托分布）
            if np.random.random() < 0.8:  # 80% 概率选择热门商品
                # 热门商品：前20%的商品占80%的流量
                hot_items = list(range(1, int(n_items * 0.2) + 1))
                item_id = np.random.choice(hot_items)
            else:
                item_id = np.random.randint(1, n_items + 1)

            category_id = item_categories[item_id]

            # 时间戳转换
            timestamp_unix = int(timestamp.timestamp())

            records.append({
                'user_id': user_id,
                'item_id': item_id,
                'category_id': category_id,
                'behavior_type': behavior,
                'timestamp': timestamp_unix
            })

    # 转换为DataFrame
    df = pd.DataFrame(records)

    # 按时间排序
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"\n数据生成完成！")
    print(f"总记录数: {len(df):,}")
    print(f"独立用户数: {df['user_id'].nunique():,}")
    print(f"独立商品数: {df['item_id'].nunique():,}")

    # 行为分布统计
    print("\n行为类型分布:")
    behavior_dist = df['behavior_type'].value_counts()
    for behavior, count in behavior_dist.items():
        print(f"  {behavior}: {count:,} ({count / len(df) * 100:.1f}%)")

    # 保存数据
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n数据已保存到: {output_path}")

    return df


def generate_extended_data():
    """生成扩展数据（包含价格字段的完整数据）"""
    print("\n" + "=" * 60)
    print("生成扩展数据（包含价格字段）")
    print("=" * 60)

    # 先生成基础数据
    df = generate_user_behavior_data(n_users=3000, n_days=60)

    # 为商品添加价格
    # 不同品类价格分布不同
    category_prices = {}
    categories = df['category_id'].unique()

    for category in categories:
        # 每个品类有不同的价格区间
        if category % 5 == 0:
            # 奢侈品品类
            price_range = (500, 5000)
        elif category % 5 == 1:
            # 电子产品
            price_range = (100, 2000)
        elif category % 5 == 2:
            # 日用品
            price_range = (10, 200)
        elif category % 5 == 3:
            # 服装
            price_range = (50, 800)
        else:
            # 食品
            price_range = (5, 150)

        # 为品类内商品生成价格（对数正态分布）
        prices = np.random.lognormal(mean=np.log(np.mean(price_range)),
                                     sigma=0.5,
                                     size=df[df['category_id'] == category]['item_id'].nunique())
        prices = np.clip(prices, price_range[0], price_range[1])

        unique_items = df[df['category_id'] == category]['item_id'].unique()
        for i, item in enumerate(unique_items):
            category_prices[item] = round(prices[i], 2)

    # 添加价格列
    df['price'] = df['item_id'].map(category_prices)

    # 只保留购买记录的价格
    df.loc[df['behavior_type'] != 'buy', 'price'] = 0

    # 保存扩展数据
    output_path = "data/user_behavior_with_price.csv"
    df.to_csv(output_path, index=False)
    print(f"扩展数据已保存到: {output_path}")
    print(f"平均客单价: {df[df['behavior_type'] == 'buy']['price'].mean():.2f}")

    return df


def generate_sample_data_for_testing():
    """生成小规模测试数据（快速测试用）"""
    print("\n生成小规模测试数据...")
    df = generate_user_behavior_data(n_users=500, n_days=30)
    return df


if __name__ == "__main__":
    import os

    # 创建data目录
    os.makedirs("data", exist_ok=True)

    # 生成标准数据文件
    print("选择数据规模:")
    print("1. 小规模测试数据 (500用户, 30天)")
    print("2. 中等规模数据 (3000用户, 60天)")
    print("3. 大规模数据 (5000用户, 90天)")
    print("4. 生成扩展数据（包含价格字段）")

    choice = input("请选择 (1-4, 默认2): ").strip()

    if choice == '1':
        df = generate_sample_data_for_testing()
    elif choice == '3':
        df = generate_user_behavior_data(n_users=5000, n_days=90)
    elif choice == '4':
        df = generate_extended_data()
    else:
        df = generate_user_behavior_data(n_users=3000, n_days=60)

    print("\n" + "=" * 60)
    print("数据生成完成！可以运行 python main.py 开始分析")
    print("=" * 60)

    # 显示数据样例
    print("\n数据样例:")
    print(df.head(10))

    print("\n数据统计:")
    print(f"总记录数: {len(df):,}")
    print(
        f"日期范围: {pd.to_datetime(df['timestamp'], unit='s').min()} 到 {pd.to_datetime(df['timestamp'], unit='s').max()}")