"""
关联规则挖掘模块：Apriori算法，频繁项集，商品推荐
"""

import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from mlxtend.frequent_patterns import apriori, association_rules
import os


class AprioriAnalyzer:
    def __init__(self, input_df, output_dir="../output"):
        """初始化关联规则分析器"""
        self.df = input_df
        self.output_dir = output_dir
        self.frequent_itemsets = None
        self.rules = None
        self.basket_matrix = None

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/figures", exist_ok=True)

    def prepare_transaction_data(self):
        """准备交易数据，构建商品交易矩阵"""
        print("\n=== 准备关联规则数据 ===")

        # 筛选购买行为
        purchase_df = self.df[self.df['behavior_type'] == 'buy'].copy()

        if purchase_df.empty:
            print("警告：没有找到购买行为数据")
            return None

        print(f"购买记录数: {len(purchase_df)}")
        print(f"独立用户数: {purchase_df['user_id'].nunique()}")
        print(f"独立商品数: {purchase_df['item_id'].nunique()}")

        # 限制商品数量以提高性能（取购买频次最高的商品）
        item_counts = purchase_df['item_id'].value_counts()
        top_items = item_counts.head(50).index.tolist()  # 取Top50商品
        purchase_df = purchase_df[purchase_df['item_id'].isin(top_items)]

        print(f"使用Top {len(top_items)} 商品进行关联分析")

        # 构建用户-商品矩阵（每个用户购买的商品集合）
        # 为了Apriori算法，需要每个用户的购物篮
        user_baskets = purchase_df.groupby('user_id')['item_id'].apply(list).reset_index()
        user_baskets.columns = ['user_id', 'items']

        # 转换为one-hot编码矩阵
        from sklearn.preprocessing import MultiLabelBinarizer
        mlb = MultiLabelBinarizer()
        basket_matrix = mlb.fit_transform(user_baskets['items'])
        self.basket_matrix = pd.DataFrame(
            basket_matrix,
            columns=mlb.classes_,
            index=user_baskets['user_id']
        )

        print(f"交易矩阵形状: {self.basket_matrix.shape}")
        print(
            f"矩阵稀疏度: {1 - self.basket_matrix.sum().sum() / (self.basket_matrix.shape[0] * self.basket_matrix.shape[1]):.2%}")

        return self.basket_matrix

    def mine_frequent_itemsets(self, min_support=0.01):
        """挖掘频繁项集"""
        print(f"\n=== 挖掘频繁项集 (最小支持度={min_support}) ===")

        if self.basket_matrix is None:
            self.prepare_transaction_data()

        # 使用Apriori算法
        self.frequent_itemsets = apriori(
            self.basket_matrix,
            min_support=min_support,
            use_colnames=True,
            max_len=3  # 限制最大项集长度以提高性能
        )

        # 添加项集长度
        self.frequent_itemsets['length'] = self.frequent_itemsets['itemsets'].apply(len)

        print(f"发现 {len(self.frequent_itemsets)} 个频繁项集")
        print("\n频繁项集示例（支持度最高的5个）:")
        print(self.frequent_itemsets.nlargest(5, 'support')[['support', 'length', 'itemsets']])

        return self.frequent_itemsets

    def generate_association_rules(self, min_confidence=0.5, min_lift=1.0):
        """生成关联规则"""
        print(f"\n=== 生成关联规则 (最小置信度={min_confidence}, 最小提升度={min_lift}) ===")

        if self.frequent_itemsets is None:
            self.mine_frequent_itemsets()

        # 生成规则
        self.rules = association_rules(
            self.frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence
        )

        # 过滤低提升度的规则
        self.rules = self.rules[self.rules['lift'] >= min_lift]

        # 排序
        self.rules = self.rules.sort_values('lift', ascending=False)

        print(f"生成 {len(self.rules)} 条关联规则")

        if len(self.rules) > 0:
            print("\nTop 10 关联规则（按提升度排序）:")
            for idx, row in self.rules.head(10).iterrows():
                ante = list(row['antecedents'])[0] if len(row['antecedents']) > 0 else "?"
                cons = list(row['consequents'])[0] if len(row['consequents']) > 0 else "?"
                print(
                    f"  {ante} -> {cons}: supp={row['support']:.3f}, conf={row['confidence']:.3f}, lift={row['lift']:.3f}")

        return self.rules

    def get_recommendations(self, item_id, top_n=5):
        """基于关联规则的商品推荐"""
        if self.rules is None or self.rules.empty:
            print("请先生成关联规则")
            return []

        # 查找包含该商品的规则作为前提
        recommendations = []
        for _, rule in self.rules.iterrows():
            antecedents = list(rule['antecedents'])
            if len(antecedents) == 1 and antecedents[0] == item_id:
                consequents = list(rule['consequents'])
                for cons in consequents:
                    recommendations.append({
                        'recommended_item': cons,
                        'confidence': rule['confidence'],
                        'lift': rule['lift'],
                        'support': rule['support']
                    })

        # 去重并排序
        unique_recs = {}
        for rec in recommendations:
            if rec['recommended_item'] not in unique_recs or rec['lift'] > unique_recs[rec['recommended_item']]['lift']:
                unique_recs[rec['recommended_item']] = rec

        # 按提升度排序
        sorted_recs = sorted(unique_recs.values(), key=lambda x: x['lift'], reverse=True)

        return sorted_recs[:top_n]

    def visualize_association_rules(self):
        """可视化关联规则"""
        if self.rules is None or self.rules.empty:
            print("没有关联规则可可视化")
            return

        print("\n=== 可视化关联规则 ===")

        # 1. 规则散点图（支持度 vs 置信度）
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        scatter = axes[0].scatter(
            self.rules['support'],
            self.rules['confidence'],
            c=self.rules['lift'],
            cmap='viridis',
            alpha=0.6,
            s=50
        )
        axes[0].set_xlabel('支持度')
        axes[0].set_ylabel('置信度')
        axes[0].set_title('关联规则：支持度 vs 置信度（颜色=提升度）')
        plt.colorbar(scatter, ax=axes[0], label='提升度')
        axes[0].grid(True, alpha=0.3)

        # 2. Top规则条形图
        top_rules = self.rules.nlargest(15, 'lift')
        rule_names = [f"{list(r)[0]}" for r in top_rules['antecedents'].head(15)]
        axes[1].barh(range(len(rule_names)), top_rules['lift'].head(15), color='steelblue')
        axes[1].set_yticks(range(len(rule_names)))
        axes[1].set_yticklabels(rule_names)
        axes[1].set_xlabel('提升度')
        axes[1].set_title('Top 15 关联规则（按提升度）')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/association_rules_scatter.png", dpi=150, bbox_inches='tight')
        plt.show()

        # 3. 网络图
        self._plot_rule_network()

    def _plot_rule_network(self):
        """绘制关联规则网络图"""
        # 取Top 20规则
        top_rules = self.rules.nlargest(20, 'lift')

        if len(top_rules) == 0:
            return

        # 构建图
        G = nx.DiGraph()

        for _, rule in top_rules.iterrows():
            ante = list(rule['antecedents'])
            cons = list(rule['consequents'])
            if ante and cons:
                ante_name = str(ante[0])
                cons_name = str(cons[0])
                G.add_edge(ante_name, cons_name, weight=rule['lift'], confidence=rule['confidence'])

        if len(G.nodes()) == 0:
            return

        # 绘图
        plt.figure(figsize=(12, 10))

        # 布局
        pos = nx.spring_layout(G, k=2, iterations=50)

        # 节点颜色和大小
        node_sizes = [G.degree(node) * 300 for node in G.nodes()]

        # 绘制网络
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='lightblue', alpha=0.8)
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')

        # 绘制边
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=weights,
                               edge_color='gray', alpha=0.6, arrows=True, arrowsize=15)

        plt.title('关联规则网络图（节点大小=度中心性，边宽=提升度）', fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/figures/rule_network.png", dpi=150, bbox_inches='tight')
        plt.show()

    def get_top_recommendations(self, top_n=10):
        """获取Top商品推荐组合"""
        if self.rules is None or self.rules.empty:
            return []

        recommendations = []
        for _, rule in self.rules.iterrows():
            antecedents = list(rule['antecedents'])
            consequents = list(rule['consequents'])
            if len(antecedents) == 1 and len(consequents) == 1:
                recommendations.append({
                    'if_buy': antecedents[0],
                    'then_buy': consequents[0],
                    'confidence': rule['confidence'],
                    'lift': rule['lift'],
                    'support': rule['support']
                })

        # 去重并保留最佳规则
        best_recs = {}
        for rec in recommendations:
            key = f"{rec['if_buy']}_{rec['then_buy']}"
            if key not in best_recs or rec['lift'] > best_recs[key]['lift']:
                best_recs[key] = rec

        sorted_recs = sorted(best_recs.values(), key=lambda x: x['lift'], reverse=True)

        print("\n=== 商品组合推荐策略 ===")
        print("Top 10 推荐组合:")
        for i, rec in enumerate(sorted_recs[:top_n], 1):
            print(f"{i:2d}. 购买 {rec['if_buy']} 推荐 {rec['then_buy']}")
            print(f"    置信度: {rec['confidence']:.2%}, 提升度: {rec['lift']:.2f}")

        return sorted_recs[:top_n]

    def run_pipeline(self, min_support=0.01, min_confidence=0.3, min_lift=1.0):
        """运行完整的关联规则分析流程"""
        self.prepare_transaction_data()
        self.mine_frequent_itemsets(min_support)
        self.generate_association_rules(min_confidence, min_lift)
        self.visualize_association_rules()
        recommendations = self.get_top_recommendations()

        return self.rules, recommendations


if __name__ == "__main__":
    from src.data_processing import DataProcessor

    processor = DataProcessor("../data/user_behavior.csv")
    df, _ = processor.run_pipeline()

    analyzer = AprioriAnalyzer(df)
    rules, recs = analyzer.run_pipeline(min_support=0.02, min_confidence=0.3)