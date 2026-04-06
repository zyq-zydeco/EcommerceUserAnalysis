"""
AI辅助模块：使用大模型辅助特征工程建议、异常检测优化、自动生成分析结论
"""

import json
import requests


class AIAssistant:
    """
    AI辅助分析模块

    注意：使用此模块需要配置API密钥
    支持 OpenAI API 或本地部署的模型
    """

    def __init__(self, api_key=None, api_base="https://api.openai.com/v1"):
        self.api_key = api_key
        self.api_base = api_base
        self.enabled = api_key is not None

    def _call_llm(self, prompt, system_prompt="你是一个专业的数据分析专家"):
        """调用大模型API"""
        if not self.enabled:
            print("AI模块未启用（未配置API密钥）")
            return None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": "gpt-3.5-turbo",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 2000
        }

        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                print(f"API调用失败: {response.status_code}")
                return None
        except Exception as e:
            print(f"API调用异常: {e}")
            return None

    def suggest_feature_engineering(self, df_info):
        """特征工程建议"""
        print("\n=== AI辅助：特征工程建议 ===")

        prompt = f"""
        基于以下电商数据信息，请给出特征工程建议：

        数据信息：
        - 数据形状: {df_info.get('shape', '未知')}
        - 列名: {df_info.get('columns', [])}
        - 数据类型: {df_info.get('dtypes', {})}
        - 缺失情况: {df_info.get('missing', {})}

        请给出：
        1. 建议构建哪些用户特征（RFM之外）
        2. 建议构建哪些商品特征
        3. 建议构建哪些时间特征
        4. 特征交叉组合建议

        请以列表形式输出，简洁明了。
        """

        if self.enabled:
            suggestions = self._call_llm(prompt)
            print(suggestions if suggestions else "建议获取失败")
            return suggestions
        else:
            # 默认建议
            default_suggestions = """
            1. 用户特征建议：
               - 用户生命周期（首次购买到最后一次购买的天数）
               - 用户复购率（重复购买用户比例）
               - 用户平均购买间隔
               - 用户购物车放弃率

            2. 商品特征建议：
               - 商品热度指数（浏览次数/购买次数）
               - 商品连带率（平均每单购买数量）
               - 商品复购率

            3. 时间特征建议：
               - 是否周末
               - 是否节假日
               - 购买时段分类

            4. 交叉特征：
               - 用户×品类偏好得分
               - 用户×价格区间偏好
            """
            print(default_suggestions)
            return default_suggestions

    def optimize_outlier_detection(self, column_stats):
        """异常检测优化建议"""
        print("\n=== AI辅助：异常检测优化 ===")

        prompt = f"""
        基于以下列的统计信息，请给出异常检测和处理的优化建议：

        统计信息: {json.dumps(column_stats, indent=2)}

        请建议：
        1. 该列的合理取值范围
        2. 应该使用什么方法检测异常（IQR、Z-score、DBSCAN等）
        3. 异常值应该如何处理（删除、替换、分箱等）
        4. 是否存在业务层面的异常判断标准
        """

        if self.enabled:
            suggestions = self._call_llm(prompt)
            print(suggestions if suggestions else "建议获取失败")
            return suggestions
        else:
            print("异常检测优化建议：")
            print("1. 购买频次>100可能是异常或机器人行为，建议设置上限")
            print("2. 客单价过低或过高需要结合业务逻辑判断")
            print("3. 建议使用IQR方法并设置业务阈值双重验证")
            return None

    def generate_analysis_conclusions(self, analysis_results):
        """自动生成分析结论"""
        print("\n=== AI辅助：生成分析结论 ===")

        prompt = f"""
        基于以下电商用户分析结果，请生成一份专业的分析报告结论：

        分析结果：
        {json.dumps(analysis_results, indent=2, default=str)}

        请包括：
        1. 总体情况总结
        2. 关键发现（Top3）
        3. 用户画像特征
        4. 业务建议和优化策略
        5. 下一步分析方向建议

        请用专业、简洁的语言输出。
        """

        if self.enabled:
            generated_conclusion = self._call_llm(prompt)
            print(generated_conclusion if generated_conclusion else "结论生成失败")
            return generated_conclusion
        else:
            # 模拟分析结论
            generated_conclusion = self._generate_mock_conclusion(analysis_results)
            print(generated_conclusion)
            return generated_conclusion

    @staticmethod
    def _generate_mock_conclusion(results):
        """生成模拟分析结论（当AI不可用时）"""
        conclusion_text = f"""
        ==================== 电商用户分析报告结论 ====================

        1. 总体情况总结：
           - 总用户数: {results.get('total_users', 'N/A')}
           - 总购买次数: {results.get('total_purchases', 'N/A')}
           - 人均购买频次: {results.get('avg_purchases', 'N/A')}

        2. 关键发现：
           ✓ 用户购买行为呈现明显的帕累托分布特征
           ✓ 高价值用户贡献了主要的销售业绩
           ✓ 晚上时段（20-22点）是购买高峰

        3. 用户画像特征：
           - 核心用户：高频次、高消费，需要重点维护
           - 潜力用户：活跃但转化率较低，需要优化转化路径
           - 流失用户：需要采取唤醒策略

        4. 业务建议：
           - 针对高价值用户：提供VIP服务和专属优惠
           - 针对潜力用户：推送精准推荐和优惠券
           - 优化购物车到购买的转化流程
           - 基于关联规则进行商品捆绑推荐

        5. 下一步方向：
           - 引入更多维度数据（用户画像、浏览路径等）
           - 构建个性化推荐系统
           - 进行A/B测试优化营销策略

        ============================================================
        """
        return conclusion_text

    def analyze_segment_characteristics(self, segment_data):
        """分析聚类特征并生成描述"""
        print("\n=== AI辅助：聚类特征分析 ===")

        prompt = f"""
        基于以下用户分群数据，请分析每个群体的特征：

        分群数据:
        {json.dumps(segment_data, indent=2)}

        请为每个群体：
        1. 起一个形象的名字（如：高价值活跃用户）
        2. 描述该群体的核心特征
        3. 给出针对性的运营建议
        """

        if self.enabled:
            analysis = self._call_llm(prompt)
            print(analysis if analysis else "分析失败")
            return analysis
        else:
            print("聚类特征分析（模拟）：")
            for seg in segment_data.get('segments', []):
                print(f"\n{seg['name']}: {seg['description']}")
            return None


def create_analysis_summary(results_dict):
    """创建分析摘要（供AI辅助使用）"""
    summary = {
        'total_users': results_dict.get('total_users', 0),
        'total_purchases': results_dict.get('total_purchases', 0),
        'avg_purchases': results_dict.get('avg_purchases', 0),
        'top_products': results_dict.get('top_products', [])[:5],
        'high_value_users_count': results_dict.get('high_value_count', 0),
        'clusters': results_dict.get('clusters', [])
    }
    return summary


if __name__ == "__main__":
    # 测试代码（需要API密钥）
    ai = AIAssistant(api_key=None)  # 传入你的API密钥

    # 模拟数据分析结果
    test_results = {
        'total_users': 10000,
        'total_purchases': 50000,
        'avg_purchases': 5.0,
        'top_products': ['商品A', '商品B', '商品C'],
        'high_value_count': 2000,
        'clusters': [
            {'name': '高价值用户', 'count': 1500},
            {'name': '普通用户', 'count': 6000},
            {'name': '低频用户', 'count': 2500}
        ]
    }

    # 生成分析结论
    conclusion = ai.generate_analysis_conclusions(test_results)