"""
游戏聊天数据分析器 - 核心模块（无UI依赖）
可直接在命令行运行，输出分析报告
修改点：使用朴素贝叶斯三分类模型进行情感分析，基于原始对话文本分析
公式：强烈喜爱×0.4 + 一般喜爱×0.3 + 中性×0.3 - 一般不满×0.3 - 强烈不满×0.4
"""

import re
import pickle
import jieba
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime

# ==================== 情感分析引擎 ====================
class SentimentAnalyzer:
    """中文游戏聊天情感分析器（基于朴素贝叶斯 + 关键词）"""

    def __init__(self):
        # 加载朴素贝叶斯模型
        try:
            with open('game_sentiment_model.pkl', 'rb') as f:
                self.nb_model = pickle.load(f)
            with open('game_vectorizer.pkl', 'rb') as f:
                self.nb_vectorizer = pickle.load(f)
            self.use_nb = True
            print("✅ 已加载朴素贝叶斯模型")
        except Exception as e:
            self.use_nb = False
            print(f"⚠️ 无法加载朴素贝叶斯模型 ({e})，将仅使用关键词匹配")
            print("   请先运行 train_bayes.py 训练模型")

        # 关键词库（作为兜底或强特征补充）
        self.strong_positive = [
            '牛逼', '强', '爽', '太爽了', '必买', '推荐', '好用', '厉害',
            '完美', '无敌', '神器', '超强', '最强', '必须', '真香',
            '都用'
        ]
        self.positive = [
            '不错', '可以', '还行', '好', '赞', '喜欢', '舒服', '给力',
            '满意', '合适', '适合', '稳', '靠谱'
        ]
        self.strong_negative = [
            '垃圾', '坑', '废物', '辣鸡', '建议卸载', '退款', '恶心',
            '恶臭', '烂', '拉胯', '毒瘤', '崩溃', '劝退'
        ]
        self.negative = [
            '弱', '差', '没用', '鸡肋', '一般', '失望', '不行', '难用',
            '不好', '不推荐', '无语', '无聊', '单调'
        ]

    def analyze_message(self, text):
        """分析单条消息的情感（优先使用朴素贝叶斯三分类模型）"""
        text_lower = text.lower()
        
        # 1. 尝试使用朴素贝叶斯模型（三分类：0=消极, 1=中性, 2=积极）
        if self.use_nb:
            try:
                # 分词
                tokenized = " ".join(jieba.cut(text))
                # 向量化
                vec = self.nb_vectorizer.transform([tokenized])
                # 预测概率（三分类：probs[0]=消极, probs[1]=中性, probs[2]=积极）
                probs = self.nb_model.predict_proba(vec)[0]
                
                # 获取各类别概率
                prob_negative = probs[0]  # 消极概率
                prob_neutral = probs[1]   # 中性概率
                prob_positive = probs[2]  # 积极概率
                
                # 找到最大概率的类别
                max_prob = max(prob_negative, prob_neutral, prob_positive)
                max_idx = np.argmax(probs)
                
                # 根据最大概率类别和置信度决定情感类别
                if max_idx == 2:  # 积极
                    if prob_positive >= 0.7:
                        return 2, 'strong_positive', prob_positive
                    else:
                        return 1, 'positive', prob_positive
                elif max_idx == 0:  # 消极
                    if prob_negative >= 0.7:
                        return -2, 'strong_negative', prob_negative
                    else:
                        return -1, 'negative', prob_negative
                else:  # 中性
                    return 0, 'neutral', prob_neutral

            except Exception as e:
                print(f"⚠️ NB模型预测失败: {e}")
        
        # 2. 模型不可用或失败时，回退到关键词匹配
        score, sentiment = self._keyword_based_analysis(text_lower)
        return score, sentiment, None

    def _keyword_based_analysis(self, text_lower):
        """关键词匹配分析（备用方案）"""
        score = 0
        sentiment = 'neutral'

        # 检查强烈正面
        for keyword in self.strong_positive:
            if keyword in text_lower:
                score += 2
                sentiment = 'strong_positive'
                break

        # 检查一般正面
        if score == 0:
            for keyword in self.positive:
                if keyword in text_lower:
                    score += 1
                    sentiment = 'positive'
                    break

        # 检查强烈负面
        for keyword in self.strong_negative:
            if keyword in text_lower:
                score -= 2
                sentiment = 'strong_negative'
                break

        # 检查一般负面
        if score >= 0:
            for keyword in self.negative:
                if keyword in text_lower:
                    score -= 1
                    sentiment = 'negative'
                    break
        
        return score, sentiment

# ==================== 装备提取器 ====================
class EquipmentExtractor:
    """从聊天中提取装备名称"""

    def __init__(self):
        # 装备名称列表（按长度降序排列，优先匹配长名称）
        self.equipment_patterns = [
            '喷气背包',
            '大蓝闪蝶',
            '面包炉',
            '两个球',
            '扑克牌',
            '棒棒糖',
            '小黄鸭',
            '稻草人',
            '斐济杯',
            '驾驶员',
            '爆米花',
            '面包',
            '秃鹫',
            '火锅',
            '浴桶',
            '肥皂',
            '水壶',
            '瓜',
            '马',
            '猫咪',
            '蜜蜂',
            '仙人掌',
            '背包',
            '磨盘',
        ]

    def extract_equipments(self, text):
        """从文本中提取装备名称（只返回装备名本身，不包含修饰语）"""
        found = []
        # 按长度降序匹配，避免短名称误匹配
        for pattern in self.equipment_patterns:
            if pattern in text:
                # 只添加装备名本身，不添加任何修饰
                if pattern not in found:  # 去重
                    found.append(pattern)
        return found

# ==================== 数据处理器 ====================
class ChatDataProcessor:
    """处理聊天数据"""

    def __init__(self):
        self.sentiment_analyzer = SentimentAnalyzer()
        self.equipment_extractor = EquipmentExtractor()

    def parse_chat_log(self, text):
        """
        解析【参与者话术总结】板块
        格式示例：- [用户_363301KK]｜363301KK｜情绪:中性-信息分享；动机:xxx；行为:展示游戏截图...
        """
        messages = []
        
        # 提取所有包含"行为:"的总结行
        # 匹配组：1=用户名, 2=用户ID, 3=情绪, 4=行为描述
        pattern = r'-\s*\[(.*?)\]｜(.*?)｜情绪:(.*?)[;；].*?行为:(.*?)(?:[;；]|$)'
        matches = re.findall(pattern, text)
        
        for username, user_id, sentiment_raw, behavior_desc in matches:
            messages.append({
                'username': username.strip(),
                'user_id': user_id.strip(),
                'sentiment_raw': sentiment_raw.strip(), # 保留原始情绪标签备用
                'content': behavior_desc.strip(),       # 将"行为描述"作为分析内容
                'timestamp': 'N/A'                      # 总结中无精确时间戳
            })

        print(f"✅ 已提取 {len(messages)} 条行为总结用于分析")
        return messages
    
    def parse_original_dialogue(self, text):
        """
        解析【具体对话】板块，提取原始对话消息
        格式示例：[2026-09-10 14:52:32] 用户_363301KK(363301KK): 许愿面包开局
        """
        original_messages = []
        
        # 按主题分割
        topics = re.split(r'【主题 \d+】', text)
        
        for topic in topics[1:]:  # 跳过第一个空白
            # 提取具体对话部分
            dialogue_match = re.search(r'【具体对话】\n(.*?)(?:\n【主题|$)', topic, re.DOTALL)
            if not dialogue_match:
                continue
            
            dialogue_text = dialogue_match.group(1)
            
            # 解析每条消息
            # 格式: [时间戳] 用户名(用户ID): 消息内容
            msg_pattern = r'\[([^\]]+)\]\s+([^(]+)\(([^)]+)\):\s+(.+?)(?=\n\[|$)'
            matches = re.findall(msg_pattern, dialogue_text, re.DOTALL)
            
            for timestamp, username, user_id, content in matches:
                original_messages.append({
                    'timestamp': timestamp.strip(),
                    'username': username.strip(),
                    'user_id': user_id.strip(),
                    'content': content.strip()
                })
        
        print(f"✅ 已提取 {len(original_messages)} 条原始对话消息")
        return original_messages

    def analyze_equipment_sentiment(self, messages=None, original_messages=None):
        """
        分析装备的情感数据
        - 直接从原始对话中提取装备、统计提及次数、参与用户数和情感分析
        """
        equipment_data = defaultdict(lambda: {
            'mentions': [],  # 原始对话中的提及（用于情感分析和统计）
            'total_score': 0,
            'weighted_score': 0,
            'sentiment_distribution': Counter(),
            'behavior_distribution': Counter(),
            'users': set(),  # 从原始对话中统计的用户
            'sentiment_probabilities': [],
        })
        
        # 直接从原始对话中进行分析
        if original_messages:
            for msg in original_messages:
                content = msg['content']
                # 提取装备
                equipments = self.equipment_extractor.extract_equipments(content)
                
                if equipments:
                    # 情感分析（对原始对话进行分析）
                    score, sentiment, sentiment_prob = self.sentiment_analyzer.analyze_message(content)
                    
                    # 行为类型推断 (简单基于关键词)
                    behavior_type = 'normal'
                    behavior_weight = 1.0
                    if any(k in content for k in ['分享', '展示', '截图']):
                        behavior_type = 'share'
                    elif any(k in content for k in ['询问', '请教', '问']):
                        behavior_type = 'ask'
                    elif any(k in content for k in ['推荐', '建议', '安利']):
                        behavior_type = 'recommend'
                        behavior_weight = 1.5
                    elif any(k in content for k in ['吐槽', '抱怨', '不满']):
                        behavior_type = 'complain'
                        behavior_weight = 1.5

                    for equipment in equipments:
                        data = equipment_data[equipment]
                        
                        # 记录原始对话中的提及（包含情感分析结果）
                        data['mentions'].append({
                            'content': content,
                            'username': msg['username'],
                            'user_id': msg['user_id'],
                            'timestamp': msg['timestamp'],
                            'sentiment': sentiment,
                            'score': score,
                            'behavior': behavior_type,
                            'sentiment_probability': sentiment_prob
                        })
                        
                        # 统计用户
                        data['users'].add(msg['username'])
                        
                        # 累计分数和分布
                        data['total_score'] += score
                        data['weighted_score'] += score * behavior_weight
                        data['sentiment_distribution'][sentiment] += 1
                        data['behavior_distribution'][behavior_type] += 1
                        
                        if sentiment_prob is not None:
                            data['sentiment_probabilities'].append(sentiment_prob)

        return equipment_data

    def calculate_love_score(self, equipment_data):
        """计算装备喜爱度评分（0-100）
        核心公式（差异化权重 + 贝叶斯平滑）：
        1. 基础分 = 强烈喜爱占比×0.4 + 一般喜爱占比×0.3 + 中性占比×0.3 - 一般不满占比×0.3 - 强烈不满占比×0.4
        2. 基础分范围[-1,1]，线性映射到0-100分：raw_score = (基础分 + 1) / 2 * 100
        3. 贝叶斯平滑：adjusted_score = (raw_score × 样本量 + 先验分数×先验样本量) / (样本量 + 先验样本量)
        作用：小样本向中性值收缩，避免极端分数；大样本基本不受影响
        """
        results = {}

        # 情感权重配置（可根据需求调整）
        sentiment_weights = {
            'strong_positive': 0.4,  # 强烈喜爱
            'positive': 0.3,         # 一般喜爱
            'neutral': 0.3,          # 中性
            'negative': -0.3,        # 一般不满（负权重）
            'strong_negative': -0.4  # 强烈不满（负权重）
        }
        
        # 贝叶斯平滑参数
        PRIOR_SCORE = 50.0  # 先验分数（中性值，0-100分制）
        PRIOR_SAMPLE_SIZE = 5  # 先验样本量（相当于需要至少5条讨论才可信）

        for equipment, data in equipment_data.items():
            # 使用原始对话中的提及次数
            mention_count = len(data['mentions'])
            if mention_count == 0:
                continue

            # 1. 计算加权基础分
            base_score = 0.0
            sent_dist = data['sentiment_distribution']
            for sentiment_type, count in sent_dist.items():
                rate = count / mention_count  # 该情感类型占比
                weight = sentiment_weights.get(sentiment_type, 0.0)  # 对应权重
                base_score += rate * weight  # 加权累加

            # 2. 基础分线性映射到0-100分（原始分数）
            raw_score = (base_score + 1) / 2 * 100
            raw_score = max(0, min(100, raw_score))  # 边界限制0-100

            # 3. 应用贝叶斯平滑，避免小样本偏差
            # 公式：调整后分数 = (原始分数 × 样本量 + 先验分数 × 先验样本量) / (样本量 + 先验样本量)
            love_score = (raw_score * mention_count + PRIOR_SCORE * PRIOR_SAMPLE_SIZE) / (mention_count + PRIOR_SAMPLE_SIZE)
            love_score = round(love_score, 1)  # 保留1位小数

            # 3. 计算正面率（原报告展示用，保留）
            #positive_num = sent_dist.get('strong_positive', 0) + sent_dist.get('positive', 0)
            #positive_rate_show = (positive_num / mention_count) * 100

            # 4. 保留原平均情感分（报告展示用，非评分依据）
            avg_score = round(data['total_score'] / mention_count, 2)

            # 计算概率统计（朴素贝叶斯模型）
            prob_stats = {}
            if data['sentiment_probabilities']:
                probs = data['sentiment_probabilities']
                prob_stats = {
                    'avg_probability': round(sum(probs) / len(probs), 4),
                    'min_probability': round(min(probs), 4),
                    'max_probability': round(max(probs), 4),
                    'prob_count': len(probs)
                }
            
            results[equipment] = {
                'love_score': love_score,          # 贝叶斯平滑后的喜爱度（0-100）
                'raw_score': round(raw_score, 1),  # 原始分数（平滑前，用于对比）
                'mention_count': mention_count,    # 提及次数（从原始对话统计）
                'user_count': len(data['users']),  # 参与讨论用户数（从原始对话统计）
                'avg_score': avg_score,            # 原情感分平均值（仅展示）
                'sentiment_dist': dict(sent_dist), # 原始情感分布
                'behavior_dist': dict(data['behavior_distribution']), # 行为分布
                'mentions': data['mentions'],      # 原始对话中的提及详情（包含情感分析）
                'prob_stats': prob_stats,          # 概率统计信息
                # 展示各情感类型的加权贡献（方便调试/报告）
                'score_details': {
                    'strong_positive_contrib': round(sent_dist.get('strong_positive',0)/mention_count * 0.4, 3),
                    'positive_contrib': round(sent_dist.get('positive',0)/mention_count * 0.3, 3),
                    'neutral_contrib': round(sent_dist.get('neutral',0)/mention_count * 0.3, 3),
                    'negative_contrib': round(sent_dist.get('negative',0)/mention_count * (-0.3), 3),
                    'strong_negative_contrib': round(sent_dist.get('strong_negative',0)/mention_count * (-0.4), 3),
                    'base_score': round(base_score, 3),
                    'raw_score': round(raw_score, 1),  # 原始分数
                    'bayesian_adjusted': True  # 标记已应用贝叶斯平滑
                }
            }

        return results

# ==================== 命令行输出 ====================
def print_analysis_report(results):
    """打印分析报告"""

    print("\n" + "=" * 80)
    print(" " * 25 + "🎮 装备喜爱度分析报告")
    print("=" * 80)

    # 按新喜爱度分数降序排序
    sorted_equipment = sorted(
        results.items(),
        key=lambda x: x[1]['love_score'],
        reverse=True
    )

    # 排行榜
    print("\n📊 装备喜爱度排行榜（差异化权重版）")
    print("-" * 80)
    print(f"{'排名':<6} {'装备名称':<15} {'喜爱度':<15} {'星级':<10} {'讨论':<8}")
    print("-" * 80)

    for rank, (equipment, data) in enumerate(sorted_equipment, 1):
        stars = "⭐" * int(data['love_score'] / 20)  # 星级随新分数变化
        print(f"{rank:<6} {equipment:<15} {data['love_score']:>5.1f}/100 {'':<5} "
              f"{stars:<10} {data['mention_count']:<8}")

    # 详细分析（TOP 3）
    print("\n" + "=" * 80)
    print("🔍 TOP 3 装备详细分析")
    print("=" * 80)

    for rank, (equipment, data) in enumerate(sorted_equipment[:3], 1):
        print(f"\n【{rank}. {equipment}】")
        print("-" * 80)

        # 按新分数重新定义评级标准
        score = data['love_score']
        if score >= 80:
            rating = "🔥 爆款装备 - 强烈推荐扩大宣传"
        elif score >= 60:
            rating = "✅ 受欢迎装备 - 继续保持"
        elif score >= 40:
            rating = "⚠️  一般装备 - 需要改进"
        else:
            rating = "❌ 问题装备 - 需要重大调整"

        print(f"评级: {rating}")
        print(f"\n核心数据:")
        print(f"  • 喜爱度: {data['love_score']}/100（贝叶斯平滑后）")
        if data.get('raw_score') is not None:
            print(f"  • 原始分数: {data['raw_score']}/100（平滑前）")
        print(f"  • 讨论热度: {data['mention_count']}条消息，{data['user_count']}人参与")
        
        # 显示朴素贝叶斯模型概率统计（如果可用）
        if data.get('prob_stats') and data['prob_stats']:
            prob_stats = data['prob_stats']
            print(f"  • 情感概率分析（朴素贝叶斯）:")
            print(f"    - 平均概率: {prob_stats['avg_probability']} (范围: {prob_stats['min_probability']} - {prob_stats['max_probability']})")
            print(f"    - 概率样本数: {prob_stats['prob_count']}/{data['mention_count']}")
        
        print(f"\n加权贡献明细（公式：强烈喜爱×0.4 + 一般喜爱×0.3 + 中性×0.3 - 一般不满×0.3 - 强烈不满×0.4）:")
        print(f"  • 强烈喜爱贡献: {data['score_details']['strong_positive_contrib']}")
        print(f"  • 一般喜爱贡献: {data['score_details']['positive_contrib']}")
        print(f"  • 中性贡献: {data['score_details']['neutral_contrib']}")
        print(f"  • 一般不满贡献: {data['score_details']['negative_contrib']}")
        print(f"  • 强烈不满贡献: {data['score_details']['strong_negative_contrib']}")

        print(f"\n情感分布:")
        sentiment_labels = {
            'strong_positive': '😍 强烈喜爱',
            'positive': '😊 一般喜欢',
            'neutral': '😐 中性',
            'negative': '😕 不满意',
            'strong_negative': '😡 强烈不满'
        }
        for sentiment, count in data['sentiment_dist'].items():
            label = sentiment_labels.get(sentiment, sentiment)
            percentage = (count / data['mention_count']) * 100
            bar = "█" * int(percentage / 5)
            print(f"  {label:<15} {count:>3}条 ({percentage:>5.1f}%) {bar}")

        print(f"\n典型评论:")
        # 正面评论
        positive = [m for m in data['mentions']
                   if m['sentiment'] in ['strong_positive', 'positive']]
        if positive:
            print(f"  ✅ 正面 ({len(positive)}条):")
            for m in positive[:2]:
                prob_info = f" [概率: {m.get('sentiment_probability', 'N/A')}]" if m.get('sentiment_probability') else ""
                print(f"     • [{m['username']}]: {m['content'][:60]}...{prob_info}")

        # 负面评论
        negative = [m for m in data['mentions']
                   if m['sentiment'] in ['strong_negative', 'negative']]
        if negative:
            print(f"  ⚠️  负面 ({len(negative)}条):")
            for m in negative[:2]:
                prob_info = f" [概率: {m.get('sentiment_probability', 'N/A')}]" if m.get('sentiment_probability') else ""
                print(f"     • [{m['username']}]: {m['content'][:60]}...{prob_info}")

def main():
    """主函数"""
    print("\n" + "=" * 80)
    print(" " * 20 + f"游戏聊天数据分析器 v3.0（朴素贝叶斯三分类版）")
    print("=" * 80)

    # 读取数据
    print("\n📁 正在读取数据...")
    try:
        with open('游戏测试1群_脱敏_merged.txt', 'r', encoding='utf-8') as f:
            chat_text = f.read()
    except FileNotFoundError:
        print("❌ 错误：未找到文件「游戏测试1群_脱敏_merged.txt」，请检查文件路径！")
        return

    # 处理数据
    print("⚙️  正在分析...")
    processor = ChatDataProcessor()
    
    # 解析原始对话（用于情感分析和统计）
    original_messages = processor.parse_original_dialogue(chat_text)
    print(f"   ✓ 解析到 {len(original_messages)} 条原始对话消息")

    equipment_data = processor.analyze_equipment_sentiment(original_messages=original_messages)
    print(f"   ✓ 识别到 {len(equipment_data)} 个装备")

    results = processor.calculate_love_score(equipment_data)
    print(f"   ✓ 计算完成")

    # 输出报告
    print_analysis_report(results)

    print("\n" + "=" * 80)
    print("✅ 分析完成！")
    print("=" * 80)
    print("\n💡 提示: 当前使用朴素贝叶斯三分类模型 + 贝叶斯平滑")
    print("   • 情感分析基于原始对话文本，使用训练好的三分类模型（0=消极, 1=中性, 2=积极）")
    print("   • 评分公式: 强烈喜爱×0.4 + 一般喜爱×0.3 + 中性×0.3 - 一般不满×0.3 - 强烈不满×0.4")
    print("   • 贝叶斯平滑: 先验分数=50, 先验样本量=5（小样本向中性值收缩，避免极端分数）")
    print()

if __name__ == "__main__":
    main()