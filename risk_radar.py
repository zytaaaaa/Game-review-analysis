"""
风险预警雷达
功能：自动挖掘潜在的风险点（如：恶性Bug反馈、外挂讨论、严重的数值不平衡抱怨）
方法：关键词捕捉 + 情感分析（中性或负面）+ 提及次数统计
"""

import re
import pickle
import jieba
from collections import defaultdict, Counter
from datetime import datetime

# ==================== 情感分析器（复用） ====================
class NaiveBayesSentimentAnalyzer:
    """基于朴素贝叶斯的情感分析器（复用gameplay_heat_monitor.py中的实现）"""
    
    def __init__(self):
        self.use_nb = False
        self.nb_model = None
        self.vectorizer = None
        
        # 尝试加载训练好的模型
        try:
            with open('gameplay_sentiment_model.pkl', 'rb') as f:
                self.nb_model = pickle.load(f)
            with open('gameplay_sentiment_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            self.use_nb = True
            print("   ✓ 已加载朴素贝叶斯情感分析模型")
        except FileNotFoundError:
            print("   ⚠️  未找到训练好的模型，将使用关键词匹配")
            print("   ⚠️    请先运行 train_gameplay_sentiment.py 训练模型")
        except Exception as e:
            print(f"   ⚠️  加载模型失败: {e}")
        
        # 关键词匹配作为备用方案
        self.positive_keywords = [
            '强', '好用', '爽', '厉害', '推荐', '不错', '可以',
            '满意', '喜欢', '赞', '牛逼', '完美', '无敌'
        ]
        self.negative_keywords = [
            '垃圾', '坑', '废物', '弱', '差', '没用', '失望',
            '不行', '难用', '不好', '不推荐', '无语', 'bug',
            '卡顿', '崩溃', '劝退', '困扰', '不解'
        ]
    
    def analyze_sentiment(self, text):
        """分析文本情感倾向，返回 'praise', 'neutral', 或 'complain'"""
        # 优先使用朴素贝叶斯模型
        if self.use_nb and self.nb_model and self.vectorizer:
            try:
                # 分词
                tokenized = " ".join(jieba.cut(text))
                # 向量化
                vec = self.vectorizer.transform([tokenized])
                # 预测
                pred = self.nb_model.predict(vec)[0]
                
                # 映射到情感类别
                # 注意：根据train_gameplay_sentiment.py，标签是 0: complain, 1: neutral, 2: praise
                # 但train_gameplay_sentiment_keyword.py是二分类（0: complain, 1: praise）
                # 需要兼容两种情况
                if hasattr(self.nb_model, 'classes_'):
                    classes = self.nb_model.classes_
                    if len(classes) == 3:
                        # 三分类模型：0=complain, 1=neutral, 2=praise
                        label_map = {0: 'complain', 1: 'neutral', 2: 'praise'}
                    elif len(classes) == 2:
                        # 二分类模型：0=complain, 1=praise（没有neutral，需要根据概率判断）
                        # 获取预测概率
                        probs = self.nb_model.predict_proba(vec)[0]
                        # 如果complain概率较高（>0.6），认为是complain；否则认为是praise
                        if probs[0] > 0.6:
                            return 'complain'
                        else:
                            return 'praise'
                    else:
                        # 其他情况，默认映射
                        label_map = {0: 'complain', 1: 'neutral', 2: 'praise'}
                else:
                    # 默认三分类
                    label_map = {0: 'complain', 1: 'neutral', 2: 'praise'}
                
                if 'label_map' in locals():
                    sentiment = label_map.get(pred, 'neutral')
                    return sentiment
                else:
                    return 'neutral'
            except Exception as e:
                print(f"   [DEBUG] 朴素贝叶斯预测失败: {e}，回退到关键词匹配")
        
        # 回退到关键词匹配
        text_lower = text.lower()
        positive_count = sum(1 for kw in self.positive_keywords if kw in text_lower)
        negative_count = sum(1 for kw in self.negative_keywords if kw in text_lower)
        
        if positive_count > negative_count:
            return 'praise'  # 夸赞
        elif negative_count > positive_count:
            return 'complain'  # 吐槽
        else:
            return 'neutral'  # 中性

# ==================== 风险关键词定义 ====================
class RiskKeywordExtractor:
    """风险关键词提取器"""
    
    def __init__(self):
        # 恶性Bug相关关键词
        self.bug_keywords = [
            'bug', '错误', '崩溃', '闪退', '卡死', '卡顿', '掉线', '断线',
            '无法', '不能', '失效', '不生效', '无效', '没用', '失灵',
            '报错', '异常', '故障', '死机', '黑屏', '白屏',
            '卡住', '不动', '无响应', '响应慢', '延迟', '太卡', '慢',
            '打不开', '进不去', '出不来', '退不出', '关不掉'
        ]
        
        # 外挂相关关键词
        self.cheat_keywords = [
            '外挂', '开挂', '脚本', '辅助', '自动', '刷分', '刷钱',
            '修改器', '修改', '破解', '破解版', '无敌', '秒杀',
            '变速', '倍速', '开挂', '用挂', '挂逼',"挂"
            '作弊', '作弊器', '第三方', '工具', '插件', '注入'
        ]
        
        # 数值不平衡相关关键词
        self.balance_keywords = [
            '不平衡', '不平衡', '太强', '太弱', '过强', '过弱', '超模',
            '超强', '超弱', '离谱', '夸张', '变态', '逆天', '无敌',
            '碾压', '秒杀', '一刀', '一刀秒', '秒', '秒掉', '秒杀',
            '伤害低', '攻击', '防御', '护甲',
            '暴击', '暴击率', '暴击伤害', '概率低', '掉率', '爆率',
            '太容易', '太难', '过难', '过易', '困难',
            '不公平', '不公平', '差距', '差距大', '差距太大'
        ]
    
    def extract_risk_keywords(self, text):
        """从文本中提取风险关键词，返回风险类型和匹配的关键词列表"""
        text_lower = text.lower()
        risks = []
        
        # 检查Bug关键词
        bug_matches = [kw for kw in self.bug_keywords if kw in text_lower]
        if bug_matches:
            risks.append({
                'type': 'bug',
                'keywords': bug_matches,
                'risk_name': '恶性Bug反馈'
            })
        
        # 检查外挂关键词
        cheat_matches = [kw for kw in self.cheat_keywords if kw in text_lower]
        if cheat_matches:
            risks.append({
                'type': 'cheat',
                'keywords': cheat_matches,
                'risk_name': '外挂讨论'
            })
        
        # 检查数值不平衡关键词
        balance_matches = [kw for kw in self.balance_keywords if kw in text_lower]
        if balance_matches:
            risks.append({
                'type': 'balance',
                'keywords': balance_matches,
                'risk_name': '数值不平衡抱怨'
            })
        
        return risks

# ==================== 数据解析器 ====================
class RiskDataParser:
    """解析聊天数据用于风险分析"""
    
    def __init__(self):
        self.sentiment_analyzer = NaiveBayesSentimentAnalyzer()
        self.risk_extractor = RiskKeywordExtractor()
    
    def parse_chat_log(self, text):
        """
        解析【参与者话术总结】板块
        格式示例：- [用户名]｜用户ID｜情绪:xxx；动机:xxx；行为:yyy
        """
        messages = []
        
        # 提取所有包含"行为:"的总结行
        pattern = r'-\s*\[(.*?)\]｜(.*?)｜情绪:(.*?)[;；].*?行为:(.*?)(?:[;；]|$)'
        matches = re.findall(pattern, text, re.DOTALL)
        
        for username, user_id, emotion_raw, behavior_desc in matches:
            messages.append({
                'username': username.strip(),
                'user_id': user_id.strip(),
                'emotion_raw': emotion_raw.strip(),
                'content': behavior_desc.strip(),
                'timestamp': 'N/A'
            })
        
        print(f"   ✓ 已提取 {len(messages)} 条行为总结用于风险分析")
        #print(messages)
        return messages

# ==================== 风险识别器 ====================
class RiskDetector:
    """风险识别器：关键词匹配 + 情感分析 + 提及次数统计"""
    
    def __init__(self, sentiment_analyzer, risk_extractor):
        self.sentiment_analyzer = sentiment_analyzer
        self.risk_extractor = risk_extractor
        
        # 风险阈值配置
        self.min_mention_count = 3  # 最少提及次数才认为是风险
        self.risk_sentiments = ['neutral', 'complain']  # 风险情感：中性或负面
    
    def detect_risks(self, messages):
        """检测所有风险点"""
        risk_data = defaultdict(lambda: {
            'type': '',  # bug, cheat, balance
            'risk_name': '',  # 风险名称
            'mentions': [],  # 所有提及记录
            'mention_count': 0,  # 提及次数
            'user_count': 0,  # 涉及用户数
            'sentiment_dist': Counter(),  # 情感分布
            'users': set(),  # 涉及的用户
            'keywords': set(),  # 匹配的关键词
        })
        
        for msg in messages:
            content = msg['content']
            
            # 1. 提取风险关键词
            risks = self.risk_extractor.extract_risk_keywords(content)
            
            if not risks:
                continue
            
            # 2. 情感分析
            sentiment = self.sentiment_analyzer.analyze_sentiment(content)
            
            # 3. 只关注中性或负面的情感
            if sentiment not in self.risk_sentiments:
                continue
            
            # 4. 记录每个风险类型
            for risk_info in risks:
                risk_type = risk_info['type']
                risk_name = risk_info['risk_name']
                keywords = risk_info['keywords']
                
                # 使用风险类型作为key
                data = risk_data[risk_type]
                data['type'] = risk_type
                data['risk_name'] = risk_name
                
                # 记录提及
                data['mentions'].append({
                    'content': content,
                    'username': msg['username'],
                    'user_id': msg['user_id'],
                    'sentiment': sentiment,
                    'keywords': keywords,
                    'emotion_raw': msg['emotion_raw']
                })
                
                data['mention_count'] += 1
                data['users'].add(msg['username'])
                data['sentiment_dist'][sentiment] += 1
                data['keywords'].update(keywords)
        
        # 5. 过滤：只保留提及次数达到阈值的风险
        filtered_risks = {}
        for risk_type, data in risk_data.items():
            if data['mention_count'] >= self.min_mention_count:
                data['user_count'] = len(data['users'])
                data['keywords'] = sorted(list(data['keywords']))
                filtered_risks[risk_type] = data
        
        return filtered_risks

# ==================== 风险报告生成器 ====================
def print_risk_report(risks):
    """打印风险预警报告"""
    
    print("\n" + "=" * 80)
    print(" " * 25 + "⚠️  风险预警雷达报告")
    print("=" * 80)
    
    if not risks:
        print("\n✅ 未检测到风险点")
        print(f"   • 已检查所有消息，未发现满足条件的风险（关键词匹配 + 中性/负面情感 + 提及次数≥{3}）")
        return
    
    # 按提及次数降序排序
    sorted_risks = sorted(
        risks.items(),
        key=lambda x: x[1]['mention_count'],
        reverse=True
    )
    
    # 风险概览
    print("\n📊 风险概览")
    print("-" * 80)
    print(f"{'风险类型':<20} {'风险名称':<20} {'提及次数':<12} {'涉及用户':<10} {'风险等级':<10}")
    print("-" * 80)
    
    for risk_type, data in sorted_risks:
        # 计算风险等级
        mention_count = data['mention_count']
        if mention_count >= 10:
            risk_level = "🔴 高危"
        elif mention_count >= 5:
            risk_level = "🟡 中危"
        else:
            risk_level = "🟢 低危"
        
        print(f"{risk_type:<20} {data['risk_name']:<20} {mention_count:>8}次 {'':<2} "
              f"{data['user_count']:>6}人 {'':<2} {risk_level:<10}")
    
    # 详细分析
    print("\n" + "=" * 80)
    print("🔍 风险详细分析")
    print("=" * 80)
    
    for risk_type, data in sorted_risks:
        print(f"\n【{data['risk_name']}】")
        print("-" * 80)
        
        # 风险等级
        mention_count = data['mention_count']
        if mention_count >= 10:
            risk_level = "🔴 高危"
            level_desc = "需要立即关注和处理"
        elif mention_count >= 5:
            risk_level = "🟡 中危"
            level_desc = "需要关注和评估"
        else:
            risk_level = "🟢 低危"
            level_desc = "建议持续观察"
        
        print(f"风险等级: {risk_level} - {level_desc}")
        
        print(f"\n核心数据:")
        print(f"  • 提及次数: {mention_count}次")
        print(f"  • 涉及用户: {data['user_count']}人")
        print(f"  • 匹配关键词: {', '.join(data['keywords'][:10])}" + 
              (f" (共{len(data['keywords'])}个)" if len(data['keywords']) > 10 else ""))
        
        print(f"\n情感分布:")
        sentiment_labels = {
            'praise': '👍 夸赞',
            'neutral': '😐 中性',
            'complain': '😤 吐槽'
        }
        for sentiment, count in data['sentiment_dist'].items():
            label = sentiment_labels.get(sentiment, sentiment)
            percentage = (count / mention_count) * 100 if mention_count > 0 else 0
            bar = "█" * int(percentage / 5)
            print(f"  {label:<15} {count:>3}次 ({percentage:>5.1f}%) {bar}")
        
        print(f"\n典型反馈（前5条）:")
        for i, mention in enumerate(data['mentions'][:5], 1):
            sentiment_icon = {
                'praise': '👍',
                'neutral': '😐',
                'complain': '😤'
            }.get(mention['sentiment'], '😐')
            keywords_str = ', '.join(mention['keywords'][:3])
            if len(mention['keywords']) > 3:
                keywords_str += f" (+{len(mention['keywords'])-3}个)"
            print(f"  {i}. [{sentiment_icon}] [{mention['username']}]: {mention['content'][:60]}...")
            print(f"     关键词: {keywords_str}")

# ==================== 主函数 ====================
def main():
    """主函数"""
    print("\n" + "=" * 80)
    print(" " * 20 + "风险预警雷达 v1.0")
    print("=" * 80)
    
    # 读取数据
    print("\n📁 正在读取数据...")
    try:
        with open('游戏测试1群_脱敏_merged.txt', 'r', encoding='utf-8') as f:
            chat_text = f.read()
    except FileNotFoundError:
        print("❌ 错误：未找到文件「游戏测试1群_脱敏_merged.txt」，请检查文件路径！")
        return
    
    # 解析数据
    print("\n⚙️  正在解析数据...")
    parser = RiskDataParser()
    messages = parser.parse_chat_log(chat_text)
    
    # 检测风险
    print("\n⚙️  正在检测风险...")
    detector = RiskDetector(parser.sentiment_analyzer, parser.risk_extractor)
    risks = detector.detect_risks(messages)
    print(f"   ✓ 检测到 {len(risks)} 类风险")
    
    # 输出报告
    print_risk_report(risks)
    
    print("\n" + "=" * 80)
    print("✅ 风险分析完成！")
    print("=" * 80)
    print("\n💡 提示:")
    print("   • 风险识别逻辑：关键词匹配 + 情感分析（中性或负面）+ 提及次数≥3")
    print("   • 风险类型：恶性Bug反馈、外挂讨论、数值不平衡抱怨")
    print("   • 风险等级：高危(≥10次) / 中危(≥5次) / 低危(≥3次)")
    print()

if __name__ == "__main__":
    main()
