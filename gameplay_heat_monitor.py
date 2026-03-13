"""
玩法热度监测器
功能：识别当前讨论最激烈的玩法模式，分析玩家是在夸赞还是吐槽
"""
from dotenv import load_dotenv
load_dotenv()
import re
import pickle
import jieba
import jieba.analyse
from collections import defaultdict, Counter
from datetime import datetime

# ==================== DeepSeek API关键词提取器 ====================
class DeepSeekKeywordExtractor:
    """使用DeepSeek API从示例中提取玩法关键词"""
    
    def __init__(self, api_key=None, base_url=None):
        self.api_key = api_key
        self.base_url = base_url or "https://api.deepseek.com/v1/chat/completions"
        self.use_deepseek = False
        
        # 尝试导入openai库（DeepSeek兼容OpenAI API）
        try:
            from openai import OpenAI
            if api_key:
                self.client = OpenAI(
                    api_key=api_key,
                    base_url="https://api.deepseek.com"
                )
                self.use_deepseek = True
            else:
                print("   [DEBUG] ⚠️  未提供DeepSeek API Key")
        except ImportError:
            print("   [DEBUG] ⚠️  未安装openai库，无法使用DeepSeek API")
            print("   [DEBUG]    请运行: pip install openai")
    
    def extract_keywords_from_examples(self, event_texts, behavior_texts, sample_count=10):
        """使用DeepSeek API从示例中提取玩法关键词"""
        if not self.use_deepseek:
            return []
        
        # 选择一些代表性示例
        all_examples = []
        if event_texts:
            all_examples.extend(event_texts[:sample_count])
        if behavior_texts:
            all_examples.extend(behavior_texts[:sample_count])
        
        if not all_examples:
            return []
        
        # 构建提示词
        examples_text = "\n".join([f"{i+1}. {example}" for i, example in enumerate(all_examples[:20])])
        
        prompt = f"""你是一个游戏玩法分析专家。请从以下游戏讨论示例中，提取出所有玩法关键词。

玩法关键词应该是：
1. 名词+动词的短语（如：麻将配重、装备配置、投掷伤害）
2. 动词+名词的短语（如：召唤玩法、射击机制、挖矿系统）
3. 核心玩法概念（如：殖装系统、抽卡机制、资源分配）
4. 但是“游戏体验”，“游戏进度”，“游戏机制”，“升级机制”这类词不算玩法模式
注意：文中没有的信息切勿编造！！
示例文本：
{examples_text}

请提取出所有玩法关键词，每行一个，只输出关键词本身，不要编号，不要解释。
输出格式示例：
麻将配重
投掷伤害
召唤玩法
装备配置
殖装系统
抽卡机制
"""

        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "你是一个专业的游戏玩法分析专家，擅长从游戏讨论中提取玩法关键词。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            # 解析返回的关键词
            result_text = response.choices[0].message.content.strip()
            keywords = [line.strip() for line in result_text.split('\n') 
                       if line.strip() and not line.strip().startswith('#')]
            
            return keywords
            
        except Exception as e:
            print(f"   [DEBUG] ❌ DeepSeek API调用失败: {e}")
            import traceback
            traceback.print_exc()
            return []
# ==================== 玩法关键词提取器 ====================
class GameplayKeywordExtractor:
    """从文本中提取玩法关键词（使用TF-IDF提取的关键词列表）"""
    
    def __init__(self, keyword_list=None):
        # 如果提供了关键词列表，使用它；否则使用空列表
        self.gameplay_keywords = keyword_list if keyword_list else []
        
        # 按长度降序排列，优先匹配长关键词
        self.gameplay_keywords.sort(key=len, reverse=True)
    
    def extract_keywords(self, text):
        """从文本中提取玩法关键词"""
        found = []
        text_lower = text.lower()
        
        for keyword in self.gameplay_keywords:
            if keyword in text_lower:
                if keyword not in found:  # 去重
                    found.append(keyword)
        
        return found

# ==================== 情感分析器 ====================
class NaiveBayesSentimentAnalyzer:
    """基于朴素贝叶斯的情感分析器（用于判断夸赞/吐槽）"""
    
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
            print("   [DEBUG] ✅ 已加载朴素贝叶斯情感分析模型")
        except FileNotFoundError:
            print("   [DEBUG] ⚠️  未找到训练好的模型，将使用关键词匹配")
            print("   [DEBUG]    请先运行 train_gameplay_sentiment.py 训练模型")
        except Exception as e:
            print(f"   [DEBUG] ⚠️  加载模型失败: {e}")
        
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
        """分析文本情感倾向"""
        # 优先使用朴素贝叶斯模型
        if self.use_nb and self.nb_model and self.vectorizer:
            try:
                # 分词
                tokenized = " ".join(jieba.cut(text))
                # 向量化
                vec = self.vectorizer.transform([tokenized])
                # 预测
                pred = self.nb_model.predict(vec)[0]
                # 获取概率
                probs = self.nb_model.predict_proba(vec)[0]
                
                # 映射到情感类别
                # 0: complain, 1: neutral, 2: praise
                label_map = {0: 'complain', 1: 'neutral', 2: 'praise'}
                sentiment = label_map[pred]
                confidence = probs[pred]
                
                return sentiment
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

# ==================== 数据解析器 ====================
class TopicParser:
    """解析主题数据"""
    
    def __init__(self, deepseek_api_key=None):
        self.sentiment_analyzer = NaiveBayesSentimentAnalyzer()
        # 优先使用DeepSeek，如果不可用则使用TF-IDF
        self.deepseek_extractor = DeepSeekKeywordExtractor(api_key=deepseek_api_key)
    
    def parse_topics(self, text):
        """解析所有主题"""
        topics = []
        event_texts = []  # 收集所有"What（事件）"文本
        
        print(f"   [DEBUG] 文本总长度: {len(text)} 字符")
        
        # 使用finditer找到所有主题块（包含主题标记）
        topic_pattern = r'【主题 (\d+)】'
        matches = list(re.finditer(topic_pattern, text))
        print(f"   [DEBUG] 找到 {len(matches)} 个主题标记")
        
        if len(matches) == 0:
            print("   [DEBUG] ⚠️  未找到任何主题标记，检查正则表达式")
            # 尝试查找是否有其他格式
            alt_pattern = r'【主题'
            alt_matches = list(re.finditer(alt_pattern, text))
            print(f"   [DEBUG] 找到 {len(alt_matches)} 个包含「【主题」的匹配")
            if alt_matches:
                print(f"   [DEBUG] 第一个匹配位置: {alt_matches[0].start()}, 内容: {text[alt_matches[0].start():alt_matches[0].start()+50]}")
        
        # 第一遍：解析所有主题，收集"What（事件）"和"行为"文本
        behavior_texts = []  # 收集所有"行为"文本
        filtered_count = 0
        for i, match in enumerate(matches):
            topic_id = match.group(1)
            # 获取当前主题块的起始位置
            start_pos = match.start()
            # 获取下一个主题块的起始位置（如果没有下一个，则到文件末尾）
            if i + 1 < len(matches):
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(text)
            
            # 提取当前主题块（包含主题标记）
            block = text[start_pos:end_pos]
            
            if i < 3:  # 只打印前3个主题的调试信息
                print(f"   [DEBUG] 主题 {topic_id}: 块长度={len(block)}, 起始位置={start_pos}")
            
            topic_data = self._parse_single_topic(block, topic_id)
            if topic_data:
                topics.append(topic_data)
                # 收集"What（事件）"文本
                if 'what_event' in topic_data and topic_data['what_event']:
                    event_texts.append(topic_data['what_event'])
                # 收集"行为"文本
                if 'summaries' in topic_data:
                    for summary in topic_data['summaries']:
                        if 'behavior' in summary and summary['behavior']:
                            behavior_texts.append(summary['behavior'])
                if i < 3:
                    print(f"   [DEBUG] 主题 {topic_id}: ✓ 解析成功, 类型={topic_data.get('type', 'N/A')[:30]}")
            else:
                filtered_count += 1
                if i < 3:
                    print(f"   [DEBUG] 主题 {topic_id}: ✗ 被过滤或解析失败")
        
        print(f"   [DEBUG] 成功解析: {len(topics)} 个主题, 被过滤: {filtered_count} 个")
        
        # 从"What（事件）"和"行为"中提取关键词
        print(f"   ✓ 收集到 {len(event_texts)} 条「What（事件）」文本")
        print(f"   ✓ 收集到 {len(behavior_texts)} 条「行为」文本")
        
        if event_texts or behavior_texts:
            keywords = []
            
            # 优先使用DeepSeek API
            if self.deepseek_extractor.use_deepseek:
                print("   🤖 使用DeepSeek API提取玩法关键词...")
                try:
                    keywords = self.deepseek_extractor.extract_keywords_from_examples(
                        event_texts, behavior_texts, sample_count=15
                    )
                    if keywords:
                        print(f"   ✓ DeepSeek提取到 {len(keywords)} 个玩法关键词")
                    else:
                        print("   ⚠️  DeepSeek未提取到关键词，回退到TF-IDF方法")
                except Exception as e:
                    print(f"   [DEBUG] ❌ DeepSeek API调用失败: {e}")


            
            if keywords:
                # 打印所有关键词供人工查看和矫正
                print(f"\n   📝 提取的所有玩法关键词（共{len(keywords)}个）:")
                print("   " + "=" * 76)
                for i, keyword in enumerate(keywords, 1):
                    print(f"   {i:3d}. {keyword}")
                
                # 保存到文件，方便人工编辑
                keywords_file = 'gameplay_keywords.txt'
                with open(keywords_file, 'w', encoding='utf-8') as f:
                    f.write("# 玩法关键词列表（可手动编辑，每行一个关键词）\n")
                    f.write("# 格式：名词+动词 或 动词+名词 的短语，或核心玩法概念\n")
                    f.write("# 删除不需要的关键词，或添加新的关键词\n\n")
                    for keyword in keywords:
                        f.write(f"{keyword}\n")
                print(f"\n   💾 关键词已保存到: {keywords_file}")
                print(f"   💡 提示: 可以编辑此文件，删除不需要的关键词或添加新关键词")
                print(f"   💡 提示: 下次运行时会自动加载此文件（如果存在）")
                
                # 创建关键词提取器
                self.keyword_extractor = GameplayKeywordExtractor(keywords)
            else:
                print("   ⚠️  未提取到任何关键词")
                self.keyword_extractor = GameplayKeywordExtractor([])
        else:
            print("   ⚠️  未找到「What（事件）」或「行为」文本，尝试加载已有关键词文件...")
            # 尝试加载已有关键词文件
            try:
                with open('gameplay_keywords.txt', 'r', encoding='utf-8') as f:
                    keywords = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
                print(f"   ✓ 从文件加载到 {len(keywords)} 个关键词")
                self.keyword_extractor = GameplayKeywordExtractor(keywords)
            except FileNotFoundError:
                print("   ⚠️  未找到关键词文件，使用空关键词列表")
                self.keyword_extractor = GameplayKeywordExtractor([])
        
        return topics
    
    def _parse_single_topic(self, block, topic_id=None):
        """解析单个主题"""
        topic_data = {}
        
        # 使用传入的topic_id，如果没有则尝试从block中提取
        if topic_id:
            topic_data['topic_id'] = topic_id
        else:
            topic_id_match = re.search(r'【主题 (\d+)】', block)
            if topic_id_match:
                topic_data['topic_id'] = topic_id_match.group(1)
        
        # 提取主题名称
        topic_match = re.search(r'主题：(.+)', block)
        if topic_match:
            topic_data['topic'] = topic_match.group(1).strip()
        else:
            # 调试：如果找不到主题名称
            if topic_data.get('topic_id') in ['00001', '00002', '00003']:
                print(f"      [DEBUG] 主题 {topic_data.get('topic_id')}: 未找到主题名称")
                print(f"      [DEBUG] 块前100字符: {block[:100]}")
        
        # 提取类型
        type_match = re.search(r'类型：(.+)', block)
        if type_match:
            topic_data['type'] = type_match.group(1).strip()
        else:
            # 调试：如果找不到类型
            if topic_data.get('topic_id') in ['00001', '00002', '00003']:
                print(f"      [DEBUG] 主题 {topic_data.get('topic_id')}: 未找到类型信息")
        
        # 过滤：只处理"游戏类/玩法数值系统"类型
        topic_type = topic_data.get('type', '')
        if not topic_type.startswith('游戏类/玩法数值系统'):
            if topic_data.get('topic_id') in ['00001', '00002', '00003']:
                print(f"      [DEBUG] 主题 {topic_data.get('topic_id')}: 类型不匹配 (类型={topic_type[:50]})")
            return None
        
        # 提取热度信息（注意：使用中文括号）
        heat_match = re.search(r'热度：（参与(\d+)人，消息(\d+)条，时长(\d+)分钟）', block)
        if heat_match:
            topic_data['participants'] = int(heat_match.group(1))
            topic_data['messages'] = int(heat_match.group(2))
            topic_data['duration'] = int(heat_match.group(3))
            # 计算热度值（参与人数 × 消息数，可根据需求调整公式）
            topic_data['heat_score'] = topic_data['participants'] * topic_data['messages']
        else:
            # 调试：如果找不到热度信息
            if topic_data.get('topic_id') in ['00001', '00002', '00003']:
                print(f"      [DEBUG] 主题 {topic_data.get('topic_id')}: 未找到热度信息")
                # 尝试查找热度相关的文本
                heat_text = re.search(r'热度：.*', block)
                if heat_text:
                    print(f"      [DEBUG] 找到热度文本: {heat_text.group(0)[:100]}")
            return None  # 没有热度信息则跳过
        
        # 提取"What（事件）"文本
        what_event_match = re.search(r'What（事件）：(.+?)(?:\nWhy|$)', block, re.DOTALL)
        if what_event_match:
            topic_data['what_event'] = what_event_match.group(1).strip()
            if topic_data.get('topic_id') in ['00001', '00002', '00003']:
                print(f"      [DEBUG] 主题 {topic_data.get('topic_id')}: 找到What（事件）: {topic_data['what_event'][:50]}...")
        else:
            topic_data['what_event'] = ''
            if topic_data.get('topic_id') in ['00001', '00002', '00003']:
                print(f"      [DEBUG] 主题 {topic_data.get('topic_id')}: 未找到What（事件）")
                # 尝试查找What相关的文本
                what_text = re.search(r'What.*', block)
                if what_text:
                    print(f"      [DEBUG] 找到What相关文本: {what_text.group(0)[:100]}")
        
        # 提取参与者话术总结
        summary_match = re.search(r'【参与者话术总结】\n(.*?)(?:\n【具体对话】|$)', block, re.DOTALL)
        if summary_match:
            summary_text = summary_match.group(1)
            topic_data['summaries'] = self._parse_summaries(summary_text)
        else:
            topic_data['summaries'] = []
        
        return topic_data
    
    def _parse_summaries(self, summary_text):
        """解析参与者话术总结"""
        summaries = []
        
        # 匹配格式：- [用户名]｜用户ID｜情绪:xxx；动机:xxx；行为:xxx
        pattern = r'-\s*\[(.*?)\]｜(.*?)｜情绪:(.*?)[;；].*?行为:(.*?)(?:[;；]|$)'
        matches = re.findall(pattern, summary_text, re.DOTALL)
        
        for username, user_id, emotion, behavior in matches:
            summaries.append({
                'username': username.strip(),
                'user_id': user_id.strip(),
                'emotion': emotion.strip(),
                'behavior': behavior.strip()
            })
        
        return summaries

# ==================== 玩法热度计算器 ====================
class GameplayHeatCalculator:
    """计算玩法关键词的热度"""
    
    def __init__(self, keyword_extractor, sentiment_analyzer):
        self.keyword_extractor = keyword_extractor
        self.sentiment_analyzer = sentiment_analyzer
    
    def calculate_heat(self, topics):
        """计算所有玩法关键词的热度"""
        gameplay_data = defaultdict(lambda: {
            'total_heat': 0,  # 总热度（主题热度 × 出现次数）
            'mention_count': 0,  # 总提及次数
            'topic_count': 0,  # 涉及的主题数
            'topics': [],  # 涉及的主题列表
            'sentiment_dist': Counter(),  # 情感分布
            'users': set(),  # 参与讨论的用户
        })
        
        for topic in topics:
            if not topic.get('summaries'):
                continue
            
            # 提取该主题中所有玩法关键词
            topic_keywords = set()
            topic_sentiments = []
            
            for summary in topic['summaries']:
                behavior = summary['behavior']
                
                # 提取玩法关键词
                keywords = self.keyword_extractor.extract_keywords(behavior)
                topic_keywords.update(keywords)
                
                # 分析情感
                sentiment = self.sentiment_analyzer.analyze_sentiment(behavior)
                topic_sentiments.append(sentiment)
            
            # 计算该主题的情感倾向（多数投票）
            if topic_sentiments:
                topic_sentiment = Counter(topic_sentiments).most_common(1)[0][0]
            else:
                topic_sentiment = 'neutral'
            
            # 为每个关键词分配该主题的热度
            topic_heat = topic['heat_score']
            
            for keyword in topic_keywords:
                data = gameplay_data[keyword]
                
                # 同一主题内的关键词共享热度，但按出现次数加权
                keyword_count = sum(1 for s in topic['summaries'] 
                                  if keyword in s['behavior'].lower())
                
                # 最终热度 = 主题热度 × 该关键词在该主题中的出现次数
                data['total_heat'] += topic_heat * keyword_count
                data['mention_count'] += keyword_count
                data['topic_count'] += 1
                data['topics'].append({
                    'topic_id': topic.get('topic_id'),
                    'topic': topic.get('topic'),
                    'heat_score': topic_heat,
                    'sentiment': topic_sentiment
                })
                data['sentiment_dist'][topic_sentiment] += keyword_count
                
                # 收集用户（从该主题的所有总结中）
                for summary in topic['summaries']:
                    if keyword in summary['behavior'].lower():
                        data['users'].add(summary['username'])
        
        return gameplay_data

# ==================== 报告生成器 ====================
def print_heat_report(gameplay_data):
    """打印玩法热度报告"""
    
    print("\n" + "=" * 80)
    print(" " * 25 + "🎮 玩法热度监测报告")
    print("=" * 80)
    
    # 按总热度降序排序
    sorted_gameplay = sorted(
        gameplay_data.items(),
        key=lambda x: x[1]['total_heat'],
        reverse=True
    )
    
    # 排行榜
    print("\n📊 玩法关键词热度排行榜")
    print("-" * 80)
    print(f"{'排名':<6} {'玩法关键词':<20} {'总热度':<12} {'提及次数':<10} {'主题数':<8} {'情感倾向':<12}")
    print("-" * 80)
    
    for rank, (keyword, data) in enumerate(sorted_gameplay[:20], 1):  # 显示TOP 20
        # 计算主要情感倾向
        sentiment_dist = data['sentiment_dist']
        if sentiment_dist:
            main_sentiment = sentiment_dist.most_common(1)[0][0]
            sentiment_label = {
                'praise': '👍 夸赞',
                'complain': '😤 吐槽',
                'neutral': '😐 中性'
            }.get(main_sentiment, main_sentiment)
        else:
            sentiment_label = '😐 中性'
        
        print(f"{rank:<6} {keyword:<20} {data['total_heat']:>10.0f} {'':<2} "
              f"{data['mention_count']:>8} {'':<2} {data['topic_count']:>6} {'':<2} {sentiment_label:<12}")
    
    # 详细分析（TOP 5）
    print("\n" + "=" * 80)
    print("🔍 TOP 5 玩法关键词详细分析")
    print("=" * 80)
    
    for rank, (keyword, data) in enumerate(sorted_gameplay[:5], 1):
        print(f"\n【{rank}. {keyword}】")
        print("-" * 80)
        
        print(f"核心数据:")
        print(f"  • 总热度: {data['total_heat']:.0f}")
        print(f"  • 提及次数: {data['mention_count']}次")
        print(f"  • 涉及主题: {data['topic_count']}个")
        print(f"  • 参与用户: {len(data['users'])}人")
        
        print(f"\n情感分布:")
        sentiment_labels = {
            'praise': '👍 夸赞',
            'complain': '😤 吐槽',
            'neutral': '😐 中性'
        }
        for sentiment, count in data['sentiment_dist'].items():
            label = sentiment_labels.get(sentiment, sentiment)
            percentage = (count / data['mention_count']) * 100 if data['mention_count'] > 0 else 0
            bar = "█" * int(percentage / 5)
            print(f"  {label:<15} {count:>3}次 ({percentage:>5.1f}%) {bar}")
        
        print(f"\n涉及主题（按热度排序）:")
        sorted_topics = sorted(data['topics'], key=lambda x: x['heat_score'], reverse=True)
        for i, topic_info in enumerate(sorted_topics[:5], 1):  # 显示前5个主题
            sentiment_icon = {
                'praise': '👍',
                'complain': '😤',
                'neutral': '😐'
            }.get(topic_info['sentiment'], '😐')
            print(f"  {i}. [{sentiment_icon}] {topic_info['topic']} (热度: {topic_info['heat_score']})")

# ==================== 主函数 ====================
def main():
    """主函数"""
    import os
    
    print("\n" + "=" * 80)
    print(" " * 20 + "玩法热度监测器 v2.0（DeepSeek版）")
    print("=" * 80)
    
    # 读取DeepSeek API Key（从环境变量或.env文件）
    deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')
    if not deepseek_api_key:
        print("\n💡 提示: 未设置DEEPSEEK_API_KEY")
        print("   可以通过以下方式设置:")
        print("   1. 创建.env文件，添加: DEEPSEEK_API_KEY=your_key")
        print("   2. 设置环境变量:")
        print("      Windows: set DEEPSEEK_API_KEY=your_key")
        print("      Linux/Mac: export DEEPSEEK_API_KEY=your_key")
        print("   如果未设置，将使用TF-IDF方法作为备用方案\n")
    else:
        print(f"\n✅ 已加载DeepSeek API Key（从环境变量或.env文件）\n")
    
    # 读取数据
    print("\n📁 正在读取数据...")
    try:
        with open('游戏测试1群_脱敏_merged.txt', 'r', encoding='utf-8') as f:
            chat_text = f.read()
    except FileNotFoundError:
        print("❌ 错误：未找到文件「游戏测试1群_脱敏_merged.txt」，请检查文件路径！")
        return
    
    # 解析主题（同时提取关键词）
    print("⚙️  正在解析主题并提取关键词...")
    parser = TopicParser(deepseek_api_key=deepseek_api_key)
    topics = parser.parse_topics(chat_text)
    print(f"   ✓ 解析到 {len(topics)} 个「游戏类/玩法数值系统」主题")
    
    # 计算热度
    print("\n⚙️  正在计算玩法热度...")
    calculator = GameplayHeatCalculator(parser.keyword_extractor, parser.sentiment_analyzer)
    gameplay_data = calculator.calculate_heat(topics)
    print(f"   ✓ 识别到 {len(gameplay_data)} 个玩法关键词")
    
    # 输出报告
    print_heat_report(gameplay_data)
    
    print("\n" + "=" * 80)
    print("✅ 分析完成！")
    print("=" * 80)
    print("\n💡 提示:")
    print("   • 热度计算：总热度 = 主题热度（参与人数×消息数）× 关键词在该主题中的出现次数")
    print("   • 同一主题内的玩法关键词共享该主题的基础热度值")
    print("   • 情感倾向基于朴素贝叶斯模型（如已训练）或关键词匹配，判断玩家是在夸赞还是吐槽")
    print()

if __name__ == "__main__":
    main()
