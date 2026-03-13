"""
玩家洞察分析应用
整合三个核心功能模块，提供交互界面和自然语言查询
"""

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict, Counter
import re
import os

# 导入三个核心模块
from analyzer_core import ChatDataProcessor, print_analysis_report
from gameplay_heat_monitor import TopicParser, GameplayHeatCalculator
from risk_radar import RiskDataParser, RiskDetector, print_risk_report

# 读取DeepSeek API Key（从环境变量或.env文件）
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY')

# 配置页面
st.set_page_config(
    page_title="玩家洞察分析系统",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 缓存数据加载
@st.cache_data
def load_chat_data(file_path='游戏测试1群_脱敏_merged.txt'):
    """加载聊天数据"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        st.error(f"❌ 未找到文件：{file_path}")
        return None

# 自然语言问题解析器
class QuestionParser:
    """解析自然语言问题，识别用户意图"""
    
    def __init__(self):
        # 问题模式匹配
        self.patterns = {
            'equipment_sentiment': [
                r'装备.*?喜爱|喜爱.*?装备|装备.*?评价|评价.*?装备',
                r'哪个装备.*?好|什么装备.*?强|装备.*?推荐',
                r'装备.*?排名|装备.*?排行|装备.*?评分',
                r'(\w+).*?装备.*?怎么样|装备.*?(\w+).*?如何',
            ],
            'equipment_detail': [
                r'(\w+).*?详细|(\w+).*?分析|(\w+).*?数据',
                r'装备.*?(\w+).*?反馈|(\w+).*?玩家.*?说',
            ],
            'gameplay_heat': [
                r'玩法.*?热度|热度.*?玩法|讨论.*?激烈|最热.*?玩法',
                r'玩家.*?讨论.*?什么|什么.*?玩法.*?火|玩法.*?排名',
            ],
            'risk_detection': [
                r'风险|问题|bug|外挂|不平衡|抱怨',
                r'有什么.*?问题|哪些.*?风险|需要.*?关注',
            ],
            'sentiment_analysis': [
                r'情感|情绪|态度|反馈|评价|看法',
                r'玩家.*?喜欢|玩家.*?不满|玩家.*?吐槽',
            ]
        }
    
    def parse_question(self, question):
        """解析问题，返回意图和参数"""
        question_lower = question.lower()
        
        # 提取装备名称
        equipment_keywords = [
            '面包', '爆米花', '喷气背包', '大蓝闪蝶', '面包炉', '两个球',
            '扑克牌', '棒棒糖', '小黄鸭', '稻草人', '斐济杯', '驾驶员',
            '秃鹫', '火锅', '浴桶', '肥皂', '水壶', '瓜', '马', '猫咪',
            '蜜蜂', '仙人掌', '背包', '磨盘'
        ]
        
        mentioned_equipment = None
        for eq in equipment_keywords:
            if eq in question:
                mentioned_equipment = eq
                break
        
        # 匹配意图
        intent = None
        for intent_name, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, question_lower):
                    intent = intent_name
                    break
            if intent:
                break
        
        # 默认意图
        if not intent:
            if mentioned_equipment:
                intent = 'equipment_detail'
            elif any(kw in question_lower for kw in ['风险', '问题', 'bug']):
                intent = 'risk_detection'
            elif any(kw in question_lower for kw in ['热度', '讨论', '玩法']):
                intent = 'gameplay_heat'
            else:
                intent = 'equipment_sentiment'
        
        return {
            'intent': intent,
            'equipment': mentioned_equipment,
            'original_question': question
        }

# 初始化会话状态
if 'chat_data' not in st.session_state:
    st.session_state.chat_data = None
if 'equipment_results' not in st.session_state:
    st.session_state.equipment_results = None
if 'gameplay_data' not in st.session_state:
    st.session_state.gameplay_data = None
if 'risk_data' not in st.session_state:
    st.session_state.risk_data = None

# 主界面
st.title("🎮 玩家洞察分析系统")
st.markdown("---")

# 侧边栏
with st.sidebar:
    st.header("📋 功能导航")
    page = st.radio(
        "选择功能模块",
        ["🤖 智能问答", "📊 装备分析", "🔥 玩法热度", "⚠️ 风险预警", "📈 数据概览"],
        index=0
    )
    
    st.markdown("---")
    st.header("⚙️ 设置")
    
    # 数据文件选择
    data_file = st.text_input(
        "数据文件路径",
        value="游戏测试1群_脱敏_merged.txt",
        help="输入聊天数据文件的路径"
    )
    
    if st.button("🔄 重新加载数据"):
        st.session_state.chat_data = None
        st.session_state.equipment_results = None
        st.session_state.gameplay_data = None
        st.session_state.risk_data = None
        st.rerun()

# 加载数据
if st.session_state.chat_data is None:
    with st.spinner("正在加载数据..."):
        st.session_state.chat_data = load_chat_data(data_file)
        if st.session_state.chat_data is None:
            st.stop()

# ==================== 智能问答页面 ====================
if page == "🤖 智能问答":
    st.header("🤖 智能问答助手")
    st.markdown("💡 用自然语言提问，快速获取玩家洞察")
    
    # 示例问题
    st.markdown("**💬 示例问题：**")
    example_questions = [
        "哪些装备最受玩家喜爱？",
        "面包这个装备怎么样？",
        "玩家讨论最热的玩法是什么？",
        "有什么风险需要关注？",
        "玩家对爆米花的反馈如何？"
    ]
    
    cols = st.columns(3)
    for i, q in enumerate(example_questions):
        if cols[i % 3].button(q, key=f"example_{i}", use_container_width=True):
            st.session_state.current_question = q
    
    # 问题输入
    question = st.text_input(
        "输入您的问题：",
        value=st.session_state.get('current_question', ''),
        placeholder="例如：哪些装备最受玩家喜爱？"
    )
    
    if st.button("🔍 查询", type="primary") or question:
        if not question:
            st.warning("请输入问题")
        else:
            parser = QuestionParser()
            parsed = parser.parse_question(question)
            
            st.markdown("---")
            st.markdown(f"**理解的问题：** {parsed['original_question']}")
            st.markdown(f"**识别意图：** {parsed['intent']}")
            if parsed['equipment']:
                st.markdown(f"**提及装备：** {parsed['equipment']}")
            
            st.markdown("---")
            
            # 根据意图执行相应分析
            if parsed['intent'] == 'equipment_sentiment' or parsed['intent'] == 'equipment_detail':
                # 装备分析
                if st.session_state.equipment_results is None:
                    with st.spinner("正在分析装备数据..."):
                        processor = ChatDataProcessor()
                        messages = processor.parse_chat_log(st.session_state.chat_data)
                        original_messages = processor.parse_original_dialogue(st.session_state.chat_data)
                        equipment_data = processor.analyze_equipment_sentiment(messages, original_messages)
                        st.session_state.equipment_results = processor.calculate_love_score(equipment_data)
                
                results = st.session_state.equipment_results
                
                if parsed['equipment']:
                    # 特定装备详情
                    if parsed['equipment'] in results:
                        eq_data = results[parsed['equipment']]
                        st.subheader(f"📦 {parsed['equipment']} 详细分析")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("喜爱度", f"{eq_data['love_score']}/100")
                        col2.metric("提及次数", eq_data['mention_count'])
                        col3.metric("参与用户", eq_data['user_count'])
                        col4.metric("平均情感分", f"{eq_data['avg_score']:.2f}")
                        
                        # 情感分布图表
                        sentiment_dist = eq_data['sentiment_dist']
                        if sentiment_dist:
                            fig = px.pie(
                                values=list(sentiment_dist.values()),
                                names=[{'strong_positive': '强烈喜爱', 'positive': '一般喜欢', 
                                       'neutral': '中性', 'negative': '不满意', 
                                       'strong_negative': '强烈不满'}.get(k, k) 
                                      for k in sentiment_dist.keys()],
                                title="情感分布"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # 典型评论
                        st.markdown("**典型评论：**")
                        for mention in eq_data['mentions'][:5]:
                            sentiment_icon = {
                                'strong_positive': '😍', 'positive': '😊', 'neutral': '😐',
                                'negative': '😕', 'strong_negative': '😡'
                            }.get(mention['sentiment'], '😐')
                            st.markdown(f"{sentiment_icon} **{mention['username']}**: {mention['content']}")
                    else:
                        st.warning(f"未找到装备：{parsed['equipment']}")
                else:
                    # 装备排行榜
                    st.subheader("📊 装备喜爱度排行榜")
                    sorted_equipment = sorted(
                        results.items(),
                        key=lambda x: x[1]['love_score'],
                        reverse=True
                    )
                    
                    df = pd.DataFrame([
                        {
                            '装备名称': name,
                            '喜爱度': data['love_score'],
                            '提及次数': data['mention_count'],
                            '参与用户': data['user_count']
                        }
                        for name, data in sorted_equipment
                    ])
                    
                    st.dataframe(df, use_container_width=True)
                    
                    # 可视化
                    fig = px.bar(
                        df.head(10),
                        x='装备名称',
                        y='喜爱度',
                        title="TOP 10 装备喜爱度",
                        color='喜爱度',
                        color_continuous_scale='RdYlGn'
                    )
                    fig.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig, use_container_width=True)
            
            elif parsed['intent'] == 'gameplay_heat':
                # 玩法热度
                if st.session_state.gameplay_data is None:
                    with st.spinner("正在分析玩法热度..."):
                        topic_parser = TopicParser(deepseek_api_key=DEEPSEEK_API_KEY)
                        topics = topic_parser.parse_topics(st.session_state.chat_data)
                        calculator = GameplayHeatCalculator(
                            topic_parser.keyword_extractor,
                            topic_parser.sentiment_analyzer
                        )
                        st.session_state.gameplay_data = calculator.calculate_heat(topics)
                
                gameplay_data = st.session_state.gameplay_data
                sorted_gameplay = sorted(
                    gameplay_data.items(),
                    key=lambda x: x[1]['total_heat'],
                    reverse=True
                )
                
                st.subheader("🔥 玩法关键词热度排行榜")
                
                df = pd.DataFrame([
                    {
                        '玩法关键词': keyword,
                        '总热度': data['total_heat'],
                        '提及次数': data['mention_count'],
                        '涉及主题': data['topic_count'],
                        '参与用户': len(data['users'])
                    }
                    for keyword, data in sorted_gameplay[:20]
                ])
                
                st.dataframe(df, use_container_width=True)
                
                # 可视化
                fig = px.bar(
                    df.head(10),
                    x='玩法关键词',
                    y='总热度',
                    title="TOP 10 玩法热度",
                    color='总热度',
                    color_continuous_scale='YlOrRd'
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
            
            elif parsed['intent'] == 'risk_detection':
                # 风险预警
                if st.session_state.risk_data is None:
                    with st.spinner("正在检测风险..."):
                        parser = RiskDataParser()
                        messages = parser.parse_chat_log(st.session_state.chat_data)
                        detector = RiskDetector(parser.sentiment_analyzer, parser.risk_extractor)
                        st.session_state.risk_data = detector.detect_risks(messages)
                
                risks = st.session_state.risk_data
                
                if risks:
                    st.subheader("⚠️ 风险预警")
                    
                    for risk_type, data in sorted(
                        risks.items(),
                        key=lambda x: x[1]['mention_count'],
                        reverse=True
                    ):
                        with st.expander(f"🔴 {data['risk_name']} (提及{data['mention_count']}次)"):
                            col1, col2 = st.columns(2)
                            col1.metric("提及次数", data['mention_count'])
                            col2.metric("涉及用户", data['user_count'])
                            
                            st.markdown("**匹配关键词：** " + ", ".join(data['keywords'][:10]))
                            
                            st.markdown("**典型反馈：**")
                            for mention in data['mentions'][:5]:
                                sentiment_icon = {
                                    'complain': '😤', 'neutral': '😐', 'praise': '👍'
                                }.get(mention['sentiment'], '😐')
                                st.markdown(f"{sentiment_icon} **{mention['username']}**: {mention['content']}")
                else:
                    st.success("✅ 未检测到风险点")

# ==================== 装备分析页面 ====================
elif page == "📊 装备分析":
    st.header("📊 装备喜爱度分析")
    
    if st.session_state.equipment_results is None:
        with st.spinner("正在分析装备数据..."):
            processor = ChatDataProcessor()
            messages = processor.parse_chat_log(st.session_state.chat_data)
            original_messages = processor.parse_original_dialogue(st.session_state.chat_data)
            equipment_data = processor.analyze_equipment_sentiment(messages, original_messages)
            st.session_state.equipment_results = processor.calculate_love_score(equipment_data)
    
    results = st.session_state.equipment_results
    
    # 筛选选项
    col1, col2 = st.columns(2)
    min_mentions = col1.slider("最少提及次数", 1, 20, 1)
    sort_by = col2.selectbox("排序方式", ["喜爱度", "提及次数", "参与用户"])
    
    # 筛选和排序
    filtered_results = {
        k: v for k, v in results.items()
        if v['mention_count'] >= min_mentions
    }
    
    sort_key = {
        "喜爱度": lambda x: x[1]['love_score'],
        "提及次数": lambda x: x[1]['mention_count'],
        "参与用户": lambda x: x[1]['user_count']
    }[sort_by]
    
    sorted_equipment = sorted(filtered_results.items(), key=sort_key, reverse=True)
    
    # 数据表格
    df = pd.DataFrame([
        {
            '装备名称': name,
            '喜爱度': data['love_score'],
            '提及次数': data['mention_count'],
            '参与用户': data['user_count'],
            '平均情感分': data['avg_score']
        }
        for name, data in sorted_equipment
    ])
    
    st.dataframe(df, use_container_width=True, height=400)
    
    # 可视化
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            df.head(15),
            x='装备名称',
            y='喜爱度',
            title="装备喜爱度排名",
            color='喜爱度',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_tickangle=-45, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.scatter(
            df,
            x='提及次数',
            y='喜爱度',
            size='参与用户',
            hover_name='装备名称',
            title="喜爱度 vs 提及次数",
            color='喜爱度',
            color_continuous_scale='RdYlGn'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # 装备详情选择
    st.markdown("---")
    selected_equipment = st.selectbox("选择装备查看详情", [""] + [name for name, _ in sorted_equipment])
    
    if selected_equipment:
        eq_data = results[selected_equipment]
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("喜爱度", f"{eq_data['love_score']}/100")
        col2.metric("提及次数", eq_data['mention_count'])
        col3.metric("参与用户", eq_data['user_count'])
        col4.metric("平均情感分", f"{eq_data['avg_score']:.2f}")
        
        # 情感分布
        sentiment_dist = eq_data['sentiment_dist']
        if sentiment_dist:
            fig = px.pie(
                values=list(sentiment_dist.values()),
                names=[{'strong_positive': '强烈喜爱', 'positive': '一般喜欢', 
                       'neutral': '中性', 'negative': '不满意', 
                       'strong_negative': '强烈不满'}.get(k, k) 
                      for k in sentiment_dist.keys()],
                title=f"{selected_equipment} 情感分布"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # 典型评论
        st.markdown("**典型评论：**")
        for mention in eq_data['mentions'][:10]:
            sentiment_icon = {
                'strong_positive': '😍', 'positive': '😊', 'neutral': '😐',
                'negative': '😕', 'strong_negative': '😡'
            }.get(mention['sentiment'], '😐')
            st.markdown(f"{sentiment_icon} **{mention['username']}**: {mention['content']}")

# ==================== 玩法热度页面 ====================
elif page == "🔥 玩法热度":
    st.header("🔥 玩法热度监测")
    
    if st.session_state.gameplay_data is None:
        with st.spinner("正在分析玩法热度..."):
            topic_parser = TopicParser(deepseek_api_key=DEEPSEEK_API_KEY)
            topics = topic_parser.parse_topics(st.session_state.chat_data)
            calculator = GameplayHeatCalculator(
                topic_parser.keyword_extractor,
                topic_parser.sentiment_analyzer
            )
            st.session_state.gameplay_data = calculator.calculate_heat(topics)
    
    gameplay_data = st.session_state.gameplay_data
    sorted_gameplay = sorted(
        gameplay_data.items(),
        key=lambda x: x[1]['total_heat'],
        reverse=True
    )
    
    # 数据表格
    df = pd.DataFrame([
        {
            '玩法关键词': keyword,
            '总热度': data['total_heat'],
            '提及次数': data['mention_count'],
            '涉及主题': data['topic_count'],
            '参与用户': len(data['users']),
            '主要情感': Counter(data['sentiment_dist']).most_common(1)[0][0] if data['sentiment_dist'] else 'neutral'
        }
        for keyword, data in sorted_gameplay[:30]
    ])
    
    st.dataframe(df, use_container_width=True, height=400)
    
    # 可视化
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            df.head(15),
            x='玩法关键词',
            y='总热度',
            title="玩法热度排名",
            color='总热度',
            color_continuous_scale='YlOrRd'
        )
        fig.update_layout(xaxis_tickangle=-45, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        sentiment_counts = df['主要情感'].value_counts()
        fig = px.pie(
            values=sentiment_counts.values,
            names=[{'praise': '夸赞', 'complain': '吐槽', 'neutral': '中性'}.get(k, k) 
                  for k in sentiment_counts.index],
            title="玩法情感分布"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # 玩法详情
    st.markdown("---")
    selected_keyword = st.selectbox("选择玩法关键词查看详情", [""] + [k for k, _ in sorted_gameplay[:20]])
    
    if selected_keyword:
        data = gameplay_data[selected_keyword]
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("总热度", f"{data['total_heat']:.0f}")
        col2.metric("提及次数", data['mention_count'])
        col3.metric("涉及主题", data['topic_count'])
        col4.metric("参与用户", len(data['users']))
        
        # 情感分布
        sentiment_dist = data['sentiment_dist']
        if sentiment_dist:
            fig = px.pie(
                values=list(sentiment_dist.values()),
                names=[{'praise': '夸赞', 'complain': '吐槽', 'neutral': '中性'}.get(k, k) 
                      for k in sentiment_dist.keys()],
                title=f"{selected_keyword} 情感分布"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # 涉及主题
        st.markdown("**涉及主题：**")
        for topic_info in sorted(data['topics'], key=lambda x: x['heat_score'], reverse=True)[:5]:
            sentiment_icon = {
                'praise': '👍', 'complain': '😤', 'neutral': '😐'
            }.get(topic_info['sentiment'], '😐')
            st.markdown(f"{sentiment_icon} **{topic_info['topic']}** (热度: {topic_info['heat_score']})")

# ==================== 风险预警页面 ====================
elif page == "⚠️ 风险预警":
    st.header("⚠️ 风险预警雷达")
    
    if st.session_state.risk_data is None:
        with st.spinner("正在检测风险..."):
            parser = RiskDataParser()
            messages = parser.parse_chat_log(st.session_state.chat_data)
            detector = RiskDetector(parser.sentiment_analyzer, parser.risk_extractor)
            st.session_state.risk_data = detector.detect_risks(messages)
    
    risks = st.session_state.risk_data
    
    if not risks:
        st.success("✅ 未检测到风险点")
        st.info("已检查所有消息，未发现满足条件的风险（关键词匹配 + 中性/负面情感 + 提及次数≥2）")
    else:
        # 风险概览
        risk_list = []
        for risk_type, data in risks.items():
            mention_count = data['mention_count']
            if mention_count >= 10:
                risk_level = "🔴 高危"
            elif mention_count >= 5:
                risk_level = "🟡 中危"
            else:
                risk_level = "🟢 低危"
            
            risk_list.append({
                '风险类型': data['risk_name'],
                '提及次数': mention_count,
                '涉及用户': data['user_count'],
                '风险等级': risk_level
            })
        
        df = pd.DataFrame(risk_list)
        st.dataframe(df, use_container_width=True)
        
        # 风险详情
        st.markdown("---")
        for risk_type, data in sorted(
            risks.items(),
            key=lambda x: x[1]['mention_count'],
            reverse=True
        ):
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
            
            with st.expander(f"{risk_level} {data['risk_name']} ({mention_count}次提及)"):
                st.markdown(f"**风险等级：** {risk_level} - {level_desc}")
                
                col1, col2 = st.columns(2)
                col1.metric("提及次数", mention_count)
                col2.metric("涉及用户", data['user_count'])
                
                st.markdown("**匹配关键词：** " + ", ".join(data['keywords'][:15]))
                
                # 情感分布
                sentiment_dist = data['sentiment_dist']
                if sentiment_dist:
                    fig = px.pie(
                        values=list(sentiment_dist.values()),
                        names=[{'complain': '吐槽', 'neutral': '中性', 'praise': '夸赞'}.get(k, k) 
                              for k in sentiment_dist.keys()],
                        title="情感分布"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("**典型反馈：**")
                for i, mention in enumerate(data['mentions'][:10], 1):
                    sentiment_icon = {
                        'complain': '😤', 'neutral': '😐', 'praise': '👍'
                    }.get(mention['sentiment'], '😐')
                    keywords_str = ', '.join(mention['keywords'][:3])
                    st.markdown(f"{i}. {sentiment_icon} **{mention['username']}**: {mention['content']}")
                    if len(mention['keywords']) > 3:
                        st.caption(f"   关键词: {keywords_str}")

# ==================== 数据概览页面 ====================
elif page == "📈 数据概览":
    st.header("📈 数据概览")
    
    # 加载所有数据
    if st.session_state.equipment_results is None:
        with st.spinner("正在加载装备数据..."):
            processor = ChatDataProcessor()
            messages = processor.parse_chat_log(st.session_state.chat_data)
            original_messages = processor.parse_original_dialogue(st.session_state.chat_data)
            equipment_data = processor.analyze_equipment_sentiment(messages, original_messages)
            st.session_state.equipment_results = processor.calculate_love_score(equipment_data)
    
    if st.session_state.gameplay_data is None:
        with st.spinner("正在加载玩法数据..."):
            topic_parser = TopicParser(deepseek_api_key=DEEPSEEK_API_KEY)
            topics = topic_parser.parse_topics(st.session_state.chat_data)
            calculator = GameplayHeatCalculator(
                topic_parser.keyword_extractor,
                topic_parser.sentiment_analyzer
            )
            st.session_state.gameplay_data = calculator.calculate_heat(topics)
    
    if st.session_state.risk_data is None:
        with st.spinner("正在加载风险数据..."):
            parser = RiskDataParser()
            messages = parser.parse_chat_log(st.session_state.chat_data)
            detector = RiskDetector(parser.sentiment_analyzer, parser.risk_extractor)
            st.session_state.risk_data = detector.detect_risks(messages)
    
    # 统计信息
    col1, col2, col3, col4 = st.columns(4)
    
    equipment_count = len(st.session_state.equipment_results)
    gameplay_count = len(st.session_state.gameplay_data)
    risk_count = len(st.session_state.risk_data)
    total_mentions = sum(d['mention_count'] for d in st.session_state.equipment_results.values())
    
    col1.metric("装备数量", equipment_count)
    col2.metric("玩法关键词", gameplay_count)
    col3.metric("风险类型", risk_count)
    col4.metric("总提及次数", total_mentions)
    
    # 综合图表
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 装备喜爱度分布
        equipment_scores = [d['love_score'] for d in st.session_state.equipment_results.values()]
        fig = px.histogram(
            x=equipment_scores,
            nbins=20,
            title="装备喜爱度分布",
            labels={'x': '喜爱度', 'y': '装备数量'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # 玩法热度分布
        gameplay_heats = [d['total_heat'] for d in st.session_state.gameplay_data.values()]
        fig = px.histogram(
            x=gameplay_heats,
            nbins=20,
            title="玩法热度分布",
            labels={'x': '热度', 'y': '玩法数量'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # 快速链接
    st.markdown("---")
    st.markdown("### 🔗 快速导航")
    st.info("💡 使用左侧导航栏切换不同功能模块")

# 页脚
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p>玩家洞察分析系统 v1.0 | 整合装备分析、玩法热度监测、风险预警三大功能</p>
    </div>
    """,
    unsafe_allow_html=True
)
