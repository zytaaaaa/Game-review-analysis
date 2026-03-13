import csv
import pickle
import sys
import jieba
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from collections import Counter

# 1. 数据加载与预处理
def load_training_data(file_path):
    """
    从CSV文件加载训练数据，格式：text,label
    标签：0=消极, 1=中性, 2=积极
    """
    print(f"正在读取CSV文件: {file_path} ...")
    texts = []
    labels = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row['text'].strip()
                label = int(row['label'].strip())
                
                if not text:
                    continue
                
                # 验证标签范围：0, 1, 2
                if label not in [0, 1, 2]:
                    print(f"警告：跳过无效标签 {label}，文本: {text[:20]}...")
                    continue
                
                texts.append(text)
                labels.append(label)
    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
        return [], []
    except KeyError as e:
        print(f"错误：CSV文件缺少必需的列: {e}")
        print("请确保CSV文件包含 'text' 和 'label' 列")
        return [], []
    except Exception as e:
        print(f"读取文件失败: {e}")
        return [], []
    
    print(f"成功加载 {len(texts)} 条样本")
    return texts, labels

# 2. 分词处理
def tokenize(text):
    return " ".join(jieba.cut(text))

# 3. 训练模型
def train_model():
    file_path = r"d:\work\game\testdata.csv"
    texts, labels = load_training_data(file_path)
    
    print(f"提取到样本总数: {len(texts)}")
    print(f"积极样本 (Positive): {labels.count(2)}")
    print(f"中性样本 (Neutral): {labels.count(1)}")
    print(f"消极样本 (Negative): {labels.count(0)}")
    
    if len(texts) < 10:
        print("样本太少，无法训练！")
        return

    # 分词
    print("正在分词...")
    tokenized_texts = [tokenize(t) for t in texts]
    
    # 特征向量化
    print("正在向量化...")
    vectorizer = CountVectorizer(token_pattern=r'(?u)\b\w+\b', max_features=2000)
    X = vectorizer.fit_transform(tokenized_texts)
    y = np.array(labels)
    
    # 训练朴素贝叶斯
    print("正在训练朴素贝叶斯模型...")
    clf = MultinomialNB()
    clf.fit(X, y)
    
    # 简单的内部测试
    test_sentences = [
        "这装备太强了，简直是神器",
        "什么垃圾游戏，全是bug",
        "爆率感人，玩不下去了",
        "美工加鸡腿，立绘很好看",
        "一般般吧，无功无过"
    ]
    print("\n=== 模型测试 ===")
    test_X = vectorizer.transform([tokenize(t) for t in test_sentences])
    probs = clf.predict_proba(test_X)
    preds = clf.predict(test_X)
    
    # 标签映射：0=消极, 1=中性, 2=积极
    label_map = {0: "消极", 1: "中性", 2: "积极"}
    
    for i, text in enumerate(test_sentences):
        pred_label = preds[i]
        sentiment = label_map[pred_label]
        confidence = probs[i][pred_label]
        # 显示所有类别的概率
        prob_str = ", ".join([f"{label_map[j]}:{probs[i][j]:.2f}" for j in range(3)])
        print(f"文本: {text:<25} -> 预测: {sentiment} (置信度: {confidence:.2f}) [{prob_str}]")
        
    # 保存模型
    print("\n正在保存模型...")
    with open('game_sentiment_model.pkl', 'wb') as f:
        pickle.dump(clf, f)
    with open('game_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("模型已保存为 game_sentiment_model.pkl 和 game_vectorizer.pkl")

if __name__ == "__main__":
    train_model()