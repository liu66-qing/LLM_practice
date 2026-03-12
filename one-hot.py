import numpy as np
import jieba
# 原始数据
sentences = [
    "我喜欢学习",
    "我不喜欢上学",
    "我想出去玩"
]
#构建词表
def build_vocabulary(sentences):
    vocabulary=set()
    for sentense in sentences:
        words=list(jieba.cut(sentense))
        vocabulary.update(words)
    return sorted(list(vocabulary))
#生成one-hot向量
def word_to_onehot(word,vocabulary):
    one_hot_vector=np.zeros(len(vocabulary))
    word_index=vocabulary.index(word)
    one_hot_vector[word_index]=1
    return one_hot_vector
#测试
vocabulary=build_vocabulary(sentences)
print("词到索引的映射：",vocabulary)
print(f"词表大小：{len(vocabulary)}")
word1="学习"
word2="出去玩"
print(f"\n测试词1：{word1} (在词表中: {word1 in vocabulary})")
print(f"测试词2：{word2} (在词表中: {word2 in vocabulary})")

if word1 in vocabulary and word2 in vocabulary:
    v1=word_to_onehot(word1,vocabulary)
    v2=word_to_onehot(word2,vocabulary)
    print(f"\n{word1}的one-hot向量：",v1)
    print(f"{word2}的one-hot向量：",v2)
    print(f"两个向量的点积（相似度）:{np.dot(v1,v2)}")
else:
    print("\n错误：测试词不在词表中！")
    print(f"请检查词表：{vocabulary}")
