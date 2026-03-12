import torch
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
# --- 任务开始 ---
# 下面的代码将引导你一步步地从预训练模型中提取并可视化注意力权重。
# -------------------------- 1. 配置模型和输入 --------------------------
# 选择一个轻量级的预训练模型，它包含了完整的注意力机制
model_name = "distilbert-base-uncased"
input_text = "The animal didn't cross the street because it was too tired"
# 使用 AutoTokenizer.from_pretrained() 加载与模型匹配的分词器
tokenizer=AutoTokenizer.from_pretrained(model_name)
# 使用 AutoModel.from_pretrained() 加载模型本体
# 关键参数: output_attentions=True，这样模型在正向传播时才会返回注意力权重
model = AutoModel.from_pretrained(model_name, output_attentions=True)
# -------------------------- 2. 预处理输入 --------------------------
# 调用分词器，将文本转换为模型所需的输入格式
# return_tensors="pt" 表示返回 PyTorch 张量
input=tokenizer(
    input_text,
    return_tensors="pt",
    add_special_tokens=True
)
# 从输入ID中，将数字转换回token字符串，用于后续绘图的坐标轴标签
# inputs["input_ids"] 是一个形状为 [1, seq_len] 的张量，所以我们取第0个元素
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
# -------------------------- 3. 前向传播获取注意力权重 --------------------------
# 使用 with torch.no_grad() 上下文管理器，临时禁用梯度计算
with torch.no_grad():
    # **inputs 将字典解包为关键字参数，传入模型
    outputs = model(**inputs)
# outputs.attentions 是一个元组，包含了模型每一层的注意力权重
# 我们通常对最后一层(-1)的注意力最感兴趣
attention = outputs.attentions[-1]
# 注意力张量的形状是 [batch, num_heads, seq_len, seq_len]
# 我们提取第0个样本(batch 0)、第0个头(head 0)的注意力矩阵
# .cpu() 将张量从GPU移到CPU, .numpy() 将其转换为NumPy数组，以便后续绘图
attention_matrix = attention[0][0].cpu().numpy()
# -------------------------- 4. 绘制注意力热力图 --------------------------
print("\n正在绘制注意力热力图...")
# 设置画布大小，让图像更清晰
plt.figure(figsize=(12, 10))
# 使用 seaborn.heatmap() 绘制热力图
ax = sns.heatmap(
    attention_matrix,
    annot=True,                # 在格子里显示数值
    fmt=".2f",                 # 数值格式化，保留两位小数
    cmap="YlOrRd",             # 颜色映射，从黄到红
    xticklabels=tokens,        # X轴标签
    yticklabels=tokens         # Y轴标签
)
plt.title("Attention Matrix Heatmap (Last Layer, Head 0)", fontsize=16)
plt.xlabel("Key Tokens (被关注的词)", fontsize=12)
plt.ylabel("Query Tokens (发起关注的词)", fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()




