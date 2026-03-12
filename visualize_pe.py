import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt
import seaborn as sns

# --- 从 PositionalEncoding.py 复制过来的类定义 ---
class PositionalEncoding(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dropout = nn.Dropout(p=args.dropout)
        pe = torch.zeros(args.block_size, args.n_embd)
        position = torch.arange(0, args.block_size).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, args.n_embd, 2) * -(math.log(10000.0) / args.n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# --- 可视化任务开始 ---

# 1. 模拟一个 args 对象来配置模型参数
class MockArgs:
    block_size = 128  # 序列长度 (position)
    n_embd = 256      # 嵌入维度 (dimension)
    dropout = 0.0     # 在这里我们不关心dropout

args = MockArgs()

# 2. 实例化 PositionalEncoding 类
pos_encoder = PositionalEncoding(args)

# 3. 提取位置编码矩阵
# self.pe 的形状是 [1, block_size, n_embd]，我们需要去掉 batch 维度
pe_matrix = pos_encoder.pe.squeeze(0).numpy()

print(f"提取出的位置编码矩阵形状: {pe_matrix.shape}")

# 4. 绘制热力图
print("\n正在绘制位置编码热力图...")
plt.figure(figsize=(12, 8))

sns.heatmap(pe_matrix, cmap="viridis", cbar=True)

plt.title("Positional Encoding Heatmap")
plt.xlabel("Embedding Dimension")
plt.ylabel("Position")

plt.tight_layout()
plt.show()

print("绘图完毕！")
