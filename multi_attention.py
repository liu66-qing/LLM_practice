import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(q, k, v, mask=None):
    """
    计算缩放点积注意力

    参数:
    q (Query): (batch_size, num_heads, seq_len_q, d_k)
    k (Key):   (batch_size, num_heads, seq_len_k, d_k)
    v (Value): (batch_size, num_heads, seq_len_v, d_v)
    注意: seq_len_k 和 seq_len_v 必须相等。d_k 和 d_v 通常也相等。
    mask: (batch_size, 1, 1, seq_len_k) or (batch_size, 1, seq_len_q, seq_len_k)

    返回:
    output: 加权求和后的输出张量
    attn_weights: 注意力权重矩阵
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights

# === 任务开始 ===
# 现在，请你根据下面的提示，自己动手完成 MultiHeadAttention 类的封装。

# 提示 1: 定义 MultiHeadAttention 类
# - 继承自 nn.Module
# - 实现 __init__ 构造函数
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
#         # 提示 1.1: 使用 assert 确保 d_model 可以被 num_heads 整除
        assert d_model%num_heads==0
#         # 提示 1.2: 将 d_model, num_heads 保存为类的属性
        self.d_model=d_model
        self.num_heads=num_heads
#         # 提示 1.3: 计算并保存每个头的维度 d_k (d_model // num_heads)
        self.d_k=d_model//num_heads
#         # 提示 1.4: 定义四个必需的线性层 (nn.Linear)。
#         #             它们的输入和输出维度都是 d_model。
        self.w_q = nn.Linear(d_model,d_model)
        self.w_k = nn.Linear(d_model,d_model)
        self.w_v = nn.Linear(d_model,d_model)
        self.fc_out=nn.Linear(d_model,d_model)

# 提示 2: 实现 forward 方法
     def forward(self, q, k, v, mask=None):
#         # 提示 2.1: 获取 batch_size (可以从 q.size(0) 获取)
        batch_size=q.size(0)
#         # 提示 2.2: "拆分多头" - 对 Q, K, V 进行线性变换、view 和 transpose
#         # 原始形状: (batch, seq, d_model)
#         # 目标形状: (batch, heads, seq, d_k)
#         # 记住链式操作: .view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        q = self.w_q(q).view(batch_size,-1,self.num_heads,self.d_k).transpose(1,2)
        k = self.w_k(k).view(batch_size,-1,self.num_heads,self.d_k).transpose(1,2)
        v = self.w_v(v).view(batch_size,-1,self.num_heads,self.d_k).transpose(1,2)

#         # 提示 2.3: 调用 scaled_dot_product_attention 函数
#         #           接收返回的输出 x 和注意力权重 attn_weights
        x, attn_weights = scaled_dot_product_attention(q,k,v,mask)

#         # 提示 2.4: "合并多头" - 将注意力输出 x 变回 (batch, seq, d_model)
#         #           记住链式操作: .transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        x = x.transpose(1,2).contiguous().view(batch_size,-1,self.d_model)
#         # 提示 2.5: 将合并后的结果传入最后的线性层 self.fc_out
        x = self.fc_out(x)
#
#         # 提示 2.6: 返回最终输出和注意力权重
#         # return ..., attn_weights

# 提示 3: 编写测试代码 (在 if __name__ == '__main__': 代码块中)
#     # 提示 3.1: 定义 d_model, num_heads, seq_len, batch_size 等参数
#
#     # 提示 3.2: 实例化你的 MultiHeadAttention 类
#
#     # 提示 3.3: 创建一个形状为 (batch, seq, d_model) 的虚拟输入张量 (torch.randn)
#
#     # 提示 3.4: 调用你的实例，传入虚拟张量作为 q, k, v
#
#     # 提示 3.5: 打印输出张量的形状，并和输入形状进行比较，验证是否一致
