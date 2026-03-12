import torch.nn as nn

# 假设在其他地方已经定义好了 LayerNorm, MultiHeadAttention, MLP 这三个类
# from somewhere import LayerNorm, MultiHeadAttention, MLP

# ========================= 任务 1: 完成 EncoderLayer =========================
class EncoderLayer(nn.Module):
    '''单个 Encoder 层'''
    def __init__(self, args):
        super().__init__()

        # 提示 1.1: 初始化第一个 LayerNorm (attention_norm)，作用于多头注意力之前。
        # self.attention_norm = ...

        # 提示 1.2: 初始化 Multi-Head Attention 层 (attention)。
        # self.attention = ...

        # 提示 1.3: 初始化第二个 LayerNorm (fnn_norm)，作用于前馈网络之前。
        # self.fnn_norm = ...

        # 提示 1.4: 初始化前馈神经网络 (feed_forward)。
        # self.feed_forward = ...
        pass # 删除我，填写你的代码

    def forward(self, x):
        # 提示 1.5: 实现第一个子层 (自注意力 + 残差连接)。
        #   a. 对 x 进行 attention_norm
        #   b. 将结果作为 Q, K, V 传入 self.attention
        #   c. 将 attention 的输出与原始输入 x 相加
        # h = x + self.attention.forward(...)

        # 提示 1.6: 实现第二个子层 (前馈网络 + 残差连接)。
        #   a. 对 h 进行 fnn_norm
        #   b. 将结果传入 self.feed_forward
        #   c. 将 ffn 的输出与 h 相加
        # out = h + self.feed_forward.forward(...)

        # 提示 1.7: 返回最终输出。
        # return ...
        pass # 删除我，填写你的代码

# ========================= 任务 2: 完成 Encoder =========================
class Encoder(nn.Module):
    '''完整的 Encoder，由 N 个 EncoderLayer 堆叠而成'''
    def __init__(self, args):
        super().__init__()

        # 提示 2.1: 初始化一个 ModuleList，其中包含 args.n_layer 个 EncoderLayer 实例。
        #           这就像在建造一座 args.n_layer 层高的大楼。
        # self.layers = nn.ModuleList([... for _ in range(...)])

        # 提示 2.2: 在所有 EncoderLayer 的最顶层，再初始化一个最终的 LayerNorm。
        #           这就像给大楼楼顶安装一个净化系统。
        # self.norm = ...
        pass # 删除我，填写你的代码

    def forward(self, x):
        # 提示 2.3: 实现数据流，让输入 x 依次穿过 ModuleList 中的每一个 layer。
        #           使用一个 for 循环来遍历 self.layers。
        # for layer in self.layers:
        #     x = layer(x)

        # 提示 2.4: 在数据流过所有层之后，将最终的 x 传入顶层的 self.norm 进行最后一次归一化。
        # return self.norm(...)
        pass # 删除我，填写你的代码
