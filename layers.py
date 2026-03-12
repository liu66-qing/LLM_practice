import torch.nn as nn
from typing import Any
# 注意新的相对导入路径
from .attention import MultiHeadAttention
from .mlp import MLP

# --- 任务1: 以填空形式完成 EncoderLayer ---
class EncoderLayer(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        self.ln_1 = nn.LayerNorm(args.n_embd)
        # 注意：我们自己写的 MultiHeadAttention 需要 d_model 和 num_heads
        self.attn = MultiHeadAttention(d_model=args.n_embd, num_heads=args.n_head)
        self.ln_2 = nn.LayerNorm(args.n_embd)
        self.ffn = MLP(args)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x):
        # Pre-LN 结构: Norm -> Attention -> Dropout -> Residual
        attn_output, _ = self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), mask=None)
        x = x + self.dropout(attn_output)
        # Pre-LN 结构: Norm -> FFN -> Dropout -> Residual
        ffn_output = self.ffn(self.ln_2(x))
        x = x + self.dropout(ffn_output)
        return x

# --- 任务2: 以填空形式完成 DecoderLayer ---
class DecoderLayer(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        # 提示 2.1: 初始化第一个 LayerNorm (ln_1)，用于掩码自注意力
        self.ln_1 = nn.LayerNorm(args.n_embd)

        # 提示 2.2: 初始化第一个 MultiHeadAttention (masked_attn)，用于掩码自注意力
        self.masked_attn = MultiHeadAttention(d_model=args.n_embd, num_heads=args.n_head)

        # 提示 2.3: 初始化第二个 LayerNorm (ln_2)，用于交叉注意力
        self.ln_2 = nn.LayerNorm(args.n_embd)

        # 提示 2.4: 初始化第二个 MultiHeadAttention (cross_attn)，用于交叉注意力
        self.cross_attn = MultiHeadAttention(d_model=args.n_embd, num_heads=args.n_head)

        # 提示 2.5: 初始化第三个 LayerNorm (ln_3)，用于前馈网络
        self.ln_3 = nn.LayerNorm(args.n_embd)

        # 提示 2.6: 初始化前馈网络 (ffn)
        self.ffn = MLP(args)

        # 提示 2.7: 初始化一个 Dropout 层
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x, encoder_output, tgt_mask):
        # 提示 2.8: 实现第一个子层：掩码自注意力 (Masked Self-Attention)
        attn_output, _ = self.masked_attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), mask=tgt_mask)
        x = x + self.dropout(attn_output)

        # 提示 2.9: 实现第二个子层：交叉注意力 (Cross-Attention)
        cross_attn_output, _ = self.cross_attn(self.ln_2(x), encoder_output, encoder_output, mask=None)
        x = x + self.dropout(cross_attn_output)

        # 提示 2.10: 实现第三个子层：前馈网络 (Feed-Forward Network)
        ffn_output = self.ffn(self.ln_3(x))
        x = x + self.dropout(ffn_output)

        # 提示 2.11: 返回最终输出
        return x

# --- 新增：将 Encoder 和 Decoder 的定义移到这里 ---
class Encoder(nn.Module):
    """完整的 Encoder，由 N 个 EncoderLayer 堆叠而成"""
    def __init__(self, args: Any):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(args) for _ in range(args.n_layer)])
        self.norm = nn.LayerNorm(args.n_embd)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

class Decoder(nn.Module):
    """完整的 Decoder，由 N 个 DecoderLayer 堆叠而成"""
    def __init__(self, args: Any):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = nn.LayerNorm(args.n_embd)

    def forward(self, x, encoder_output):
        # 注意：在真实场景中，你需要在这里创建和传递 tgt_mask
        # 为了简化测试，我们暂时忽略它
        tgt_mask = None 
        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask)
        return self.norm(x)
