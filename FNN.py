import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, args):
        super().__init__()
        # Dropout 层
        self.dropout = nn.Dropout(p=args.dropout)
        # --- 计算位置编码矩阵 --- #
        # 目标: 创建一个形状为 [block_size, n_embd] 的矩阵 pe
        # pe[pos, 2i]   = sin(pos / 10000^(2i / n_embd))
        # pe[pos, 2i+1] = cos(pos / 10000^(2i / n_embd))

        # 1. 创建一个足够长的位置编码矩阵的骨架
        pe = torch.zeros(args.block_size, args.n_embd)
        # 2. 创建位置索引 pos，形状为 [block_size, 1]
        position = torch.arange(0, args.block_size).unsqueeze(1)
        # 3. 计算除数项 10000^(2i / n_embd)
        # 为了计算效率和数值稳定性，我们通常在 log 空间计算
        # log(10000^(2i / n_embd)) = (2i / n_embd) * log(10000)
        # div_term 的形状是 [n_embd / 2]
        div_term = torch.exp(
            torch.arange(0, args.n_embd, 2) * -(math.log(10000.0) / args.n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # 填充偶数维度
        pe[:, 1::2] = torch.cos(position * div_term)  # 填充奇数维度
        #增加一个 batch 维度，以方便后续与输入张量相加  pe 的形状从 [block_size, n_embd] 变为 [1, block_size, n_embd]
        pe = pe.unsqueeze(0)
        # buffer 是模型状态的一部分，但不是模型参数（即不会被优化器更新）它会被 state_dict 保存，也会随 model.to(device) 移动
        self.register_buffer("pe", pe)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
