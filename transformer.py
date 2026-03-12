import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any

# --- 导入我们自己编写的模块 ---
from .embedding import TokenEmbedding, PositionalEncoding
# 现在 Encoder 和 Decoder 都在 layers.py 中了
from .layers import Encoder, Decoder

# ========================= 最终组装: Transformer =========================

class Transformer(nn.Module):
    """完整的 Encoder-Decoder Transformer 模型"""
    def __init__(self, args: Any):
        super().__init__()
        # 确保关键参数已提供
        assert args.vocab_size is not None
        assert args.block_size is not None
        self.args = args

        # 使用 nn.ModuleDict 来清晰地组织所有组件
        self.transformer = nn.ModuleDict(dict(
            wte = TokenEmbedding(args),         # 词嵌入层
            wpe = PositionalEncoding(args),     # 位置编码层
            drop = nn.Dropout(args.dropout),
            encoder = Encoder(args),            # 完整的 Encoder
            decoder = Decoder(args)             # 完整的 Decoder
        ))

        # 最后的线性层
        self.lm_head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

        # 权重共享
        self.transformer.wte.embedding.weight = self.lm_head.weight

        # 初始化所有权重
        self.apply(self._init_weights)

        # 打印参数数量
        print("模型参数量: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.pe.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, src_idx, tgt_idx, targets=None):
        tok_emb_src = self.transformer.wte(src_idx)
        pos_emb_src = self.transformer.wpe(tok_emb_src)
        x_src = self.transformer.drop(pos_emb_src)
        encoder_output = self.transformer.encoder(x_src)

        tok_emb_tgt = self.transformer.wte(tgt_idx)
        pos_emb_tgt = self.transformer.wpe(tok_emb_tgt)
        x_tgt = self.transformer.drop(pos_emb_tgt)
        decoder_output = self.transformer.decoder(x_tgt, encoder_output)

        if targets is not None:
            logits = self.lm_head(decoder_output)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(decoder_output[:, [-1], :])
            loss = None

        return logits, loss
