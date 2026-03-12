import torch
from learn.transformer import Transformer

# 定义一个模拟的配置类
class ModelArgs:
    n_layer = 2
    n_head = 4
    n_embd = 64
    dropout = 0.1
    vocab_size = 1000
    block_size = 128

# --- 开始测试 ---
args = ModelArgs()
batch_size = 4

# 创建假的输入数据
src_idx = torch.randint(0, args.vocab_size, (batch_size, args.block_size))
tgt_idx = torch.randint(0, args.vocab_size, (batch_size, args.block_size))
targets = torch.randint(0, args.vocab_size, (batch_size, args.block_size))

print("--- 测试准备就绪 ---")
print(f"输入形状 (src_idx): {src_idx.shape}")
print(f"输入形状 (tgt_idx): {tgt_idx.shape}")
print("-" * 20)

# 实例化模型
# 注意：你需要先在 layers.py 中完成 DecoderLayer 的填空
print("正在实例化 Transformer 模型...")
model = Transformer(args)
print("-" * 20)

# 执行前向传播
print("正在执行前向传播...")
logits, loss = model(src_idx, tgt_idx, targets=targets)
print("前向传播完成！")
print("-" * 20)

# 验证输出
print("--- 验证输出结果 ---")
expected_logits_shape = (batch_size, args.block_size, args.vocab_size)
print(f"Logits 的实际形状: {logits.shape}")
print(f"Logits 的预期形状: {expected_logits_shape}")
assert logits.shape == expected_logits_shape, "Logits 形状不匹配！"
print("✅ Logits 形状正确！")

print(f"Loss 的值: {loss.item():.4f}")
assert loss.dim() == 0, "Loss 不应有维度！"
print("✅ Loss 是一个标量！")
print("\n🎉 恭喜！Transformer 模型冒烟测试通过！🎉")
