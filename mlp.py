import torch.nn as nn

class MLP(nn.Module):
    """  पोजीशन-वाइज फीड-फॉरवर्ड नेटवर्क """
    def __init__(self, args):
        super().__init__()
        # "扩张-收缩" 结构: d_model -> 4*d_model -> d_model
        self.fc1 = nn.Linear(args.n_embd, 4 * args.n_embd)
        self.activation = nn.GELU() # GELU 是比 ReLU 更平滑的激活函数
        self.fc2 = nn.Linear(4 * args.n_embd, args.n_embd)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
