import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"


class Prompt(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2, num_heads=8, dropout=0.3):
        super(Prompt, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )

        layers = []
        current_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            layers.append(nn.LayerNorm(hidden_dim))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, hidden_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = self.model(x)
        attn_output, _ = self.self_attention(x, x, x)
        x = x + attn_output
        return x


# ============================================================
# ★ 新增：EMARU 思想提炼出来的模块
# 硬门控拆分 + 通道交叉重组 + 残差 + LayerNorm
# ============================================================
class HardGateReconstruct(nn.Module):
    def __init__(self, channels, gate_threshold=0.3, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 1)

        # 门控网络：对每个位置、每个通道算一个 0~1 的权重
        self.gate = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid()
        )

        # 交叉重组后的融合
        self.proj = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()

        self.gate_threshold = gate_threshold

    def forward(self, x):
        # x: [B, L, C]
        w = self.gate(x)  # [B, L, C]
        info_mask = (w >= self.gate_threshold).float()
        noninfo_mask = 1.0 - info_mask

        x_info = info_mask * x
        x_non = noninfo_mask * x

        # ---- 通道交叉重组（通道数保持不变）----
        x1, x2 = torch.chunk(x, 2, dim=-1)  # [B,L,C/2] each
        x_recon = torch.cat([x1 + x2.flip(-1), x2 + x1.flip(-1)], dim=-1)  # [B,L,C]

        out = self.proj(x_info + x_non + x_recon)
        out = self.act(out)
        out = self.norm(x + out)
        return out

class Fusion(nn.Module):
    def __init__(self, hidden_dim):
        super(Fusion, self).__init__()
        self.Ws = nn.Linear(hidden_dim, hidden_dim)
        self.Wv = nn.Linear(hidden_dim, hidden_dim)
        self.sigmoid = nn.Sigmoid()
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, Fs, Ev):
        K = V = self.ffn(Ev)
        Q = Fs
        Fattn_v = Q + torch.matmul(
            F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (K.size(-1) ** 0.5), dim=-1),
            V
        )
        lambda_ = self.sigmoid(self.Ws(Fs) + self.Wv(Fattn_v))
        Fm = (1 - lambda_) * Fs + lambda_ * Fattn_v
        return Fm


class DominantModule(nn.Module):
    def __init__(self, prompt_input_dim, hidden_dim, visual_input_dim, k, num_heads,
                 gate_threshold=0.3):
        super(DominantModule, self).__init__()
        self.prompt = Prompt(prompt_input_dim, hidden_dim)
        # ★ 新增：EMARU 思想模块，插在 Prompt 和 Fusion 之间
        self.hard_gate = HardGateReconstruct(hidden_dim, gate_threshold=gate_threshold)
        self.gated_fusion = Fusion(hidden_dim)

    def forward(self, S, Ev):
        Fs = self.prompt(S)
        Fs = self.hard_gate(Fs)          # ★ 通道选择 + 交叉重组
        Fm = self.gated_fusion(Fs, Ev)
        return Fm
