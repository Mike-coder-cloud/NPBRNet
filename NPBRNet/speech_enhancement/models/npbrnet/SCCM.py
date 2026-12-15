import torch
import torch.nn as nn
import torch.nn.functional as nnF


class SCCM(nn.Module):
    """
    复数 SCCM 模块 —— 完整复数滤波

    核心改进（相比旧版）：
    ─────────────────────────────────────────────────────────
    旧版：实虚部独立滤波（无相位旋转能力）
        out_r = r + conv(r, w_r)
        out_i = i + conv(i, w_i)

    新版：完整复数乘法交叉项（可建模相位旋转）
        out_r = r + conv(r, w_r) - conv(i, w_i)
        out_i = i + conv(r, w_i) + conv(i, w_r)

    数学含义：
        滤波器 W = w_r + j·w_i
        输入   X = x_r + j·x_i
        W·X = (w_r·x_r - w_i·x_i) + j·(w_r·x_i + w_i·x_r)

    参数量不变（仍然是 2M 个标量），但权重被交叉复用，
    让滤波器具备了相位旋转的能力。
    ─────────────────────────────────────────────────────────

    双模式实现：
      - 训练模式 (forward): 因果 1D 卷积，全并行，训练快10x+
      - 流式模式 (forward_streaming): 逐帧 FIFO 更新，用于实时推理
    """

    def __init__(self, dim, memory_size=10):
        super().__init__()
        self.memory_size = memory_size
        self.dim = dim
        # 复数记忆滤波器参数（共享用于交叉项）
        self.real_weight = nn.Parameter(torch.randn(memory_size))
        self.imag_weight = nn.Parameter(torch.randn(memory_size))

        # 流式推理用的记忆缓存
        self.memory_real = None
        self.memory_imag = None

    def reset_state(self, batch_size, device):
        """重置流式推理的记忆状态"""
        self.memory_real = torch.zeros(batch_size, self.memory_size, self.dim, device=device)
        self.memory_imag = torch.zeros(batch_size, self.memory_size, self.dim, device=device)

    def _causal_conv(self, x, weight):
        """
        因果 1D 卷积（并行实现，训练时使用）

        参数:
            x:      [B, T, D]
            weight: [M]  (memory_size,)

        返回:
            mem:    [B, T, D]  —— 历史帧加权和

        等价于:
            mem[t] = Σ_{k=0}^{M-1} weight[k] * x[t-1-k]
        """
        B, T, D = x.shape
        M = self.memory_size

        # [B, T, D] → [B*D, 1, T]  (每个特征维度独立卷积，共享同一组权重)
        x_flat = x.permute(0, 2, 1).contiguous().reshape(B * D, 1, T)

        # 因果填充：左侧填充 M 个零（只看过去帧）
        x_padded = nnF.pad(x_flat, (M, 0))   # [B*D, 1, T+M]

        # 构造卷积核：翻转 weight 以匹配 cross-correlation 约定
        kernel = weight.flip(0).reshape(1, 1, M)   # [1, 1, M]

        # 单次 conv1d，所有 B*D 个序列共享同一个 kernel
        mem = nnF.conv1d(x_padded, kernel)[:, :, :T]   # [B*D, 1, T]

        # [B*D, 1, T] → [B, D, T] → [B, T, D]
        mem = mem.reshape(B, D, T).permute(0, 2, 1)
        return mem

    def forward(self, real, imag):
        """
        训练用并行前向传播（因果 1D 卷积 + 复数交叉项）

        real, imag: [B, T, D]
        返回: out_real, out_imag: [B, T, D]

        复数滤波：(w_r + j·w_i) * (x_r + j·x_i)
          real_part = w_r·x_r - w_i·x_i
          imag_part = w_r·x_i + w_i·x_r
        """
        # 四个交叉卷积项
        wr_xr = self._causal_conv(real, self.real_weight)  # w_r * x_r
        wi_xi = self._causal_conv(imag, self.imag_weight)  # w_i * x_i
        wr_xi = self._causal_conv(imag, self.real_weight)  # w_r * x_i
        wi_xr = self._causal_conv(real, self.imag_weight)  # w_i * x_r

        # 复数乘法 + 残差
        out_real = real + (wr_xr - wi_xi)
        out_imag = imag + (wr_xi + wi_xr)
        return out_real, out_imag

    def forward_streaming(self, real, imag):
        """
        流式推理用逐帧前向传播（保持 FIFO 记忆 + 复数交叉项）

        适用于实时系统，逐帧调用。
        real, imag: [B, T, D]  (T 可以为 1)
        """
        B, T, D = real.shape
        out_real = torch.zeros_like(real)
        out_imag = torch.zeros_like(imag)

        if self.memory_real is None:
            self.reset_state(B, real.device)

        w_r = self.real_weight.view(1, -1, 1)  # [1, M, 1]
        w_i = self.imag_weight.view(1, -1, 1)  # [1, M, 1]

        for t in range(T):
            r_t, i_t = real[:, t, :], imag[:, t, :]  # [B, D]

            # 复数滤波：(w_r + j·w_i) * (mem_r + j·mem_i)
            wr_xr = torch.sum(w_r * self.memory_real, dim=1)  # [B, D]
            wi_xi = torch.sum(w_i * self.memory_imag, dim=1)  # [B, D]
            wr_xi = torch.sum(w_r * self.memory_imag, dim=1)  # [B, D]
            wi_xr = torch.sum(w_i * self.memory_real, dim=1)  # [B, D]

            out_real[:, t, :] = r_t + (wr_xr - wi_xi)
            out_imag[:, t, :] = i_t + (wr_xi + wi_xr)

            # 更新记忆窗口（FIFO）
            self.memory_real = torch.cat([r_t.unsqueeze(1), self.memory_real[:, :-1, :]], dim=1)
            self.memory_imag = torch.cat([i_t.unsqueeze(1), self.memory_imag[:, :-1, :]], dim=1)

        return out_real, out_imag
