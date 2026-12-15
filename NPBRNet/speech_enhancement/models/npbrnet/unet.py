import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from . import complex_nn
    from .CSTM import CSTM
    from .FTFG import FTFG
    from .SCCM import SCCM
    from .auditory_noise_analyzer import AuditoryBandRefiner
else:
    import complex_nn
    from CSTM import CSTM
    from FTFG import FTFG
    from SCCM import SCCM
    from auditory_noise_analyzer import AuditoryBandRefiner


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=None, complex=False,
                 padding_mode="zeros", depthwise_separable=False,
                 causal_norm=False):
        super().__init__()
        if padding is None:
            padding = [(i - 1) // 2 for i in kernel_size]
        if complex:
            conv = (
                complex_nn.ComplexDepthwiseSeparableCausalConv2d
                if depthwise_separable
                else complex_nn.ComplexAdaptiveCausalConv2d
            )
            bn = (
                complex_nn.ComplexChannelNorm
                if causal_norm
                else complex_nn.ComplexBatchNorm2d
            )
        else:
            conv = complex_nn.AdaptiveCausalConv2d
            bn = nn.BatchNorm2d
        self.conv = conv(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                         padding_mode=padding_mode)
        self.bn = bn(out_channels)
        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=(0, 0), output_padding=(0, 0),
                 complex=False, depthwise_separable=False, causal_norm=False):
        super().__init__()
        if complex:
            tconv = (
                complex_nn.ComplexDepthwiseSeparableCausalConvTranspose2d
                if depthwise_separable
                else complex_nn.ComplexAdaptiveCausalConvTranspose2d
            )
            bn = (
                complex_nn.ComplexChannelNorm
                if causal_norm
                else complex_nn.ComplexBatchNorm2d
            )
        else:
            tconv = complex_nn.AdaptiveCausalConvTranspose2d
            bn = nn.BatchNorm2d
        self.transconv = tconv(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                               padding=padding, output_padding=output_padding)
        self.bn = bn(out_channels)
        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x = self.transconv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class UNet(nn.Module):
    """
    LCRNet 完整 UNet，集成四类模块：
      - CSTM  (CSTM)                : 编解码器每层，复数域空间-通道联合注意力
      - FTFG  (FTFG)                : 瓶颈层，时频联合注意力
      - SCCM  (SCCM)                : 瓶颈层，因果流式时序建模
      - AuditoryBandRefiner         : 由噪声估计和 ERB 路由驱动的多尺度复数专家

    处理顺序：听觉分析 → Encoder/Decoder 多尺度频带精细化 → 复数掩码

    """

    def __init__(self, input_channels=1, complex=False, model_complexity=45,
                 model_depth=4, padding_mode="zeros",
                 use_cma=True, use_tf=True, use_fsmn=True,
                 fsmn_memory=8, channel_config=(1, 32, 64),
                 use_auditory_refinement=False,
                 use_depthwise_separable=False,
                 causal_norm=False,
                 realtime_sparse_stages=False,
                 auditory_inference_top_k=2,
                 encoder_only_npbr=False):
        super().__init__()
        self.complex = complex
        self.padding_mode = padding_mode
        self.model_depth = model_depth
        self.model_length = model_depth // 2
        self.use_cma = use_cma
        self.use_tf = use_tf
        self.use_fsmn = use_fsmn
        self.use_auditory_refinement = use_auditory_refinement
        self.use_depthwise_separable = use_depthwise_separable
        self.causal_norm = causal_norm
        self.realtime_sparse_stages = realtime_sparse_stages
        self.encoder_only_npbr = encoder_only_npbr
        if use_auditory_refinement and not complex:
            raise ValueError("auditory refinement requires complex=True")

        self.set_size(model_depth=model_depth, input_channels=input_channels)

        # 两级 UNet 的通道配置必须包含输入层和两个编码层。
        if channel_config is not None:
            assert len(channel_config) == self.model_length + 1, \
                f"channel_config 长度应为 {self.model_length + 1}，当前为 {len(channel_config)}"
            self.enc_channels = list(channel_config)
        self.enc_channels_list = self.enc_channels

        conv = complex_nn.ComplexConv2d if complex else nn.Conv2d

        # ── 编码器 + CSTM ────────────────────────────────────
        self.encoders = nn.ModuleList()
        self.sccm_layers_enc = nn.ModuleList()
        self.auditory_layers_enc = nn.ModuleList()

        for i in range(self.model_length):
            in_ch = self.enc_channels_list[i]
            out_ch = self.enc_channels_list[i + 1]
            self.encoders.append(
                Encoder(in_ch, out_ch, kernel_size=self.enc_kernel_sizes[i],
                        stride=self.enc_strides[i], padding=self.enc_paddings[i],
                        complex=complex, padding_mode=padding_mode,
                        depthwise_separable=use_depthwise_separable,
                        causal_norm=causal_norm)
            )
            if use_fsmn:
                self.sccm_layers_enc.append(SCCM(dim=out_ch, memory_size=fsmn_memory))
            if use_auditory_refinement:
                self.auditory_layers_enc.append(AuditoryBandRefiner(
                    out_ch, inference_top_k=auditory_inference_top_k
                ))

        # ── 瓶颈：FTFG ───────────────────────────────────────
        bottleneck_ch = self.enc_channels_list[-1]
        if use_tf:
            self.tf_block = FTFG(channels=bottleneck_ch)

        # ── 解码器 + CSTM + 跳跃连接融合 ─────────────────────
        self.decoders = nn.ModuleList()
        self.fuse_convs = nn.ModuleList()
        self.skip_cstm_layers = nn.ModuleList()
        self.sccm_layers_dec = nn.ModuleList()
        self.auditory_layers_dec = nn.ModuleList()

        for i in range(self.model_length):
            if i == 0:
                in_ch = self.enc_channels_list[-1]
                out_ch = self.enc_channels_list[-2]
            else:
                in_ch = self.enc_channels_list[self.model_length - i]
                out_ch = self.enc_channels_list[self.model_length - i - 1]

            self.decoders.append(
                Decoder(in_ch, out_ch, kernel_size=self.dec_kernel_sizes[i],
                        stride=self.dec_strides[i], padding=self.dec_paddings[i],
                        output_padding=self.dec_output_paddings[i], complex=complex,
                        depthwise_separable=(
                            use_depthwise_separable and not encoder_only_npbr
                        ),
                        causal_norm=(causal_norm and not encoder_only_npbr))
            )
            if use_fsmn:
                self.sccm_layers_dec.append(SCCM(dim=out_ch, memory_size=fsmn_memory))
            if use_auditory_refinement and not encoder_only_npbr:
                self.auditory_layers_dec.append(AuditoryBandRefiner(
                    out_ch, inference_top_k=auditory_inference_top_k
                ))

            if i < self.model_length - 1:
                if use_cma:
                    factor = self._get_valid_factor(out_ch)
                    self.skip_cstm_layers.append(CSTM(out_ch, factor=factor))
                self.fuse_convs.append(
                    conv(2 * out_ch, out_ch, kernel_size=1, stride=1, padding=0)
                )

        self.linear = conv(self.enc_channels_list[0], 1, kernel_size=1)

    def _get_valid_factor(self, channels):
        factor = min(8, channels)
        while channels % factor != 0 and factor > 1:
            factor -= 1
        return factor

    def _apply_sccm(self, x, sccm):
        """
        将 SCCM 应用于某一级 Encoder/Decoder 的复数特征。
        x: [B, C, F, T, 2]
        """
        B, C, F_down, T_enc, D = x.shape

        # [B, C, F, T, 2] → 分离实虚部 → [B*F, T, C]
        real = x[..., 0].permute(0, 2, 3, 1).contiguous().view(B * F_down, T_enc, C)
        imag = x[..., 1].permute(0, 2, 3, 1).contiguous().view(B * F_down, T_enc, C)

        real_out, imag_out = sccm(real, imag)

        # [B*F, T, C] → [B, C, F, T, 2]
        x_out = torch.stack([real_out, imag_out], dim=-1)
        x_out = x_out.view(B, F_down, T_enc, C, D).permute(0, 3, 1, 2, 4).contiguous()
        return x_out

    def forward(self, inputs, auditory_guidance=None):
        input_shape = inputs.shape
        batch_size, channels, freq_dim, time_dim, complex_dim = input_shape
        if self.use_auditory_refinement and auditory_guidance is None:
            raise ValueError("auditory_guidance is required when refinement is enabled")

        # ── 编码阶段 ────────────────────────────────────────
        x = inputs
        enc_features = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            use_temporal = not self.realtime_sparse_stages or i == self.model_length - 1
            use_refiner = (
                self.encoder_only_npbr
                or not self.realtime_sparse_stages
                or i == self.model_length - 1
            )
            if self.use_fsmn and use_temporal:
                x = self._apply_sccm(x, self.sccm_layers_enc[i])
            if self.use_auditory_refinement and use_refiner:
                x = self.auditory_layers_enc[i](x, auditory_guidance)
            enc_features.append(x)

        # ── 瓶颈：TF → FSMN ────────────────────────────────
        if self.use_tf:
            x = self.tf_block(x)

        # ── 解码阶段 ────────────────────────────────────────
        p = x
        for i, decoder in enumerate(self.decoders):
            p = decoder(p)
            # In real-time mode temporal memory remains at the deepest encoder;
            # decoder stage 0 still gets auditory refinement at a second scale.
            use_temporal = not self.realtime_sparse_stages
            use_refiner = (
                not self.encoder_only_npbr
                and (not self.realtime_sparse_stages or i == 0)
            )
            if self.use_fsmn and use_temporal:
                p = self._apply_sccm(p, self.sccm_layers_dec[i])
            if self.use_auditory_refinement and use_refiner:
                p = self.auditory_layers_dec[i](p, auditory_guidance)

            if i < self.model_length - 1:
                skip_idx = self.model_length - 2 - i
                skip = enc_features[skip_idx]

                # CSTM is an attention-gated residual skip between the paired
                # Encoder and Decoder stages, not a serial main-branch block.
                if self.use_cma:
                    skip = self.skip_cstm_layers[i](skip)

                if skip.shape[2] != p.shape[2] or skip.shape[3] != p.shape[3]:
                    if self.complex:
                        skip_r = F.interpolate(skip[..., 0], size=(p.shape[2], p.shape[3]),
                                               mode='bilinear', align_corners=False)
                        skip_i = F.interpolate(skip[..., 1], size=(p.shape[2], p.shape[3]),
                                               mode='bilinear', align_corners=False)
                        skip = torch.stack([skip_r, skip_i], dim=-1)
                    else:
                        skip = F.interpolate(skip, size=(p.shape[2], p.shape[3]),
                                             mode='bilinear', align_corners=False)

                p = self.fuse_convs[i](torch.cat([p, skip], dim=1))

        cmp_spec = self.linear(p)

        if cmp_spec.shape[2] != freq_dim or cmp_spec.shape[3] != time_dim:
            if self.complex:
                out_r = F.interpolate(cmp_spec[..., 0], size=(freq_dim, time_dim),
                                      mode='bilinear', align_corners=False)
                out_i = F.interpolate(cmp_spec[..., 1], size=(freq_dim, time_dim),
                                      mode='bilinear', align_corners=False)
                cmp_spec = torch.stack([out_r, out_i], dim=-1)
            else:
                cmp_spec = F.interpolate(cmp_spec, size=(freq_dim, time_dim),
                                         mode='bilinear', align_corners=False)

        cmp_spec = cmp_spec.contiguous()
        if self.complex:
            cmp_spec = cmp_spec.view(batch_size, 1, freq_dim, time_dim, complex_dim)
        return cmp_spec

    def set_size(self, model_depth=4, input_channels=1):
        if model_depth == 4:
            self.enc_channels = [input_channels, 32, 64]
            self.enc_kernel_sizes = [(5, 2), (5, 2)]
            self.enc_strides = [(2, 1), (2, 1)]
            self.enc_paddings = [(2, 1), (2, 1)]
            self.dec_kernel_sizes = [(5, 2), (5, 2)]
            self.dec_strides = [(2, 1), (2, 1)]
            self.dec_paddings = [(2, 1), (2, 1)]
            self.dec_output_paddings = [(0, 0), (0, 0)]
        else:
            raise ValueError(f"未知的模型深度: {model_depth}")
