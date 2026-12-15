import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveCausalConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=(0, 0), dilation=1,
                 groups=1, bias=True, padding_mode='zeros', **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(padding, int):
            padding = (padding, padding)

        self.kernel_size = kernel_size
        self.freq_padding = padding[0]
        self.padding_mode = 'constant' if padding_mode == 'zeros' else padding_mode
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                              padding=0, dilation=dilation, groups=groups, bias=bias, **kwargs)

    def forward(self, x):
        time_pad = self.kernel_size[1] - 1
        pad = (time_pad, 0, self.freq_padding, self.freq_padding)
        x = F.pad(x, pad, mode=self.padding_mode)
        return self.conv(x)


class ComplexAdaptiveCausalConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=(0, 0), dilation=1,
                 groups=1, bias=True, padding_mode='zeros', **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(padding, int):
            padding = (padding, padding)

        self.kernel_size = kernel_size
        self.freq_padding = padding[0]
        self.padding_mode = 'constant' if padding_mode == 'zeros' else padding_mode
        self.conv_re = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                                 padding=0, dilation=dilation, groups=groups, bias=bias, **kwargs)
        self.conv_im = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                                 padding=0, dilation=dilation, groups=groups, bias=bias, **kwargs)

    def forward(self, x):
        x_r = x[..., 0]
        x_i = x[..., 1]
        time_pad = self.kernel_size[1] - 1
        pad = (time_pad, 0, self.freq_padding, self.freq_padding)
        x_r = F.pad(x_r, pad, mode=self.padding_mode)
        x_i = F.pad(x_i, pad, mode=self.padding_mode)
        real = self.conv_re(x_r) - self.conv_im(x_i)
        imaginary = self.conv_re(x_i) + self.conv_im(x_r)
        return torch.stack((real, imaginary), dim=-1)


class ComplexDepthwiseSeparableCausalConv2d(nn.Module):
    """Causal complex depthwise-separable convolution.

    The depthwise stage learns local time-frequency structure per channel and
    the 1x1 stage performs complex channel mixing.  This keeps the exact
    complex multiplication used by :class:`ComplexAdaptiveCausalConv2d` while
    replacing the expensive ``Cin * Cout * Kf * Kt`` term by
    ``Cin * Kf * Kt + Cin * Cout``.
    """

    def __init__(self, in_channel, out_channel, kernel_size, stride=1,
                 padding=(0, 0), dilation=1, bias=True,
                 padding_mode='zeros', **kwargs):
        super().__init__()
        self.depthwise = ComplexAdaptiveCausalConv2d(
            in_channel,
            in_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channel,
            bias=bias,
            padding_mode=padding_mode,
            **kwargs,
        )
        self.pointwise = ComplexConv2d(
            in_channel, out_channel, kernel_size=1, bias=bias
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class AdaptiveCausalConvTranspose2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=(0, 0), output_padding=(0, 0),
                 dilation=1, groups=1, bias=True, **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(output_padding, int):
            output_padding = (output_padding, output_padding)

        self.kernel_size = kernel_size
        self.time_crop = kernel_size[1] - 1
        self.transconv = nn.ConvTranspose2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                                            padding=(padding[0], 0), output_padding=output_padding,
                                            dilation=dilation, groups=groups, bias=bias, **kwargs)

    def forward(self, x):
        x = self.transconv(x)
        if self.time_crop > 0:
            x = x[..., :-self.time_crop]
        return x


class ComplexAdaptiveCausalConvTranspose2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=(0, 0), output_padding=(0, 0),
                 dilation=1, groups=1, bias=True, **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(output_padding, int):
            output_padding = (output_padding, output_padding)

        self.kernel_size = kernel_size
        self.time_crop = kernel_size[1] - 1
        self.tconv_re = nn.ConvTranspose2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                                           padding=(padding[0], 0), output_padding=output_padding,
                                           dilation=dilation, groups=groups, bias=bias, **kwargs)
        self.tconv_im = nn.ConvTranspose2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                                           padding=(padding[0], 0), output_padding=output_padding,
                                           dilation=dilation, groups=groups, bias=bias, **kwargs)

    def forward(self, x):
        x_r = x[..., 0]
        x_i = x[..., 1]
        real = self.tconv_re(x_r) - self.tconv_im(x_i)
        imag = self.tconv_re(x_i) + self.tconv_im(x_r)
        out = torch.stack((real, imag), dim=-1)
        if self.time_crop > 0:
            out = out[..., :-self.time_crop, :]
        return out


class ComplexDepthwiseSeparableCausalConvTranspose2d(nn.Module):
    """Causal complex depthwise transposed convolution plus 1x1 mixing."""

    def __init__(self, in_channel, out_channel, kernel_size, stride=1,
                 padding=(0, 0), output_padding=(0, 0), dilation=1,
                 bias=True, **kwargs):
        super().__init__()
        self.depthwise = ComplexAdaptiveCausalConvTranspose2d(
            in_channel,
            in_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=in_channel,
            bias=bias,
            **kwargs,
        )
        self.pointwise = ComplexConv2d(
            in_channel, out_channel, kernel_size=1, bias=bias
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class UniDeepFsmn(nn.Module):

    def __init__(self, input_dim, output_dim, lorder=None, hidden_size=None):
        super(UniDeepFsmn, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        if lorder is None:
            return

        self.lorder = lorder
        self.hidden_size = hidden_size

        self.linear = nn.Linear(input_dim, hidden_size)

        self.project = nn.Linear(hidden_size, output_dim, bias=False)

        self.conv1 = nn.Conv2d(output_dim, output_dim, [lorder, 1], [1, 1], groups=output_dim, bias=False)

    def forward(self, input):
        ## input: batch (b) x sequence(T) x feature (h)
        f1 = F.relu(self.linear(input))

        p1 = self.project(f1)

        x = torch.unsqueeze(p1, 1)
        #x: batch (b) x channel (c) x sequence(T) x feature (h)
        x_per = x.permute(0, 3, 2, 1)
        #x_per: batch (b) x feature (h) x sequence(T) x channel (c)
        y = F.pad(x_per, [0, 0, self.lorder - 1, 0])

        out = x_per + self.conv1(y)

        out1 = out.permute(0, 3, 2, 1)
        #out1: batch (b) x channel (c) x sequence(T) x feature (h)
        return input + out1.squeeze()

class ComplexUniDeepFsmn(nn.Module):

    def __init__(self, nIn, nHidden=128, nOut=128):
        super(ComplexUniDeepFsmn, self).__init__()

        self.fsmn_re_L1 = UniDeepFsmn(nIn, nHidden, 20, nHidden)
        self.fsmn_im_L1 = UniDeepFsmn(nIn, nHidden, 20, nHidden)
        self.fsmn_re_L2 = UniDeepFsmn(nHidden, nOut, 20, nHidden)
        self.fsmn_im_L2 = UniDeepFsmn(nHidden, nOut, 20, nHidden)

    def forward(self, x):
        # # shpae of input x : [b,c,h,T,2]
        b,c,h,T,d = x.size()
        x = torch.reshape(x, (b, c*h, T, d))
        # x: [b,h,T,2]
        x = torch.transpose(x, 1, 2)
        # x: [b,T,h,2]
        real_L1 = self.fsmn_re_L1(x[..., 0]) - self.fsmn_im_L1(x[..., 1])
        imaginary_L1 = self.fsmn_re_L1(x[..., 1]) + self.fsmn_im_L1(x[..., 0])        
        real = self.fsmn_re_L2(real_L1) - self.fsmn_im_L2(imaginary_L1)
        imaginary = self.fsmn_re_L2(imaginary_L1) + self.fsmn_im_L2(real_L1)
        # output: [b,T,h,2]
        output = torch.stack((real, imaginary), dim=-1)
        # output: [b,h,T,2]
        output = torch.transpose(output, 1, 2)
        output = torch.reshape(output, (b, c, h, T, d))

        return output

class ComplexUniDeepFsmn_L1(nn.Module):

    def __init__(self, nIn, nHidden=128, nOut=128):
        super(ComplexUniDeepFsmn_L1, self).__init__()

        self.fsmn_re_L1 = UniDeepFsmn(nIn, nHidden, 20, nHidden)
        self.fsmn_im_L1 = UniDeepFsmn(nIn, nHidden, 20, nHidden)

    def forward(self, x):
        # # shpae of input x : [b,c,h,T,2]
        b,c,h,T,d = x.size()
        #x : [b,T,h,c,2]
        x = torch.transpose(x, 1, 3)
        x = torch.reshape(x, (b*T, h, c, d))

        real = self.fsmn_re_L1(x[..., 0]) - self.fsmn_im_L1(x[..., 1])
        imaginary = self.fsmn_re_L1(x[..., 1]) + self.fsmn_im_L1(x[..., 0])
        # output: [b*T,h,c,2]
        output = torch.stack((real, imaginary), dim=-1)
        output = torch.reshape(output, (b, T, h, c, d))
        # output: [b,c,h,T,2]
        output = torch.transpose(output, 1, 3)

        return output

class ComplexConv2d(nn.Module):
    # https://github.com/litcoderr/ComplexCNN/blob/master/complexcnn/modules.py
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, **kwargs):
        super().__init__()

        ## Model components
        self.conv_re = nn.Conv2d(in_channel, out_channel, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias, **kwargs)
        self.conv_im = nn.Conv2d(in_channel, out_channel, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias, **kwargs)

    def forward(self, x):  # shpae of x : [batch,channel,axis1,axis2,2]
        real = self.conv_re(x[..., 0]) - self.conv_im(x[..., 1])
        imaginary = self.conv_re(x[..., 1]) + self.conv_im(x[..., 0])
        output = torch.stack((real, imaginary), dim=-1)
        return output


class ComplexConvTranspose2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=0, output_padding=0, dilation=1, groups=1, bias=True, **kwargs):
        super().__init__()

        ## Model components
        self.tconv_re = nn.ConvTranspose2d(in_channel, out_channel,
                                           kernel_size=kernel_size,
                                           stride=stride,
                                           padding=padding,
                                           output_padding=output_padding,
                                           groups=groups,
                                           bias=bias,
                                           dilation=dilation,
                                           **kwargs)
        self.tconv_im = nn.ConvTranspose2d(in_channel, out_channel,
                                           kernel_size=kernel_size,
                                           stride=stride,
                                           padding=padding,
                                           output_padding=output_padding,
                                           groups=groups,
                                           bias=bias,
                                           dilation=dilation,
                                           **kwargs)

    def forward(self, x):  # shpae of x : [batch,channel,axis1,axis2,2]
        real = self.tconv_re(x[..., 0]) - self.tconv_im(x[..., 1])
        imaginary = self.tconv_re(x[..., 1]) + self.tconv_im(x[..., 0])
        output = torch.stack((real, imaginary), dim=-1)
        return output


class ComplexBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True, **kwargs):
        super().__init__()
        self.bn_re = nn.BatchNorm2d(num_features=num_features, momentum=momentum, affine=affine, eps=eps, track_running_stats=track_running_stats, **kwargs)
        self.bn_im = nn.BatchNorm2d(num_features=num_features, momentum=momentum, affine=affine, eps=eps, track_running_stats=track_running_stats, **kwargs)

    def forward(self, x):
        real = self.bn_re(x[..., 0])
        imag = self.bn_im(x[..., 1])
        output = torch.stack((real, imag), dim=-1)
        return output


class ComplexChannelNorm(nn.Module):
    """Normalize channels independently at every time-frequency location.

    Unlike BatchNorm2d or GroupNorm over a full spectrogram, this layer never
    mixes statistics between time frames.  Consequently, training and
    inference obey the same causal contract and are insensitive to chunk size.
    """

    def __init__(self, num_features, eps=1e-5, affine=True, **kwargs):
        super().__init__()
        self.norm_re = nn.LayerNorm(num_features, eps=eps, elementwise_affine=affine)
        self.norm_im = nn.LayerNorm(num_features, eps=eps, elementwise_affine=affine)

    @staticmethod
    def _normalize(norm, value):
        # [B, C, F, T] -> [B, F, T, C] for channel-only LayerNorm.
        value = value.permute(0, 2, 3, 1)
        value = norm(value)
        return value.permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        real = self._normalize(self.norm_re, x[..., 0])
        imag = self._normalize(self.norm_im, x[..., 1])
        return torch.stack((real, imag), dim=-1)

