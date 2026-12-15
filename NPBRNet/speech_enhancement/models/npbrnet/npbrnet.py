import torch.nn as nn
import torch
import torch.nn.functional as F
import os
import sys

# Support both package imports and loading npbrnet.py directly.
if __package__:
    from .conv_stft import ConvSTFT, ConviSTFT
    from .unet import UNet
    from .auditory_noise_analyzer import (
        AuditoryBandRefiner,
        AuditoryNoiseAnalyzer,
    )
    from .aasfe import AASFE
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from conv_stft import ConvSTFT, ConviSTFT
    from unet import UNet
    from auditory_noise_analyzer import (
        AuditoryBandRefiner,
        AuditoryNoiseAnalyzer,
    )
    from aasfe import AASFE

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class NPBRNet(nn.Module):
    """Noise-posterior-guided speech enhancement for 16 kHz mono waveforms."""

    def __init__(self, args=None):
        super().__init__()
        win_len = getattr(args, "win_len", 640)
        win_inc = getattr(args, "win_inc", 320)
        fft_len = getattr(args, "fft_len", 640)
        win_type = getattr(args, "win_type", "hanning")
        sample_rate = getattr(args, "sampling_rate", 16000)
        erb_bands = getattr(args, "erb_bands", 24)
        use_noise_adaptive_band = bool(getattr(args, "use_noise_adaptive_band", 1))
        encoder_only_npbr = bool(getattr(args, "encoder_only_npbr", 1))
        auditory_inference_top_k = getattr(args, "auditory_inference_top_k", 2)
        use_depthwise_separable = bool(getattr(args, "use_depthwise_separable", 1))
        use_aasfe = getattr(args, "use_aasfe", getattr(args, "use_aasee", None))
        if use_aasfe is None:
            use_aasfe = getattr(args, "use_perceptual_compression", 1)

        self.feat_dim = fft_len // 2 + 1

        self.win_len = win_len
        self.win_inc = win_inc
        self.fft_len = fft_len
        self.win_type = win_type

        fix = True
        self.stft = ConvSTFT(self.win_len, self.win_inc, self.fft_len, self.win_type, feature_type='complex', fix=fix)
        self.istft = ConviSTFT(self.win_len, self.win_inc, self.fft_len, self.win_type, feature_type='complex', fix=fix)
        self.use_noise_adaptive_band = use_noise_adaptive_band
        self.auditory_analyzer = None
        self.input_auditory_refiner = None
        self.aasee = None
        if use_noise_adaptive_band:
            self.auditory_analyzer = AuditoryNoiseAnalyzer(
                sample_rate=sample_rate, fft_len=fft_len, erb_bands=erb_bands
            )
            if not encoder_only_npbr:
                self.input_auditory_refiner = AuditoryBandRefiner(
                    channels=1, inference_top_k=auditory_inference_top_k
                )
        # Retain the registered module names used in the trained checkpoints.
        if use_aasfe:
            self.aasee = AASFE(
                sample_rate=sample_rate,
                fft_len=fft_len,
                cutoff_hz=getattr(args, "auditory_cutoff_hz", 1500.0),
                high_erb_bands=getattr(args, "high_erb_bands", 32),
                hidden_channels=getattr(args, "aasfe_hidden_channels", getattr(args, "aasee_hidden_channels", 8)),
                max_log_gain=getattr(args, "aasfe_max_log_gain", getattr(args, "aasee_max_log_gain", 0.35)),
            )
        self.perceptual_compressor = self.aasee
        self.unet = UNet(
            1, complex=True, model_complexity=45, model_depth=4, padding_mode="zeros",
            use_auditory_refinement=use_noise_adaptive_band,
            use_cma=bool(getattr(args, "use_cstm", 1)),
            use_tf=bool(getattr(args, "use_ftfg", 1)),
            use_depthwise_separable=use_depthwise_separable,
            causal_norm=use_depthwise_separable,
            realtime_sparse_stages=bool(getattr(args, "realtime_sparse_stages", 1)),
            auditory_inference_top_k=auditory_inference_top_k,
            encoder_only_npbr=encoder_only_npbr,
        )

    @property
    def aasfe(self):
        return self.aasee

    def _estimate_mask(self, cmp_spec, streaming=False):
        auditory_guidance = None
        model_guidance = None
        model_input = cmp_spec
        if self.auditory_analyzer is not None:
            auditory_guidance = (
                self.auditory_analyzer.forward_streaming(cmp_spec)
                if streaming
                else self.auditory_analyzer(cmp_spec)
            )
            model_guidance = auditory_guidance
        if self.perceptual_compressor is not None:
            model_input = self.perceptual_compressor.analysis(model_input)
            if model_guidance is not None:
                model_guidance = self.perceptual_compressor.compress_guidance(
                    model_guidance
                )
        if self.input_auditory_refiner is not None:
            model_input = self.input_auditory_refiner(model_input, model_guidance)

        compressed_mask = torch.tanh(self.unet(model_input, model_guidance))
        cmp_mask = (
            self.perceptual_compressor.synthesis(compressed_mask)
            if self.perceptual_compressor is not None
            else compressed_mask
        )
        return cmp_mask, auditory_guidance

    def _pad_waveform(self, inputs):
        original_length = inputs.size(-1)
        if original_length < self.win_len:
            padding = self.win_len - original_length
        else:
            remainder = (original_length - self.win_len) % self.win_inc
            padding = (self.win_inc - remainder) % self.win_inc
        if padding:
            inputs = F.pad(inputs, (0, padding))
        return inputs, original_length

    def forward(self, inputs):
        out_list = []
        inputs, original_length = self._pad_waveform(inputs)
        # [B, D*2, T]
        cmp_spec = self.stft(inputs)
        # [B, 1, D*2, T]
        cmp_spec = torch.unsqueeze(cmp_spec, 1)
        # to [B, 2, D, T] real_part/imag_part
        cmp_spec = torch.cat([
            cmp_spec[:, :, :self.feat_dim, :],
            cmp_spec[:, :, self.feat_dim:, :],
        ],
            1)
        # [B, 2, D, T]
        # cmp_spec_orig = cmp_spec.clone()
        cmp_spec = torch.unsqueeze(cmp_spec, 4)
        # [B, 2, D, T, 1]
        cmp_spec = torch.transpose(cmp_spec, 1, 4)
        # [B, 1, D, T, 2]
        # (*, channel, num_freqs, time, complex=2)
        ## cmp_mask: [*, 1, 513, 64, 2]
        cmp_mask, auditory_guidance = self._estimate_mask(cmp_spec)
        est_spec, est_wav, est_mask = self.apply_mask(cmp_spec, cmp_mask)
        est_wav = est_wav[..., :original_length]
        out_list.append(est_spec)
        out_list.append(est_wav)
        out_list.append(est_mask)
        if auditory_guidance is not None:
            out_list.append({
                'noise_probability': [auditory_guidance['noise_probability']],
                'noise_psd': auditory_guidance['noise_psd'],
                'posterior_snr': auditory_guidance['posterior_snr'],
                'erb_band_masks': auditory_guidance['erb_band_masks'],
                'band_masks': auditory_guidance['band_masks'],
            })
        return out_list

    def inference(self, inputs):
        inputs, original_length = self._pad_waveform(inputs)
        # cmp_spec: [B, D*2, T]
        cmp_spec = self.stft(inputs)
        # [B, 1, D*2, T]
        cmp_spec = torch.unsqueeze(cmp_spec, 1)
        # to [B, 2, D, T] real_part/imag_part
        cmp_spec = torch.cat([
            cmp_spec[:, :, :self.feat_dim, :],
            cmp_spec[:, :, self.feat_dim:, :],
        ],
            1)
        # [B, 2, D, T, 1]
        cmp_spec = torch.unsqueeze(cmp_spec, 4)
        # [B, 1, D, T, 2]
        cmp_spec = torch.transpose(cmp_spec, 1, 4)
        # (*, channel, num_freqs, time, complex=2)
        ## cmp_mask: [*, 1, 513, 64, 2]
        cmp_mask, _ = self._estimate_mask(cmp_spec)
        _, est_wav, _ = self.apply_mask(cmp_spec, cmp_mask)
        return est_wav[0, :original_length]

    def apply_mask(self, cmp_spec, cmp_mask):
        est_spec = torch.cat(
            [cmp_spec[:, :, :, :, 0] * cmp_mask[:, :, :, :, 0] - cmp_spec[:, :, :, :, 1] * cmp_mask[:, :, :, :, 1],
             cmp_spec[:, :, :, :, 0] * cmp_mask[:, :, :, :, 1] + cmp_spec[:, :, :, :, 1] * cmp_mask[:, :, :, :, 0]], 1)
        est_spec = torch.cat([est_spec[:, 0, :, :], est_spec[:, 1, :, :]], 1)
        cmp_mask = torch.squeeze(cmp_mask, 1)
        cmp_mask = torch.cat([cmp_mask[:, :, :, 0], cmp_mask[:, :, :, 1]], 1)
        est_wav = self.istft(est_spec)
        est_wav = torch.squeeze(est_wav, 1)
        return est_spec, est_wav, cmp_mask

    def get_params(self, weight_decay=0.0):
        # add L2 penalty
        weights, biases = [], []
        for name, param in self.named_parameters():
            if 'bias' in name:
                biases += [param]
            else:
                weights += [param]
        params = [{
            'params': weights,
            'weight_decay': weight_decay,
        }, {
            'params': biases,
            'weight_decay': 0.0,
        }]
        return params
