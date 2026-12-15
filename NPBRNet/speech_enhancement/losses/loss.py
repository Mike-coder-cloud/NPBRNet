import torch.nn as nn
import torch
import torch.nn.functional as F
import os
import sys
import numpy as np
from torch.nn.modules.loss import _Loss
from torch.nn.utils.rnn import pad_sequence
from utils.misc import power_compress, power_uncompress, stft, istft, batch_pesq

EPS = 1e-6

def loss_npbrnet(args, noisy_wav, clean_wav, out_list, device):
    pred_wav = out_list[1]
    pred_cmask = out_list[2]
    SiSNR_loss = loss_sisnr(clean_wav, pred_wav)
    CMask_MSE_Loss = loss_complex_mask(args, noisy_wav, clean_wav, pred_cmask, device)
    loss = CMask_MSE_Loss + SiSNR_loss
    spectral_weight = getattr(args, 'perceptual_spectral_loss_weight', 0.0)
    if spectral_weight > 0.0:
        loss = loss + spectral_weight * loss_perceptual_compressed_spectrum(
            args, pred_wav, clean_wav
        )
    if len(out_list) > 3 and isinstance(out_list[3], dict):
        predictions = out_list[3].get('noise_probability', [])
        if predictions:
            noise_loss = loss_noise_probability(args, noisy_wav, clean_wav, predictions)
            loss = loss + getattr(args, 'noise_loss_weight', 0.1) * noise_loss
        route_masks = out_list[3].get('erb_band_masks')
        if route_masks is not None:
            smooth_weight = getattr(args, 'routing_smoothness_weight', 0.0)
            entropy_weight = getattr(args, 'routing_entropy_weight', 0.0)
            if smooth_weight > 0.0 and route_masks.size(-1) > 1:
                route_smoothness = (
                    route_masks[..., 1:] - route_masks[..., :-1]
                ).abs().mean()
                loss = loss + smooth_weight * route_smoothness
            if entropy_weight > 0.0:
                route_entropy = -(
                    route_masks.clamp_min(EPS).log() * route_masks
                ).sum(dim=1).mean()
                loss = loss + entropy_weight * route_entropy
    return loss, CMask_MSE_Loss, SiSNR_loss


def loss_perceptual_compressed_spectrum(args, estimate_wav, clean_wav, exponent=0.3):
    """Power-compressed complex loss with a speech-audibility frequency prior."""
    estimate_spec = stft(estimate_wav, args)
    clean_spec = stft(clean_wav, args)
    frames = min(estimate_spec.size(-2), clean_spec.size(-2))
    estimate_spec = estimate_spec[:, :, :frames]
    clean_spec = clean_spec[:, :, :frames]

    estimate_magnitude = torch.sqrt(estimate_spec.square().sum(dim=-1) + EPS)
    clean_magnitude = torch.sqrt(clean_spec.square().sum(dim=-1) + EPS)
    estimate_compressed = (
        estimate_spec / estimate_magnitude.unsqueeze(-1).clamp_min(EPS)
        * estimate_magnitude.pow(exponent).unsqueeze(-1)
    )
    clean_compressed = (
        clean_spec / clean_magnitude.unsqueeze(-1).clamp_min(EPS)
        * clean_magnitude.pow(exponent).unsqueeze(-1)
    )

    frequencies = torch.linspace(
        0.0,
        args.sampling_rate / 2.0,
        estimate_spec.size(1),
        device=estimate_spec.device,
        dtype=estimate_spec.dtype,
    )
    log_frequency = torch.log(frequencies.clamp_min(50.0))
    clarity = torch.exp(-0.5 * ((log_frequency - np.log(2200.0)) / 0.75).square())
    low_frequency_protection = torch.exp(-0.5 * ((frequencies - 700.0) / 900.0).square())
    importance = 0.55 + 0.30 * clarity + 0.15 * low_frequency_protection
    importance = (importance / importance.mean()).view(1, -1, 1)

    magnitude_loss = (
        importance * (
            estimate_magnitude.pow(exponent) - clean_magnitude.pow(exponent)
        ).abs()
    ).mean()
    complex_loss = (
        importance.unsqueeze(-1) * (estimate_compressed - clean_compressed).abs()
    ).mean()
    return 0.7 * magnitude_loss + 0.3 * complex_loss


def loss_noise_probability(args, noisy_wav, clean_wav, predictions):
    """Supervise the router with a continuous time-frequency noise ratio."""
    noisy_spec = stft(noisy_wav, args)
    clean_spec = stft(clean_wav, args)
    noise_spec = stft(noisy_wav - clean_wav, args)

    clean_power = clean_spec[..., 0].square() + clean_spec[..., 1].square()
    noise_power = noise_spec[..., 0].square() + noise_spec[..., 1].square()
    target = noise_power / (clean_power + noise_power + EPS)  # [B, F, T]
    target = target.unsqueeze(1)

    losses = []
    for prediction in predictions:
        resized_target = F.interpolate(
            target,
            size=prediction.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )
        losses.append(F.binary_cross_entropy(prediction, resized_target))
    return torch.stack(losses).mean()
def loss_frcrnlite_se_16k(args, noisy_wav, clean_wav, out_list, device):
    pred_wav = out_list[1]
    pred_cmask = out_list[2]
    SiSNR_loss = loss_sisnr(clean_wav, pred_wav)
    CMask_MSE_Loss = loss_complex_mask(args, noisy_wav, clean_wav, pred_cmask, device)
    loss = CMask_MSE_Loss + SiSNR_loss
    return loss, CMask_MSE_Loss, SiSNR_loss
def loss_mossformer2_se_48k(args, noisy_wav, clean_wav, mask_list, device):
    noisy_stft = stft(noisy_wav, args) 
    clean_stft = stft(clean_wav, args) 
    return psm_loss(noisy_stft, clean_stft, mask_list, device)

def loss_mossformergan_se_16k(args, inputs, labels, out_list, c, discriminator, device):
   
    one_labels = torch.ones(args.batch_size).to(device) 
    labels = torch.transpose(labels, 0, 1)
    labels = torch.transpose(labels * c, 0, 1)

    pred_real, pred_imag = out_list[0].permute(0, 1, 3, 2), out_list[1].permute(0, 1, 3, 2)
    pred_mag = torch.sqrt(pred_real**2 + pred_imag**2)

    labels_spec = stft(labels, args, center=True)
    labels_spec = labels_spec.to(torch.float32)
    labels_spec = power_compress(labels_spec)

    labels_real = labels_spec[:, 0, :, :].unsqueeze(1)
    labels_imag = labels_spec[:, 1, :, :].unsqueeze(1)
    labels_mag = torch.sqrt(labels_real**2 + labels_imag**2)

    predict_fake_metric = discriminator(labels_mag, pred_mag)
    gen_loss_GAN = F.mse_loss(predict_fake_metric.flatten(), one_labels.float())

    loss_mag = F.mse_loss(pred_mag, labels_mag)
    loss_ri = F.mse_loss(pred_real, labels_real) + F.mse_loss(pred_imag, labels_imag)

    pred_spec_uncompress = power_uncompress(labels_real, pred_imag).squeeze(1)
    pred_audio = istft(pred_spec_uncompress, args)

    length = min(pred_audio.size(-1), labels.size(-1))
    pred_audio = pred_audio[...,:length]
    labels = labels[...,:length]
    time_loss = torch.mean(torch.abs(pred_audio - labels))

    loss = 0.1 * loss_ri + 0.9 * loss_mag + 0.2 * time_loss + 0.05 * gen_loss_GAN
    if torch.isnan(loss):
        print('train loss is nan, skip this batch!')
        return None, None

    pred_audio_list = list(pred_audio.detach().cpu().numpy())
    labels_audio_list = list(labels.cpu().numpy())
    pesq_score = batch_pesq(labels_audio_list, pred_audio_list)

    # The calculation of PESQ can be None due to silent part
    if pesq_score is not None:
        predict_enhance_metric = discriminator(labels_mag, pred_mag.detach())
        predict_max_metric = discriminator(labels_mag, labels_mag)
        discrim_loss_metric = F.mse_loss(predict_max_metric.flatten(), one_labels) + \
                              F.mse_loss(predict_enhance_metric.flatten(), pesq_score)
    else:
        discrim_loss_metric = torch.tensor([0.])
        print('train pesq score is None, skip this batch!')
        return None, None

    return loss, discrim_loss_metric

def cal_SISNR(source, estimate_source):
    """Calcuate Scale-Invariant Source-to-Noise Ratio (SI-SNR)
    Args:
        source: torch tensor, [batch size, sequence length]
        estimate_source: torch tensor, [batch size, sequence length]
    Returns:
        SISNR, [batch size]
    """
    assert source.size() == estimate_source.size()
    # Step 1. Zero-mean norm
    source = source - torch.mean(source, axis = -1, keepdim=True)
    estimate_source = estimate_source - torch.mean(estimate_source, axis = -1, keepdim=True)
    # Step 2. SI-SNR
    # s_target = <s', s>s / ||s||^2
    ref_energy = torch.sum(source ** 2, axis = -1, keepdim=True) + EPS
    proj = torch.sum(source * estimate_source, axis = -1, keepdim=True) * source / ref_energy
    # e_noise = s' - s_target
    noise = estimate_source - proj
    # SI-SNR = 10 * log_10(||s_target||^2 / ||e_noise||^2)
    ratio = torch.sum(proj ** 2, axis = -1) / (torch.sum(noise ** 2, axis = -1) + EPS)
    sisnr = 10 * torch.log10(ratio + EPS)
    return sisnr

def psm_loss(noisy_stft, clean_stft, mask_list, device, ratio_mod="l2"):
    #masks: B x T x D
    #noisy_stft: B x D x T x 2
    noisy_abs = torch.sqrt(noisy_stft[..., 0] ** 2 + noisy_stft[..., 1] ** 2)
    noisy_abs_max, _ = torch.max(noisy_abs, dim=1, keepdim=True)
    noisy_abs_norm = noisy_abs / (noisy_abs_max + 1e-6)
    noisy_abs_norm  = noisy_abs_norm.permute(0, 2, 1)
    ##noisy_abs_norm: B x T x D
    noisy_real = noisy_stft[..., 0] / (noisy_abs + EPS)
    noisy_imag = noisy_stft[..., 1] / (noisy_abs + EPS)
    clean_abs = torch.sqrt(clean_stft[..., 0] ** 2 + clean_stft[..., 1] ** 2)
    clean_real = clean_stft[..., 0] / (clean_abs + EPS)
    clean_imag = clean_stft[..., 1] / (clean_abs + EPS)

    if ratio_mod == "l2":
        tgt_mask = clean_abs ** 2 / (noisy_abs ** 2 + EPS) * (noisy_real * clean_real + noisy_imag * clean_imag)
    elif ratio_mod == "l1":
        tgt_mask = clean_abs/ (noisy_abs  + EPS) * (noisy_real * clean_real + noisy_imag * clean_imag)

    tgt_mask = torch.clamp(tgt_mask, 0, 1)
    tgt_mask = tgt_mask.permute(0, 2, 1)    
    pred_mask = mask_list[-1]

    total_frames = tgt_mask.shape[1] * tgt_mask.shape[0]
    loss = 0.5*torch.sum(torch.pow(pred_mask - tgt_mask, 2) * noisy_abs_norm)/total_frames
    
    if len(mask_list) > 1:
        for i in range(len(mask_list)-1):
            pred_mask = mask_list[i]
            loss = loss + 0.5*torch.sum(torch.pow(pred_mask - tgt_mask, 2)* noisy_abs_norm)/total_frames
    
    return loss

def loss_sisnr(clean_wav, est_wav):
    if clean_wav.dim() == 3:
        clean_wav = torch.squeeze(clean_wav,1)
    if est_wav.dim() == 3:
        est_wav = torch.squeeze(est_wav,1)
    sisnr = cal_SISNR(clean_wav, est_wav)
    return -torch.mean(sisnr)

def loss_complex_mask(args, noisy_wav, clean_wav, est_cmask, device):
    fft_bins = args.fft_len // 2 +1
    S = stft(clean_wav, args) 
    Sr = S[...,0]
    Si = S[...,1]
    Y = stft(noisy_wav, args)
    Yr = Y[...,0]
    Yi = Y[...,1]
    Y_pow = Yr**2 + Yi**2
    Y_mag = torch.sqrt(Y_pow)
    gth_mask = torch.cat([(Sr*Yr+Si*Yi)/(Y_pow + 1e-8),(Si*Yr-Sr*Yi)/(Y_pow + 1e-8)], 1)
    gth_mask[gth_mask > 2] = 1
    gth_mask[gth_mask < -2] = -1
    frames = min(gth_mask.size(-1), est_cmask.size(-1))
    gth_mask = gth_mask[..., :frames]
    est_cmask = est_cmask[..., :frames]
    mask_real_loss = F.mse_loss(gth_mask[:,:fft_bins, :], est_cmask[:,:fft_bins, :]) * args.fft_len
    mask_imag_loss = F.mse_loss(gth_mask[:,fft_bins:, :], est_cmask[:,fft_bins:, :]) * args.fft_len
    CMask_MSE_Loss = mask_real_loss + mask_imag_loss
    return CMask_MSE_Loss
