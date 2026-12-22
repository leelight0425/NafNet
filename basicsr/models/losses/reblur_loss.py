"""Training-only reblur consistency with noise and PSF uncertainty."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.psf_ops import warp_psf


def valid_psf_convolution(rgb, kernel):
    """Convolve each RGB sample with its own PSF, omitting padded borders."""
    batch, channels, height, width = rgb.shape
    kh, kw = kernel.shape[-2:]
    if kernel.shape[:2] != (batch, channels) or kh % 2 != 1 or kw % 2 != 1:
        raise ValueError('Expected one odd-sized PSF per sample and channel')
    if height < kh or width < kw:
        raise ValueError('Reblur crop must be at least as large as the PSF')
    # PyTorch conv2d is cross-correlation, unlike the degradation convolution.
    weights = kernel.flip((-2, -1)).reshape(batch * channels, 1, kh, kw)
    blurred = F.conv2d(rgb.reshape(1, batch * channels, height, width),
                       weights, groups=batch * channels)
    return blurred.reshape(batch, channels, height - kh + 1, width - kw + 1)


class KernelPerturbationReblurLoss(nn.Module):
    def __init__(self, loss_weight=1.0, sigma_ref=0.05, num_samples=4,
                 shift_std=0.0, log_scale_std=0.0, kernel_weight=1.0,
                 use_noise_weight=False, min_weight=0.05, mask_saturation=True):
        super().__init__()
        values = (loss_weight, sigma_ref, shift_std, log_scale_std, kernel_weight)
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Reblur weights and perturbation scales must be finite and nonnegative')
        if not isinstance(num_samples, int) or num_samples < 1 or sigma_ref == 0 or not 0 <= min_weight <= 1:
            raise ValueError('Invalid reblur sample count, sigma_ref or min_weight')
        self.loss_weight = loss_weight
        self.reference_variance = sigma_ref ** 2
        self.num_samples = num_samples
        self.shift_std = shift_std
        self.log_scale_std = log_scale_std
        self.kernel_weight = kernel_weight
        self.use_noise_weight = use_noise_weight
        self.min_weight = min_weight
        self.mask_saturation = mask_saturation

    def _kernel_mse(self, gt, kernel):
        batch, channels, height, width = gt.shape
        samples = self.num_samples
        shifts = kernel.new_zeros(batch, samples, channels, 2)
        if self.shift_std:
            # Only R/B shift. The G centroid anchors relative displacement.
            shifts[:, :, [0, 2]] = torch.randn_like(shifts[:, :, [0, 2]]) * self.shift_std
        scales = kernel.new_ones(batch, samples, channels)
        if self.log_scale_std:
            log_scales = torch.randn_like(scales) * self.log_scale_std
            scales = log_scales.clamp(-0.7, 0.7).exp()
        psfs = warp_psf(kernel, shifts, scales)
        clean = gt[:, None].expand(batch, samples, channels, height, width)
        nominal = valid_psf_convolution(gt, kernel)
        candidates = valid_psf_convolution(
            clean.reshape(batch * samples, channels, height, width),
            psfs.reshape(batch * samples, channels, *kernel.shape[-2:]))
        candidates = candidates.reshape(batch, samples, channels, *nominal.shape[-2:])
        return (candidates - nominal[:, None]).square().mean(1)

    def forward(self, pred, observation, kernel, gt, noise_var=None):
        if kernel is None or pred.shape != gt.shape or pred.shape[1] != 3:
            raise ValueError('Reblur requires matching RGB predictions, targets and physical PSFs')
        with torch.autocast(device_type=pred.device.type, enabled=False):
            kernel = kernel.detach().float()
            kernel = kernel / kernel.sum((-2, -1), keepdim=True).clamp_min(1e-8)
            nominal = valid_psf_convolution(pred.float(), kernel)
            rh, rw = (size // 2 for size in kernel.shape[-2:])
            height, width = observation.shape[-2:]
            crop = (..., slice(rh, height - rh), slice(rw, width - rw))
            rgb = observation[:, :3].float()[crop]
            if rgb.shape != nominal.shape:
                raise ValueError('Observation and prediction dimensions differ')
            with torch.no_grad():
                variance = torch.zeros_like(nominal)
                if self.kernel_weight and (self.shift_std or self.log_scale_std):
                    variance += self.kernel_weight * self._kernel_mse(gt.float(), kernel)
                if self.use_noise_weight:
                    if noise_var is None or noise_var.shape != gt.shape:
                        raise ValueError('Noise weighting requires a linear RGB variance map')
                    variance += noise_var.float()[crop]
                weight = self.reference_variance / (self.reference_variance + variance)
                weight = self.min_weight + (1 - self.min_weight) * weight
                mask = ((rgb > 0) & (rgb < 1)) if self.mask_saturation else torch.ones_like(rgb, dtype=torch.bool)
            error = (nominal - rgb).square()
            return self.loss_weight * (weight * error * mask).sum() / mask.sum().clamp_min(1)
