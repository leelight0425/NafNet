"""RGB PSF transformations shared by synthesis and reblur training."""

import numpy as np
import torch
import torch.nn.functional as F


def srgb_to_linear(rgb):
    """Decode normalized sRGB values. Geometry channels stay separate."""
    return np.where(rgb <= 0.04045, rgb / 12.92,
                    ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    """Encode normalized linear RGB for display."""
    return np.where(rgb <= 0.0031308, 12.92 * rgb,
                    1.055 * rgb ** (1 / 2.4) - 0.055)


def warp_psf(kernel, shifts, scales):
    """Warp normalized B,C,H,W kernels.

    shifts has shape B,M,C,2 and gives x/right and y/down offsets in pixels.
    scales has shape B,M,C and changes width about each channel's centroid.
    The output has shape B,M,C,H,W. Resampling preserves unit mass.
    """
    batch, samples, channels, _ = shifts.shape
    height, width = kernel.shape[-2:]
    base = kernel[:, None].expand(batch, samples, channels, height, width)
    flat = base.reshape(-1, 1, height, width)
    x = (torch.arange(width, device=kernel.device, dtype=kernel.dtype) + .5) * (2 / width) - 1
    y = (torch.arange(height, device=kernel.device, dtype=kernel.dtype) + .5) * (2 / height) - 1
    center = torch.stack(((kernel.sum(-2) * x).sum(-1),
                          (kernel.sum(-1) * y).sum(-1)), dim=-1)
    center = center[:, None].expand_as(shifts).reshape(-1, 2)
    translation = shifts.reshape(-1, 2) * kernel.new_tensor([2 / width, 2 / height])
    inverse = scales.reshape(-1).reciprocal()
    theta = kernel.new_zeros(flat.size(0), 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = inverse
    theta[:, :, 2] = center - (center + translation) * inverse[:, None]
    grid = F.affine_grid(theta, flat.shape, align_corners=False)
    warped = F.grid_sample(flat, grid, align_corners=False).reshape_as(base)
    mass = warped.sum((-2, -1), keepdim=True)
    return torch.where(mass > 1e-8, warped / mass.clamp_min(1e-8), base)
