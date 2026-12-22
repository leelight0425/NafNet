"""Patch-wise PSF encoding and feature modulation for RGB restoration."""

import torch
from torch import nn
from torch.nn import functional as F


def centroids(kernels):
    """Normalized BCHW kernels -> B,C,2 signed pixel offsets (x right, y down)."""
    h, w = kernels.shape[-2:]
    x = torch.arange(w, device=kernels.device, dtype=kernels.dtype) - (w - 1) / 2
    y = torch.arange(h, device=kernels.device, dtype=kernels.dtype) - (h - 1) / 2
    cx = (kernels.sum(-2) * x).sum(-1)
    cy = (kernels.sum(-1) * y).sum(-1)
    return torch.stack((cx, cy), dim=-1)


def recenter_kernels(kernels, centers):
    """Bilinear translation, preserving subpixel offsets in the separate shift branch."""
    b, c, h, w = kernels.shape
    flat = kernels.reshape(b * c, 1, h, w)
    theta = kernels.new_zeros(b * c, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    # grid_sample maps output to source: sample at +centroid to move energy to zero.
    theta[:, :, 2] = centers.reshape(-1, 2) * kernels.new_tensor([2 / w, 2 / h])
    grid = F.affine_grid(theta, flat.shape, align_corners=False)
    aligned = F.grid_sample(flat, grid, align_corners=False).reshape_as(kernels)
    return aligned / aligned.sum((-2, -1), keepdim=True).clamp_min(1e-10)


class PSFFiLM(nn.Module):
    def __init__(self, feat_dim, channels):
        super().__init__()
        self.affine = nn.Linear(feat_dim, 2 * channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features, z):
        scale, bias = self.affine(z).chunk(2, dim=1)
        return features * (1 + scale[:, :, None, None]) + bias[:, :, None, None]


class PSFCondition(nn.Module):
    """One shared kernel CNN per model. Each selected stage gets its own FiLM head."""

    def __init__(self, encoder_cls, widths, *, enabled=True, encoding='rgb',
                 use_shift=False, recenter=False, use_position=False, use_xy=True,
                 injection='concat', film_stages=None, feat_dim=16, shift_scale=1.0):
        super().__init__()
        self.enabled = enabled
        self.use_xy = use_xy
        self.use_position = enabled and use_position
        self.needs_xy = use_xy or self.use_position
        self.image_channels = 5 if use_xy else 3
        self.concat_channels = feat_dim if enabled and injection == 'concat' else 0
        self.films = nn.ModuleDict()
        if not enabled:
            return
        if encoding not in ('mean', 'rgb') or injection not in ('concat', 'film'):
            raise ValueError('encoding: mean/rgb; injection: concat/film')
        if recenter and (encoding != 'rgb' or not use_shift):
            raise ValueError('recenter requires encoding=rgb and use_shift=true')
        if feat_dim < 1 or shift_scale <= 0:
            raise ValueError('feat_dim and shift_scale must be positive')
        self.encoding = encoding
        self.use_shift = use_shift
        self.recenter = recenter
        self.shift_scale = shift_scale
        self.encoder = encoder_cls(feat_dim=feat_dim)
        in_dim = (3 if encoding == 'rgb' else 1) * feat_dim
        in_dim += 4 * use_shift + 2 * use_position
        self.fusion = (nn.Identity() if in_dim == feat_dim else
                       nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(inplace=True),
                                     nn.Linear(32, feat_dim)))
        if injection == 'film':
            if film_stages is None:
                film_stages = [k for k in widths if not k.startswith('dec')]
            if (not isinstance(film_stages, (list, tuple)) or not film_stages
                    or len(set(film_stages)) != len(film_stages)
                    or set(film_stages) - widths.keys()):
                raise ValueError(f'film_stages must select unique stages from {list(widths)}')
            for stage in film_stages:
                self.films[stage] = PSFFiLM(feat_dim, widths[stage])

    def encode(self, kernel, position):
        if kernel is None or kernel.ndim != 4 or kernel.shape[1] != 3:
            raise ValueError('RGB PSF conditioning requires kernels shaped [B,3,H,W]')
        kernel = kernel.float()
        rgb = kernel / kernel.sum((-2, -1), keepdim=True).clamp_min(1e-10)
        extras = []
        if self.use_shift:
            centers = centroids(rgb)
            delta = centers[:, [0, 2]] - centers[:, 1:2]
            extras.append(delta.flatten(1) / self.shift_scale)
            if self.recenter:
                rgb = recenter_kernels(rgb, centers)
        if self.encoding == 'mean':
            mean = kernel.mean(1, keepdim=True)
            shape = self.encoder(mean / mean.sum((-2, -1), keepdim=True).clamp_min(1e-10))
        else:
            shape = self.encoder(rgb.flatten(0, 1).unsqueeze(1)).reshape(rgb.size(0), -1)
        if self.use_position:
            extras.append(position)
        return self.fusion(torch.cat([shape, *extras], dim=1))

    def prepare(self, image, kernel, position=None):
        expected = 5 if self.needs_xy else 3
        if image.size(1) != expected:
            raise ValueError(f'Expected {expected} channels for RGB and requested XY conditions')
        if not self.enabled:
            return image, None
        if self.use_position and position is None:
            position = image[:, 3:5].mean((-2, -1))
        z = self.encode(kernel, position)
        if z.size(0) != image.size(0):
            raise ValueError('Each image must have a matching PSF')
        return image[:, :self.image_channels], z

    def concatenate(self, image, z):
        if not self.concat_channels:
            return image
        return torch.cat((image, z[:, :, None, None].expand(-1, -1, *image.shape[-2:])), 1)

    def modulate(self, stage, features, z):
        if stage in self.films:
            return self.films[stage](features, z)
        return features
