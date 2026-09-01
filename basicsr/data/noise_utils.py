"""Poisson-Gaussian sensor noise simulation for the PSF datasets.

The affine (Poisson-Gaussian) noise model approximates CMOS sensor noise:

    y = x + sqrt(a * x + b) * N(0, 1)

where ``a`` is the shot-noise scale (variance grows with signal) and ``b``
is the read-noise variance. Both are sampled uniformly per patch from
configured ranges so the model sees varied noise levels each epoch.

Config keys (dataset opts):
    noise_type: 'none' (default) | 'gaussian' | 'poisson_gaussian'
    noise_alpha: [min, max] shot-noise scale, e.g. [0.001, 0.01]
    noise_beta:  [min, max] read-noise variance, e.g. [1.0e-5, 1.0e-4]
    noise_sigma: [min, max] gaussian sigma in [0,1] scale, e.g. [0.008, 0.04]

All operations are in the [0, 1] float domain, applied after PSF blur and
before XY-channel concat / normalization.
"""

import numpy as np


def sample_noise_params(opt):
    """Sample one set of noise parameters for a patch.

    Returns None when noise is disabled, otherwise a tuple:
        ('gaussian', sigma) or ('poisson_gaussian', alpha, beta)
    """
    noise_type = opt.get('noise_type', 'none')
    if noise_type == 'none':
        return None
    if noise_type == 'gaussian':
        lo, hi = opt.get('noise_sigma', [0.008, 0.04])
        return ('gaussian', float(np.random.uniform(lo, hi)))
    if noise_type == 'poisson_gaussian':
        a_lo, a_hi = opt.get('noise_alpha', [0.001, 0.01])
        b_lo, b_hi = opt.get('noise_beta', [1.0e-5, 1.0e-4])
        return ('poisson_gaussian', float(np.random.uniform(a_lo, a_hi)),
                float(np.random.uniform(b_lo, b_hi)))
    raise ValueError(f'Unknown noise_type: {noise_type}')


def apply_noise(img, params):
    """Apply sampled noise to a [0,1] float32 HWC (or HW) array."""
    if params is None:
        return img
    if params[0] == 'gaussian':
        sigma = params[1]
        noisy = img + np.random.normal(0.0, sigma, img.shape)
    else:
        alpha, beta = params[1], params[2]
        noise = np.random.normal(0.0, 1.0, img.shape).astype(np.float32)
        noisy = img + noise * np.sqrt(alpha * img + beta)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)