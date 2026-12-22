"""Synthesize linear RGB observations from the measured PSF bank."""

import numpy as np
import torch

from basicsr.utils.psf_ops import srgb_to_linear, warp_psf


def _draw(rng, value):
    limits = (value, value) if np.isscalar(value) else value
    low, high = limits
    if not (np.isfinite(low) and np.isfinite(high) and 0 <= low <= high):
        raise ValueError('PSF degradation strengths must be finite and nonnegative')
    return rng.uniform(low, high)


def synthesize_psf_observation(gt_srgb, psf, convolve, options, seed):
    """Return linear GT, noisy RGB, the condition kernel and noise variance.

    The measured kernel generates the observation. Perturbing the input kernel
    leaves the observation intact. Independent RNG streams allow paired tests.
    """
    if seed is None:
        seed = int(np.random.randint(2**32, dtype=np.uint32))
    noise_rng, mismatch_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))

    if psf.ndim != 3 or psf.shape[-1] != 3 or any(n % 2 != 1 for n in psf.shape[:2]):
        raise ValueError('A measured PSF must be an odd-sized HWC RGB kernel')
    mass = psf.sum((0, 1), keepdims=True)
    if not np.isfinite(psf).all() or np.any(psf < 0) or np.any(mass <= 0):
        raise ValueError('A measured PSF must be finite, nonnegative and have positive mass')
    measured = psf / mass

    gt = srgb_to_linear(gt_srgb).astype(np.float32, copy=False)
    blurred = np.clip(convolve(gt, measured), 0, 1)
    sigma = _draw(noise_rng, options.get('noise_std', 0.0))
    shot = _draw(noise_rng, options.get('shot_scale', 0.0))
    variance = (shot * blurred + sigma ** 2).astype(np.float32, copy=False)
    observation = blurred
    if shot or sigma:
        noise = noise_rng.standard_normal(blurred.shape, dtype=np.float32)
        observation = np.clip(blurred + variance ** .5 * noise, 0, 1)

    shift = _draw(mismatch_rng, options.get('input_shift_std', 0.0))
    scale = _draw(mismatch_rng, options.get('input_log_scale_std', 0.0))
    input_kernel = measured
    if shift or scale:
        shifts = np.zeros((1, 1, 3, 2), dtype=np.float32)
        shifts[:, :, [0, 2]] = mismatch_rng.standard_normal((1, 1, 2, 2)) * shift
        log_scales = mismatch_rng.standard_normal((1, 1, 3)) * scale
        scales = np.exp(np.clip(log_scales, -0.7, 0.7)).astype(np.float32)
        psf_t = torch.from_numpy(measured.transpose(2, 0, 1)[None])
        input_kernel = warp_psf(
            psf_t, torch.from_numpy(shifts), torch.from_numpy(scales))[0, 0]
        input_kernel = input_kernel.permute(1, 2, 0).contiguous().numpy()
    return gt, observation, input_kernel, variance
