"""Shared sensor geometry constants for the PSF deblurring pipeline.

Single source of truth for sensor dimensions. `inference_psf.py` and the PSF
datasets (`basicsr/data/div2k_psf_dataset.py`,
`basicsr/data/div2k_psf_gray_dataset.py`) import these so the XY-coordinate
mapping and PSF-by-position selection stay consistent between training and
inference.

Change these two values ONLY here.
"""

SENSOR_W = 4000
SENSOR_H = 3000