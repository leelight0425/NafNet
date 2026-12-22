import cv2
import os
import numpy as np
import random
import torch
from pathlib import Path
from scipy.ndimage import convolve

from basicsr.data.psf_degradation import synthesize_psf_observation
from basicsr.utils import img2tensor

try:
    from sensor_config import SENSOR_W, SENSOR_H
except ImportError:  # fallback if repo root is not on sys.path
    SENSOR_W, SENSOR_H = 4080, 3060

from basicsr.data.noise_utils import apply_noise, sample_noise_params


class DIV2KPSFDataset:
    """DIV2K dataset with on-the-fly PSF degradation and XY coordinate channels.

    Each training sample:
      - Loads a DIV2K HR image
      - Applies geometric augmentation (flip/rotate) to the full image first
      - Randomly crops a patch from the augmented image, records offset
      - Finds the nearest PSF kernel (by Euclidean distance to crop offset)
      - Convolves the crop with the PSF in RGB domain to create LQ
      - Generates XY coordinate channels from the same sensor position
      - Returns {'lq': (5,H,W), 'gt': (3,H,W), ...}

    Augmentation runs BEFORE degradation, so the returned kernel, the XY
    channels and the blur actually applied always describe the same sensor
    position (no flipped/rotated kernel mismatch).
    """

    def __init__(self, opt):
        self.opt = opt
        self.psf_degradation = opt.get('psf_degradation')
        self.phase = opt.get('phase', 'train')
        self.is_train = (self.phase == 'train')

        # ---- Scan DIV2K images ----
        dataroot_gt = opt['dataroot_gt']
        exts = {'.png', '.jpg', '.jpeg', '.bmp'}
        self.gt_paths = sorted(
            str(p) for p in Path(dataroot_gt).glob('*')
            if p.suffix.lower() in exts
        )
        if len(self.gt_paths) == 0:
            raise FileNotFoundError(f"No image files found in {dataroot_gt}")

        # ---- Load all PSF kernels (only 104 x 31x31x3 ≈ 1.2 MB total) ----
        psf_dir = opt['psf_dir']
        npz_files = sorted(Path(psf_dir).glob('*.npz'))
        if len(npz_files) == 0:
            raise FileNotFoundError(f"No .npz files found in {psf_dir}")

        self.psf_kernels = []   # list of (31, 31, 3) float32
        centers = []             # list of (cx, cy)

        for f in npz_files:
            data = np.load(str(f))
            self.psf_kernels.append(data['psf'].astype(np.float32))
            centers.append((int(data['cx']), int(data['cy'])))

        self.psf_centers = np.array(centers, dtype=np.float32)  # (N, 2)

        # Fixed sensor dimensions (shared with inference via sensor_config)
        self.sensor_w = opt.get('sensor_w', SENSOR_W)
        self.sensor_h = opt.get('sensor_h', SENSOR_H)

        # ---- Edge PSF filter (for validation) ----
        self.psf_edge_threshold = opt.get('psf_edge_threshold', 0)
        if self.psf_edge_threshold > 0 and not self.is_train:
            dist_left   = self.psf_centers[:, 0]
            dist_right  = self.sensor_w - self.psf_centers[:, 0]
            dist_top    = self.psf_centers[:, 1]
            dist_bottom = self.sensor_h - self.psf_centers[:, 1]
            edge_mask = (
                np.minimum(np.minimum(dist_left, dist_right),
                           np.minimum(dist_top, dist_bottom))
                < self.psf_edge_threshold
            )
            self.psf_edge_pool = np.where(edge_mask)[0].tolist()
            if int(os.environ.get('RANK', '0')) == 0:
                print(f'  [DIV2KPSFDataset] Edge PSF pool: {len(self.psf_edge_pool)} / '
                      f'{len(self.psf_centers)} (threshold={self.psf_edge_threshold})')
        else:
            self.psf_edge_pool = None

        # ---- Settings ----
        self.gt_size = opt.get('gt_size', 256)
        self.use_flip = opt.get('use_flip', True)
        self.use_rot = opt.get('use_rot', True)
        self.use_xy = opt.get('use_xy', True)

        xy_info = '5ch (RGB+XY)' if self.use_xy else '3ch (RGB)'
        if int(os.environ.get('RANK', '0')) == 0:
            print(f'  [DIV2KPSFDataset] {len(self.gt_paths)} images | {len(self.psf_kernels)} PSF kernels | '
                  f'phase={self.phase} | gt_size={self.gt_size} | '
                  f'sensor={self.sensor_w}x{self.sensor_h} | lq={xy_info}')

    def __len__(self):
        return len(self.gt_paths)

    def _map_offset_to_sensor(self, offset_x, offset_y, img_w, img_h):
        """Map image pixel offset to sensor coordinate.

        Scales proportionally: image (0..img_w-1) → sensor (0..sensor_w-1).
        """
        sensor_x = offset_x / max(img_w - 1, 1) * (self.sensor_w - 1)
        sensor_y = offset_y / max(img_h - 1, 1) * (self.sensor_h - 1)
        return sensor_x, sensor_y

    def _find_nearest_psf(self, offset_x, offset_y, img_w, img_h):
        """Find index of PSF kernel nearest to the crop offset."""
        if self.opt.get('psf_at_center', False):
            offset_x += (self.gt_size - 1) / 2
            offset_y += (self.gt_size - 1) / 2
        sx, sy = self._map_offset_to_sensor(offset_x, offset_y, img_w, img_h)
        dists = np.sum((self.psf_centers - [sx, sy]) ** 2, axis=1)
        return int(np.argmin(dists))

    def _sample_edge_crop(self, img_w, img_h):
        """Sample a crop position in a sensor edge strip."""
        max_top = img_h - self.gt_size
        max_left = img_w - self.gt_size
        max_sensor_x = self._map_offset_to_sensor(
            max_left, 0, img_w, img_h)[0]
        max_sensor_y = self._map_offset_to_sensor(
            0, max_top, img_w, img_h)[1]
        threshold = self.psf_edge_threshold

        side = random.choice(('left', 'right', 'top', 'bottom'))
        if side == 'left':
            sensor_x = random.uniform(0, min(threshold, max_sensor_x))
            sensor_y = random.uniform(0, max_sensor_y)
        elif side == 'right':
            sensor_x = random.uniform(
                max(0, max_sensor_x - threshold), max_sensor_x)
            sensor_y = random.uniform(0, max_sensor_y)
        elif side == 'top':
            sensor_x = random.uniform(0, max_sensor_x)
            sensor_y = random.uniform(0, min(threshold, max_sensor_y))
        else:
            sensor_x = random.uniform(0, max_sensor_x)
            sensor_y = random.uniform(
                max(0, max_sensor_y - threshold), max_sensor_y)

        left = int(round(sensor_x / max(self.sensor_w - 1, 1) *
                         max(img_w - 1, 1)))
        top = int(round(sensor_y / max(self.sensor_h - 1, 1) *
                        max(img_h - 1, 1)))
        left = int(np.clip(left, 0, max_left))
        top = int(np.clip(top, 0, max_top))
        psf_idx = self._find_nearest_psf(left, top, img_w, img_h)
        return top, left, psf_idx

    @staticmethod
    def _psf_convolve_rgb(image, psf):
        """Per-channel PSF convolution in RGB domain.

        Uses scipy.ndimage.convolve with mode='reflect' (≈ symmetric / 'symm').
        """
        image = np.ascontiguousarray(image, dtype=np.float64)
        psf = np.ascontiguousarray(psf, dtype=np.float64)
        convolved = np.zeros_like(image)
        for ch in range(3):
            convolved[:, :, ch] = convolve(
                image[:, :, ch], psf[:, :, ch], mode='reflect')
        return convolved.astype(np.float32)

    def _make_xy_grid(self, h, w, sensor_x, sensor_y, step_x, step_y):
        """Create XY coordinate grid using global sensor coordinates.

        Each pixel's (x, y) encodes its absolute position on the sensor,
        normalized to [-1, 1] by sensor dimensions.

        Args:
            h, w: patch height and width
            sensor_x, sensor_y: top-left corner of the patch in sensor coordinates
            step_x, step_y: sensor pixel size of one image pixel (= sensor_w / img_w)

        Returns:
            (H, W, 2) float32 array, x and y both in [-1, 1].
        """
        xs = sensor_x + np.arange(w, dtype=np.float32) * step_x
        ys = sensor_y + np.arange(h, dtype=np.float32) * step_y
        xs_norm = xs / (self.sensor_w - 1) * 2.0 - 1.0
        ys_norm = ys / (self.sensor_h - 1) * 2.0 - 1.0
        xx, yy = np.meshgrid(xs_norm, ys_norm)
        return np.stack([xx, yy], axis=2)

    def __getitem__(self, index):
        gt_path = self.gt_paths[index]

        # ---- 1. Load GT, BGR → RGB ----
        img_gt = cv2.imread(gt_path)
        if img_gt is None:
            raise IOError(f"Failed to read image: {gt_path}")
        img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h_img, w_img = img_gt.shape[:2]

        # ---- 2. Pad if smaller than gt_size ----
        h_pad = max(0, self.gt_size - h_img)
        w_pad = max(0, self.gt_size - w_img)
        if h_pad > 0 or w_pad > 0:
            img_gt = cv2.copyMakeBorder(
                img_gt, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
            h_img, w_img = img_gt.shape[:2]

        # ---- 3. Geometric augmentation BEFORE degradation ----
        # Flip/rotate the full image first; PSF selection, convolution and XY
        # are then all derived from the augmented crop position.
        if self.is_train and (self.use_flip or self.use_rot):
            hflip = self.use_flip and random.random() < 0.5
            vflip = self.use_rot and random.random() < 0.5
            rot90 = self.use_rot and random.random() < 0.5
            if hflip:
                img_gt = img_gt[:, ::-1, :].copy()
            if vflip:
                img_gt = img_gt[::-1, :, :].copy()
            if rot90:
                img_gt = img_gt.transpose(1, 0, 2).copy()
            h_img, w_img = img_gt.shape[:2]

        # ---- 4. Crop + select PSF (in the augmented image) ----
        if self.is_train:
            top = random.randint(0, h_img - self.gt_size)
            left = random.randint(0, w_img - self.gt_size)
            psf_idx = self._find_nearest_psf(left, top, w_img, h_img)
            psf_xy_top, psf_xy_left = top, left
        elif self.psf_edge_pool is not None:
            top, left, psf_idx = self._sample_edge_crop(w_img, h_img)
            psf_xy_top, psf_xy_left = top, left
        else:
            top = (h_img - self.gt_size) // 2
            left = (w_img - self.gt_size) // 2
            seed = self.opt.get('eval_seed')
            rng = random.Random(seed + index) if seed is not None else random
            rand_top = rng.randint(0, h_img - self.gt_size)
            rand_left = rng.randint(0, w_img - self.gt_size)
            if seed is not None:
                # Keep the sampled GT crop, XY grid and PSF on the same footprint.
                top, left = rand_top, rand_left
            psf_idx = self._find_nearest_psf(rand_left, rand_top, w_img, h_img)
            psf_xy_top, psf_xy_left = rand_top, rand_left

        img_gt = img_gt[top:top + self.gt_size, left:left + self.gt_size, :].copy()

        # ---- 5. PSF convolution: augmented GT → LQ (RGB domain) ----
        psf = self.psf_kernels[psf_idx]
        noise_variance = None
        if self.psf_degradation:
            seed = None if self.is_train else self.opt.get('eval_seed', 42) + index
            img_gt, img_lq, psf, noise_variance = synthesize_psf_observation(
                img_gt, psf, self._psf_convolve_rgb, self.psf_degradation, seed)
        else:
            img_lq = self._psf_convolve_rgb(img_gt, psf)
            img_lq = np.clip(img_lq, 0.0, 1.0)

            # ---- 5.5 Sensor noise (Poisson-Gaussian), sampled per patch ----
            img_lq = apply_noise(img_lq, sample_noise_params(self.opt))

        # ---- 6. XY channel handling ----
        if self.use_xy:
            step_x = self.sensor_w / w_img
            step_y = self.sensor_h / h_img
            if self.opt.get('psf_at_center', False):
                step_x = (self.sensor_w - 1) / max(w_img - 1, 1)
                step_y = (self.sensor_h - 1) / max(h_img - 1, 1)
            sensor_x, sensor_y = self._map_offset_to_sensor(
                psf_xy_left, psf_xy_top, w_img, h_img)
            xy_grid = self._make_xy_grid(self.gt_size, self.gt_size,
                                          sensor_x, sensor_y, step_x, step_y)

            # Stack LQ + XY → (H, W, 5)
            img_lq = np.concatenate([img_lq, xy_grid], axis=2)

        # ---- 7. Convert to tensor (already RGB, no BGR→RGB needed) ----
        img_gt_t = img2tensor(img_gt, bgr2rgb=False, float32=True)   # (3, H, W)
        img_lq_t = img2tensor(img_lq, bgr2rgb=False, float32=True)   # (3|5, H, W)
        kernel_t = torch.from_numpy(psf.transpose(2, 0, 1)).float()  # (3, 31, 31)

        extra = {}
        if self.is_train and noise_variance is not None:
            extra['noise_variance'] = img2tensor(noise_variance, bgr2rgb=False, float32=True)
        return {
            **extra,
            'lq': img_lq_t,
            'gt': img_gt_t,
            'lq_path': gt_path,
            'gt_path': gt_path,
            'psf_cx': int(self.psf_centers[psf_idx][0]),
            'psf_cy': int(self.psf_centers[psf_idx][1]),
            'kernel': kernel_t,
        }
