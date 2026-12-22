
"""Plan and fuse NAFNet tiles conditioned on spatially calibrated RGB PSFs."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.ndimage import shift
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class TilingOptions:
    strategy: str = 'adaptive'
    min_tile_size: int = 256
    max_tile_size: int = 512
    context_width: int = 16
    blend_width: int = 16
    max_padded_pixels: int = 576**2
    split_threshold: float = 0.32
    split_rule: str = 'gain'
    shape_weight: float = 0.5
    measure_overlap: bool = True

    def __post_init__(self):
        if self.strategy not in {'fixed', 'checkerboard', 'adaptive'}:
            raise ValueError('Unknown tiling strategy')
        if self.split_rule not in {'gain', 'error'}:
            raise ValueError('split_rule must be gain or error')
        if (self.min_tile_size < 1 or self.max_tile_size < self.min_tile_size
                or self.max_tile_size % self.min_tile_size):
            raise ValueError('max_tile_size must be a multiple of min_tile_size')
        if min(self.context_width, self.blend_width) < 0:
            raise ValueError('Context and blend widths must be nonnegative')
        if self.max_padded_pixels < 1:
            raise ValueError('max_padded_pixels must be positive')
        if not np.isfinite(self.split_threshold) or self.split_threshold < 0:
            raise ValueError('split_threshold must be finite and nonnegative')
        if not 0 <= self.shape_weight <= 1:
            raise ValueError('shape_weight must be in [0, 1]')


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    right: int
    bottom: int

    @property
    def area(self):
        return (self.right - self.x) * (self.bottom - self.y)

    @property
    def center(self):
        return ((self.x + self.right - 1) / 2,
                (self.y + self.bottom - 1) / 2)

    @property
    def slices(self):
        return np.s_[self.y:self.bottom, self.x:self.right]

    def slices_in(self, parent):
        return np.s_[self.y-parent.y:self.bottom-parent.y,
                     self.x-parent.x:self.right-parent.x]

    def expanded(self, margin, width, height):
        return Rect(max(0, self.x - margin), max(0, self.y - margin),
                    min(width, self.right + margin),
                    min(height, self.bottom + margin))

    def overlap(self, other):
        rect = Rect(max(self.x, other.x), max(self.y, other.y),
                    min(self.right, other.right),
                    min(self.bottom, other.bottom))
        if rect.x < rect.right and rect.y < rect.bottom:
            return rect
        return None

    def grid(self, size):
        for y in range(self.y, self.bottom, size):
            for x in range(self.x, self.right, size):
                yield Rect(x, y, min(self.right, x + size),
                           min(self.bottom, y + size))


@dataclass(frozen=True)
class Tile:
    core: Rect
    valid: Rect
    read: Rect
    psf_index: int
    error: float
    shape_error: float
    shift_error: float
    padded_pixels: int


class PSFField:
    """Nearest-calibration field and pairwise shape/chromatic differences."""

    def __init__(self, bank):
        if not bank or any(entry['cx'] is None or entry['cy'] is None
                           for entry in bank):
            raise ValueError('Tiled inference requires position-tagged RGB PSFs')
        self.coords = np.array([[entry['cx'], entry['cy']] for entry in bank],
                               dtype=np.float64)
        if len(np.unique(self.coords, axis=0)) != len(bank):
            raise ValueError('PSF calibration positions must be unique')
        psfs = np.asarray([entry['psf'] for entry in bank], dtype=np.float64)
        if psfs.ndim != 4 or psfs.shape[-1] != 3:
            raise ValueError('PSF bank must have equally sized RGB kernels')
        if not np.isfinite(psfs).all() or (psfs < 0).any():
            raise ValueError('PSF kernels must be finite and nonnegative')
        kernels = psfs.transpose(0, 3, 1, 2)
        mass = kernels.sum(axis=(-2, -1), keepdims=True)
        if (mass <= 0).any():
            raise ValueError('Each PSF channel must have positive mass')
        kernels /= mass

        height, width = kernels.shape[-2:]
        y, x = np.mgrid[:height, :width]
        centroids = np.stack(
            ((kernels * (x - (width - 1) / 2)).sum((-2, -1)),
             (kernels * (y - (height - 1) / 2)).sum((-2, -1))), axis=-1)
        relative = centroids[:, [0, 2]] - centroids[:, 1:2]
        centered = np.empty_like(kernels)
        for i, (kernel, centers) in enumerate(zip(kernels, centroids)):
            for channel, (values, (cx, cy)) in enumerate(zip(kernel, centers)):
                centered[i, channel] = shift(values, (-cy, -cx), order=1,
                                             mode='constant')
        mass = centered.sum(axis=(-2, -1), keepdims=True)
        if (mass <= 0).any():
            raise ValueError('PSF lost all mass during centering')
        centered /= mass
        shape = np.zeros((len(bank), len(bank)))
        for channel in centered.transpose(1, 0, 2, 3):
            vectors = channel.reshape(len(bank), -1)
            shape += cdist(vectors, vectors, 'cityblock') / 6
        chromatic = np.maximum(cdist(relative[:, 0], relative[:, 0]),
                               cdist(relative[:, 1], relative[:, 1]))

        spacing = cdist(self.coords, self.coords, 'sqeuclidean')
        np.fill_diagonal(spacing, np.inf)
        nearest = spacing.argmin(axis=1)
        self.shape_scale = self._scale(shape, nearest)
        self.shift_scale = self._scale(chromatic, nearest)
        self.shape = shape / self.shape_scale
        self.chromatic = chromatic / self.shift_scale
        self.tree = cKDTree(self.coords)

    @staticmethod
    def _scale(distance, nearest):
        median = np.median(distance[np.arange(len(nearest)), nearest])
        if median > 0:
            return float(median)
        positive = distance[distance > 0]
        return float(np.median(positive)) if positive.size else 1.0

    def nearest(self, x, y):
        return int(np.square(self.coords - (x, y)).sum(axis=1).argmin())

    def labels(self, xs, ys):
        size = len(self.coords)
        dtype = np.min_scalar_type(size - 1)
        if size == 1:
            return np.zeros((len(ys), len(xs)), dtype=dtype)
        labels = np.empty((len(ys), len(xs)), dtype=dtype)
        # Limit temporary memory for full-resolution sensor images.
        batch_rows = max(1, 250_000 // len(xs))
        for top in range(0, len(ys), batch_rows):
            positions = np.stack(np.meshgrid(xs, ys[top:top+batch_rows]), -1)
            distances, ids = self.tree.query(positions, k=2)
            block = ids[..., 0]
            row, col = np.where(distances[..., 0] == distances[..., 1])
            for r, c in zip(row, col):
                block[r, c] = self.nearest(*positions[r, c])
            labels[top:top+len(positions)] = block
        return labels


def plan_tiles(field, width, height, sensor_size, padder, options):
    """Select core sizes based on PSF mismatch and padded input area."""
    x_scale = (sensor_size[0] - 1) / max(width - 1, 1)
    y_scale = (sensor_size[1] - 1) / max(height - 1, 1)
    labels = field.labels(np.arange(width) * x_scale,
                          np.arange(height) * y_scale)
    weight = options.shape_weight

    @lru_cache(maxsize=None)
    def describe(core):
        cx, cy = core.center
        index = field.nearest(cx * x_scale, cy * y_scale)
        counts = np.bincount(labels[core.slices].ravel(),
                             minlength=len(field.coords))
        shape_error = float(field.shape[index] @ counts / core.area)
        shift_error = float(field.chromatic[index] @ counts / core.area)
        error = weight * shape_error + (1 - weight) * shift_error
        valid = core.expanded(options.blend_width, width, height)
        read = valid.expanded(options.context_width, width, height)
        padded_w = ((read.right - read.x + padder - 1) // padder) * padder
        padded_h = ((read.bottom - read.y + padder - 1) // padder) * padder
        return Tile(core, valid, read, index, error, shape_error, shift_error,
                    padded_w * padded_h)

    def subdivide(rect, grid_size):
        tile = describe(rect)
        if tile.padded_pixels <= options.max_padded_pixels:
            return [tile]
        if grid_size <= options.min_tile_size:
            raise ValueError(
                f'Minimum core {rect} with halo needs {tile.padded_pixels} '
                f'padded pixels, exceeding {options.max_padded_pixels}. '
                'Increase max_padded_pixels or reduce min_tile_size.')
        return [part for child in rect.grid(options.min_tile_size)
                for part in subdivide(child, options.min_tile_size)]

    tiles = []
    for core in Rect(0, 0, width, height).grid(options.max_tile_size):
        if options.strategy == 'fixed':
            tiles.extend(subdivide(core, options.max_tile_size))
            continue
        parent = describe(core)
        if parent.padded_pixels > options.max_padded_pixels:
            tiles.extend(subdivide(core, options.max_tile_size))
            continue
        children = list(core.grid(options.min_tile_size))
        if len(children) == 1:
            tiles.append(parent)
            continue
        if options.strategy == 'checkerboard':
            coarse_x = core.x // options.max_tile_size
            coarse_y = core.y // options.max_tile_size
            split = (coarse_x + coarse_y) % 2 == 0
        else:
            score = parent.error
            if options.split_rule == 'gain':
                score -= sum(describe(child).error * child.area
                             for child in children) / core.area
            split = score > options.split_threshold
        tiles.extend(map(describe, children) if split else [parent])
    return sorted(tiles, key=lambda tile: (tile.valid.y, tile.valid.x))


def _axis_weights(start, stop, core_start, core_stop, length, margin):
    weights = np.ones(stop - start, dtype=np.float32)
    if margin:
        pixels = np.arange(start, stop, dtype=np.float32) + 0.5
        if core_start:
            t = np.clip((pixels - (core_start - margin)) / (2 * margin), 0, 1)
            weights *= 0.5 - 0.5 * np.cos(np.pi * t)
        if core_stop < length:
            t = np.clip((pixels - (core_stop - margin)) / (2 * margin), 0, 1)
            weights *= 0.5 + 0.5 * np.cos(np.pi * t)
    return weights


def fuse_tiles(tiles, width, height, channels, options, infer_tile):
    """Blend valid predictions and measure pairwise disagreement before fusion."""
    result = np.zeros((height, width, channels), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    active = []
    error_sum = 0.0
    pairs = 0
    paired_pixels = 0
    diagnostics_seconds = 0.0
    for tile in tiles:
        pred = infer_tile(tile)
        valid, core = tile.valid, tile.core
        pred = pred[valid.slices_in(tile.read)]
        if options.measure_overlap:
            start = perf_counter()
            active = [(region, previous) for region, previous in active
                      if region.bottom > valid.y]
            for region, previous in active:
                overlap = valid.overlap(region)
                if overlap is not None:
                    diffs = (pred[overlap.slices_in(valid)]
                             - previous[overlap.slices_in(region)])
                    error_sum += np.abs(diffs).sum(dtype=np.float64)
                    paired_pixels += overlap.area
                    pairs += 1
            active.append((valid, pred.copy()))
            diagnostics_seconds += perf_counter() - start

        blend = options.blend_width
        wx = _axis_weights(valid.x, valid.right, core.x, core.right,
                           width, blend)
        wy = _axis_weights(valid.y, valid.bottom, core.y, core.bottom,
                           height, blend)
        weights = wy[:, None] * wx[None, :]
        result[valid.slices] += pred * weights[..., None]
        weight_sum[valid.slices] += weights

    result /= weight_sum[..., None]
    area = width * height
    input_pixels = sum(tile.read.area for tile in tiles)
    padded_pixels = sum(tile.padded_pixels for tile in tiles)
    stats = {
        'tile_count': len(tiles),
        'input_pixels': input_pixels,
        'padded_pixels': padded_pixels,
        'max_tile_padded_pixels': max(tile.padded_pixels for tile in tiles),
        'extra_input_ratio': input_pixels / area - 1,
        'extra_padded_ratio': padded_pixels / area - 1,
        'mean_psf_error': sum(tile.error * tile.core.area
                              for tile in tiles) / area,
        'mean_psf_shape_error': sum(tile.shape_error * tile.core.area
                                    for tile in tiles) / area,
        'mean_psf_shift_error': sum(tile.shift_error * tile.core.area
                                    for tile in tiles) / area,
        'overlap_pairs': pairs if options.measure_overlap else None,
        'overlap_paired_pixels': (paired_pixels if options.measure_overlap
                                  else None),
        'overlap_mae': (float(error_sum / (channels * paired_pixels))
                        if paired_pixels else None),
        'overlap_diagnostics_seconds': diagnostics_seconds,
    }
    return result, stats
