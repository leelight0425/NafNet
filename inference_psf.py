"""Single-image inference for the NAFNet PSF variants.

Examples:
    # PSF ablations, using the checkpoint and optical bank from the test YAML
    python inference_psf.py --opt options/test/DIV2K/PSF_Ablation/G_rgb_shift_film.yml --input blurry.png --output deblur.png

    # Base RGB model (no XY, no PSF encoder)
    python inference_psf.py --mode base --input blurry.png \
        --output deblur.png --model checkpoint.pth

    # RGB + XY model
    python inference_psf.py --mode rgb_xy --input blurry.png \
        --output deblur.png --model checkpoint.pth

    # RGB PSF-encoder model with a known kernel
    python inference_psf.py --mode rgb_psfenc --input blurry.png \
        --psf path/to/kernel.npz --output deblur.png --model checkpoint.pth

    # Gray PSF-encoder model with a known kernel
    python inference_psf.py --mode gray_psfenc --input blurry.png \
        --psf path/to/kernel.npz --output deblur.png --model checkpoint.pth

    # Select a position-dependent kernel for each tile of a real photo
    python inference_psf.py --mode gray_psfenc --input blurry.png \
        --psf_dir npz_07131 --output deblur.png \
        --model checkpoint.pth
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basicsr.models.archs.NAFNet_arch import NAFNet, NAFNetLocal
from sensor_config import SENSOR_W, SENSOR_H
from basicsr.models.archs import define_network
from basicsr.utils.options import parse
from basicsr.utils.psf_ops import linear_to_srgb, srgb_to_linear


def make_xy_grid(h, w, top, left, img_h, img_w):
    """Generate a normalized XY grid in the global sensor coordinate system."""
    step_x = SENSOR_W / img_w
    step_y = SENSOR_H / img_h
    xs = (left / max(img_w - 1, 1) * (SENSOR_W - 1) +
          np.arange(w) * step_x)
    ys = (top / max(img_h - 1, 1) * (SENSOR_H - 1) +
          np.arange(h) * step_y)
    xs_norm = xs / (SENSOR_W - 1) * 2.0 - 1.0
    ys_norm = ys / (SENSOR_H - 1) * 2.0 - 1.0
    xx, yy = np.meshgrid(xs_norm.astype(np.float32),
                         ys_norm.astype(np.float32))
    return np.stack([xx, yy], axis=2)


def load_psf(psf_path, mode):
    """Load an NPZ PSF and return it as HWC float32 data."""
    data = np.load(str(psf_path))
    psf = data['psf'].astype(np.float32)
    if psf.ndim == 2:
        psf = psf[:, :, None]
    if mode == 'gray_psfenc':
        psf = psf.mean(axis=2, keepdims=True)
    cx = int(data['cx']) if 'cx' in data else None
    cy = int(data['cy']) if 'cy' in data else None
    return psf, cx, cy


def make_psf_entry(psf_path, mode):
    psf, cx, cy = load_psf(psf_path, mode)
    kernel = None
    if mode in ('gray_psfenc', 'rgb_psfenc'):
        kernel = torch.from_numpy(psf.transpose(2, 0, 1)).float()
    return {
        'path': str(psf_path),
        'psf': psf,
        'kernel': kernel,
        'cx': cx,
        'cy': cy,
    }


def load_psf_bank(psf_dir, mode):
    """Load all position-tagged PSFs from a directory."""
    npz_files = sorted(Path(psf_dir).glob('*.npz'))
    if not npz_files:
        raise FileNotFoundError(f'No .npz files found in {psf_dir}')
    return [make_psf_entry(path, mode) for path in npz_files]


def select_psf(psf_bank, top, left, img_h, img_w, sensor_size=(SENSOR_W, SENSOR_H)):
    """Select the PSF nearest to a tile's top-left sensor position."""
    sensor_x = left / max(img_w - 1, 1) * (sensor_size[0] - 1)
    sensor_y = top / max(img_h - 1, 1) * (sensor_size[1] - 1)
    distances = [
        (entry['cx'] - sensor_x)**2 + (entry['cy'] - sensor_y)**2
        for entry in psf_bank
    ]
    return psf_bank[int(np.argmin(distances))]


def load_model(model_path,
               mode,
               width=64,
               device='cpu',
               network='local', network_opt=None):
    """Load a checkpoint with architecture settings matching the mode."""
    if network_opt is not None:
        net = define_network(dict(network_opt))
    else:
        if mode == 'gray_psfenc':
            img_channel, out_channel, kernel_channels = 1, 1, 16
        elif mode == 'rgb_psfenc':
            img_channel, out_channel, kernel_channels = 3, 3, 16
        elif mode == 'base':
            img_channel, out_channel, kernel_channels = 3, 3, 0
        else:  # rgb_xy
            img_channel, out_channel, kernel_channels = 5, 3, 0

        net_cls = NAFNetLocal if network == 'local' else NAFNet
        net = net_cls(
            img_channel=img_channel,
            out_channel=out_channel,
            kernel_channels=kernel_channels,
            width=width,
            enc_blk_nums=[1, 1, 1, 28],
            middle_blk_num=1,
            dec_blk_nums=[1, 1, 1, 1])

    try:
        checkpoint = torch.load(
            model_path, map_location=device, weights_only=True)
    except TypeError:
        # PyTorch 1.11 does not have the weights_only argument.
        checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict):
        if 'params' in checkpoint:
            state_dict = checkpoint['params']
        elif 'params_ema' in checkpoint:
            state_dict = checkpoint['params_ema']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    net.load_state_dict(state_dict, strict=True)
    net.to(device)
    net.eval()
    print(f'Model loaded: {model_path}, params: '
          f'{sum(p.numel() for p in net.parameters()):,}')
    return net


def _prediction_to_uint8(prediction, linear_rgb):
    prediction = np.clip(prediction, 0, 1)
    if linear_rgb:
        prediction = linear_to_srgb(prediction)
    return (prediction * 255).round().astype(np.uint8)


def process_tile(net,
                 tile,
                 top,
                 left,
                 img_h,
                 img_w,
                 device,
                 mode,
                 kernel=None, linear_rgb=False, input_domain="srgb",
                 *, as_float=False, core_center=None):
    """Run one tile, optionally retaining floating-point model output."""
    h, w = tile.shape[:2]
    if mode == 'gray_psfenc':
        if tile.ndim == 3:
            tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        lq = tile.astype(np.float32)[..., None] / 255.0
    elif getattr(net, 'condition', None) is not None:
        lq = tile.astype(np.float32) / 255.0
        if net.condition.needs_xy:
            xs = 2 * (left + np.arange(w, dtype=np.float32)) / max(img_w - 1, 1) - 1
            ys = 2 * (top + np.arange(h, dtype=np.float32)) / max(img_h - 1, 1) - 1
            lq = np.concatenate((lq, np.stack(np.meshgrid(xs, ys), axis=2)), axis=2)
    elif mode in ('base', 'rgb_psfenc'):
        lq = tile.astype(np.float32) / 255.0
    else:  # rgb_xy
        xy = make_xy_grid(h, w, top, left, img_h, img_w)
        lq = np.concatenate([
            tile.astype(np.float32) / 255.0, xy
        ], axis=2)

    if linear_rgb and input_domain == 'srgb':
        lq[:, :, :3] = srgb_to_linear(lq[:, :, :3])
    lq_t = torch.from_numpy(lq.transpose(2, 0, 1)).unsqueeze(0).to(device)
    kwargs = {}
    if kernel is not None:
        kwargs['kernel'] = kernel.unsqueeze(0).to(device)

    condition = getattr(net, 'condition', None)
    if core_center is not None and getattr(condition, 'use_position', False):
        cx, cy = core_center
        kwargs['position'] = lq_t.new_tensor(
            [[2 * cx / max(img_w - 1, 1) - 1,
              2 * cy / max(img_h - 1, 1) - 1]])

    with torch.no_grad():
        pred = net(lq_t, **kwargs)

    pred_np = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    return pred_np if as_float else _prediction_to_uint8(pred_np, linear_rgb)


def _inference_core_tiles(net, image, device, mode, psf_bank, sensor_size,
                          linear_rgb, input_domain, options, stats):
    from basicsr.utils.psf_tiling import PSFField, fuse_tiles, plan_tiles

    if not isinstance(net, NAFNet):
        raise ValueError('Core tiling requires a NAFNet backbone')
    if mode != 'rgb_psfenc':
        raise ValueError('Core tiling requires RGB PSF-conditioned inference')

    height, width = image.shape[:2]
    start = time.perf_counter()
    field = PSFField(psf_bank)
    tiles = plan_tiles(field, width, height, sensor_size, net.padder_size,
                       options)
    planning_seconds = time.perf_counter() - start

    def infer_tile(tile):
        read = tile.read
        return process_tile(
            net, image[read.slices], read.y, read.x, height, width, device,
            mode, psf_bank[tile.psf_index]['kernel'], linear_rgb, input_domain,
            as_float=True, core_center=tile.core.center)

    _sync_device(device)
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    prediction, measurements = fuse_tiles(
        tiles, width, height, net.out_channel, options, infer_tile)
    _sync_device(device)
    elapsed = time.perf_counter() - start
    if stats is not None:
        stats.update(measurements)
        stats.update({
            'strategy': options.strategy,
            'shape_scale': field.shape_scale,
            'chromatic_shift_scale': field.shift_scale,
            'planning_seconds': planning_seconds,
            'restore_fuse_seconds': max(
                elapsed - stats['overlap_diagnostics_seconds'], 0.0),
            'peak_cuda_allocated_mib': (
                torch.cuda.max_memory_allocated(device) / 1024**2
                if torch.device(device).type == 'cuda' else None),
        })
    return _prediction_to_uint8(prediction, linear_rgb)


def inference_full(net,
                   image,
                   device,
                   mode,
                   fixed_psf=None,
                   psf_bank=None,
                   simulate_blur=False,
                   tile_size=None,
                   sensor_size=(SENSOR_W, SENSOR_H),
                   psf_at_center=False,
                   linear_rgb=False,
                   input_domain="srgb",
                   *,
                   tiling_options=None,
                   tiling_stats=None):
    """Run full-image inference with optional overlapping tiles."""
    if tiling_options is not None:
        if fixed_psf is not None:
            raise ValueError('Core tiling requires a spatial PSF bank')
        return _inference_core_tiles(
            net, image, torch.device(device), mode, psf_bank, sensor_size,
            linear_rgb, input_domain, tiling_options, tiling_stats)

    h_img, w_img = image.shape[:2]
    out_channels = 1 if mode == 'gray_psfenc' else 3

    if tile_size is None:
        tile_size = 256

    def run_tile(tile, top, left):
        if fixed_psf is not None:
            psf_entry = fixed_psf
        elif psf_bank is not None:
            y, x = top, left
            if psf_at_center:
                y += (tile.shape[0] - 1) / 2
                x += (tile.shape[1] - 1) / 2
            psf_entry = select_psf(psf_bank, y, x, h_img, w_img, sensor_size)
        else:
            psf_entry = None

        kernel = psf_entry['kernel'] if psf_entry is not None else None
        return process_tile(net, tile, top, left, h_img, w_img, device,
                            mode, kernel, linear_rgb, input_domain)

    if tile_size is None or (h_img <= tile_size and w_img <= tile_size):
        return run_tile(image, 0, 0)

    result = np.zeros((h_img, w_img, out_channels), dtype=np.float32)
    count = np.zeros((h_img, w_img, 1), dtype=np.float32)
    overlap = max(tile_size // 4, 1)
    stride = max(tile_size - overlap, 1)

    for y_start in range(0, h_img, stride):
        for x_start in range(0, w_img, stride):
            x_end = min(x_start + tile_size, w_img)
            y_end = min(y_start + tile_size, h_img)
            x = max(0, x_end - tile_size) if x_end == w_img else x_start
            y = max(0, y_end - tile_size) if y_end == h_img else y_start

            tile = image[y:y + tile_size, x:x + tile_size]
            pred = run_tile(tile, y, x)
            result[y:y + tile_size, x:x + tile_size] += pred.astype(
                np.float32)
            count[y:y + tile_size, x:x + tile_size] += 1.0

    return (result / count).round().clip(0, 255).astype(np.uint8)


CFA_TO_CV2 = {
    'RGGB': cv2.COLOR_BayerRGGB2RGB,
    'GRBG': cv2.COLOR_BayerGRBG2RGB,
    'BGGR': cv2.COLOR_BayerBGGR2RGB,
    'GBRG': cv2.COLOR_BayerGBRG2RGB,
}


def wb_gain_grid(cfa, gains):
    """Per-CFA-position 2x2 gain mask from RGGB-order gains (R, G1, G2, B)."""
    g_r, g_g1, g_g2, g_b = gains
    g_g = (g_g1 + g_g2) / 2.0
    if cfa == 'RGGB':
        return np.array([[g_r, g_g], [g_g, g_b]], dtype=np.float32)
    if cfa == 'GBRG':
        return np.array([[g_g, g_b], [g_r, g_g]], dtype=np.float32)
    if cfa == 'GRBG':
        return np.array([[g_g, g_r], [g_b, g_g]], dtype=np.float32)
    return np.array([[g_b, g_g], [g_g, g_r]], dtype=np.float32)  # BGGR


def _looks_like_bayer(arr):
    """Heuristic: a Bayer CFA has strong checkerboard structure, so the
    correlation between adjacent pixels (shift-1) is much lower than the
    correlation between same-color pixels (shift-2)."""
    if arr.size < 8:
        return False
    a = arr[::8].ravel().astype(np.float64)
    c1 = np.corrcoef(a[:-1], a[1:])[0, 1]
    c2 = np.corrcoef(a[:-2], a[2:])[0, 1]
    return c2 > c1 + 0.05


def _normalize_raw_array(arr, mode, cfa, black_level, white_level,
                         input_format='auto', wb_gains=None):
    """Convert an array loaded from .npy/.npz into an HWC uint8 image.

    - 2D integer array -> bayer raw: black/white normalization, optional
      white balance (RGGB-order gains), then demosaic to RGB (CFA pattern
      configurable via `cfa`).
    - 2D float array  -> bayer if `input_format=bayer` or auto-detected
      (checkerboard structure), otherwise treated as a gray image in [0, 1].
    - 3D array        -> RGB(A)/single-channel image, float [0,1] or integer.
    """
    if arr.ndim == 2:
        is_bayer = (input_format == 'bayer'
                    or (input_format == 'auto'
                        and (arr.dtype.kind in 'iu' or _looks_like_bayer(arr))))
        if is_bayer:
            if arr.dtype.kind in 'iu':
                raw = arr.astype(np.float32)
                raw = (raw - black_level) / max(white_level - black_level,
                                                1e-6)
            else:
                raw = arr.astype(np.float32)
                if raw.size > 0 and raw.max() > 1.5:
                    raw = (raw - black_level) / max(
                        white_level - black_level, 1e-6)
            raw = np.clip(raw, 0.0, 1.0)
            if wb_gains is not None:
                mask = wb_gain_grid(cfa, wb_gains)
                h, w = raw.shape
                raw = raw * np.tile(mask,
                                    (h // 2 + 1, w // 2 + 1))[:h, :w]
                raw = np.clip(raw, 0.0, 1.0)
                print(f'  white balance applied: {wb_gains}')
            bayer = (raw * 255.0).round().astype(np.uint8)
            if bayer.shape[0] % 2 or bayer.shape[1] % 2:
                raise IOError(
                    f'Bayer array must have even dimensions, got {bayer.shape}'
                )
            print(f'  bayer raw ({arr.dtype}, {cfa}) -> RGB demosaic')
            return cv2.cvtColor(bayer, CFA_TO_CV2[cfa])
        gray = np.clip(arr.astype(np.float32), 0.0, 1.0)
        if mode == 'gray_psfenc':
            return (gray * 255.0).round().astype(np.uint8)
        rgb = np.stack([gray] * 3, axis=2)
        return (rgb * 255.0).round().astype(np.uint8)

    if arr.ndim == 3:
        if arr.shape[2] not in (1, 3, 4):
            raise IOError(f'Unsupported channel count {arr.shape[2]}')
        if arr.dtype.kind in 'iu':
            info = np.iinfo(arr.dtype)
            arr = arr.astype(np.float32) / max(info.max, 1) * 255.0
        else:
            arr = arr.astype(np.float32)
            if arr.size > 0 and arr.max() <= 1.0:
                arr = arr * 255.0
        arr = np.clip(arr, 0, 255)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
            if mode != 'gray_psfenc':
                arr = np.stack([arr] * 3, axis=2)
        return arr.round().astype(np.uint8)

    raise IOError(f'Unsupported array shape {arr.shape}')


def load_image_from_array(array_path, mode, cfa, black_level, white_level,
                          input_format='auto', wb_gains=None):
    """Load a .npy/.npz array and convert it to an HWC uint8 image."""
    loader = np.load(str(array_path), allow_pickle=False)
    if isinstance(loader, np.lib.npyio.NpzFile):
        arrays = [v for v in loader.values() if isinstance(v, np.ndarray)]
        loader.close()
        if not arrays:
            raise IOError(f'No arrays found in {array_path}')
        arr = max(arrays, key=lambda a: a.size)
    else:
        arr = loader
    return _normalize_raw_array(arr, mode, cfa, black_level, white_level,
                                input_format, wb_gains)


def load_image(image_path, mode, cfa='GBRG', black_level=0.0,
               white_level=1023.0, input_format='auto', wb_gains=None):
    """Load an image file or an .npy/.npz array; returns HWC uint8 (RGB/gray)."""
    if Path(image_path).suffix.lower() in ('.npy', '.npz'):
        image = load_image_from_array(image_path, mode, cfa, black_level,
                                      white_level, input_format, wb_gains)
    else:
        read_flag = (cv2.IMREAD_GRAYSCALE
                     if mode == 'gray_psfenc' else cv2.IMREAD_COLOR)
        image = cv2.imread(str(image_path), read_flag)
        if image is None:
            raise IOError(f'Cannot read input image: {image_path}')
        if mode != 'gray_psfenc':
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if mode != 'gray_psfenc' and image.ndim == 2:
        image = np.stack([image] * 3, axis=2)
    return image


def _sync_device(device):
    """Block until all GPU work is finished so wall-clock timings are exact."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


MODES = ('base', 'rgb_xy', 'rgb_psfenc', 'gray_psfenc')


def main():
    parser = argparse.ArgumentParser(description='NAFNet-PSF inference')
    parser.add_argument('--opt', '-opt', help='Test or core tiling YAML')
    parser.add_argument(
        '--mode',
        default='base',
        help='Model mode: ' + ', '.join(MODES) +
        ' (hyphen forms rgb-xy / rgb-psfenc / gray-psfenc also accepted)')
    parser.add_argument('--input', type=str, default=r"E:\code\NAFNet\lanscape", help='input image')
    parser.add_argument(
        '--output', type=str, default='real_result', help='output image')
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='checkpoint path; auto-selects a mode-specific experiment')
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument(
        '--network', choices=['local', 'nafnet'], default='local')
    parser.add_argument('--psf', type=str, default=None, help='one PSF .npz')
    parser.add_argument(
        '--psf_dir', type=str, default=None, help='directory of PSF .npz files')
    parser.add_argument('--tile_size', type=int, default=None)
    parser.add_argument('--input-domain', choices=['srgb', 'linear'],
                        help='Input encoding for linear RGB experiment checkpoints')
    parser.add_argument(
        '--cfa',
        choices=['RGGB', 'GRBG', 'BGGR', 'GBRG'],
        default='GBRG',
        help='Bayer CFA pattern of raw arrays (2D integer .npy/.npz)')
    parser.add_argument(
        '--black_level', type=float, default=0.0, help='raw black level')
    parser.add_argument(
        '--white_level',
        type=float,
        default=1023.0,
        help='raw white level, 2^bit_depth-1 (10-bit = 1023)')
    parser.add_argument(
        '--input_format',
        choices=['auto', 'bayer', 'gray'],
        default='bayer',
        help='interpretation of 2D arrays: auto-detect bayer, force bayer, '
        'or force already-gray')
    parser.add_argument(
        '--wb_gains',
        type=str,
        default='18,10,10,16',
        help='RGGB white-balance gains (R,G1,G2,B), comma-separated; '
        'applied to bayer raw before demosaic. Use 1,1,1,1 to disable')
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    network_opt = None
    tiling_options = None
    dataset = {}
    if args.opt:
        opt = parse(args.opt, is_train=False)
        network_opt = opt['network_g']
        condition = network_opt.get('psf_condition')
        if condition is None:
            parser.error('--opt expects a network_g.psf_condition configuration')
        dataset = next(iter(opt['datasets'].values()))
        args.mode = 'rgb_psfenc' if condition.get('enabled', True) else 'base'
        args.model = args.model or opt['path'].get('pretrain_network_g')
        if not args.model:
            parser.error('Use a test YAML with pretrain_network_g or supply --model')
        tiling = dict(opt.get('adaptive_tiling', {}))
        if tiling.pop('enabled', False):
            from basicsr.utils.psf_tiling import TilingOptions

            if args.psf or args.tile_size is not None:
                parser.error('Core tiling uses a PSF bank and YAML tile sizes')
            if not condition.get('enabled', True):
                parser.error('Core tiling requires a PSF-conditioned checkpoint')
            try:
                tiling_options = TilingOptions(**tiling)
            except (TypeError, ValueError) as exc:
                parser.error(f'adaptive_tiling: {exc}')
        elif args.tile_size is None:
            args.tile_size = dataset.get('gt_size', 256)
    args.mode = args.mode.replace('-', '_')
    if args.mode in ('rgb_psfenc', 'gray_psfenc') and not (args.psf or args.psf_dir):
        args.psf_dir = dataset.get('psf_dir', 'npz_07131')
    if args.mode not in MODES:
        parser.error(
            f'Invalid mode: {args.mode} (expected ' + ', '.join(MODES) +
            '; hyphen forms are accepted)')

    try:
        wb_gains = tuple(float(x) for x in args.wb_gains.split(','))
        if len(wb_gains) != 4:
            raise ValueError
    except ValueError:
        parser.error('--wb_gains must be 4 comma-separated floats (R,G1,G2,B)')

    if args.psf is not None and not Path(args.psf).is_file():
        parser.error(f'PSF file does not exist: {args.psf}')
    if args.psf_dir is not None and not Path(args.psf_dir).is_dir():
        parser.error(f'PSF directory does not exist: {args.psf_dir}')
    if args.psf is not None and args.psf_dir is not None:
        parser.error('use either --psf or --psf_dir, not both')
    if args.mode in ('gray_psfenc',
                     'rgb_psfenc') and args.psf is None and args.psf_dir is None:
        parser.error(f'{args.mode} requires --psf_dir or --psf')

    if not args.opt and args.mode == 'base' and args.model is None:
        legacy_path = Path(r'E:\model\NAFNet-PSF-DIV2K-width64-noise\models\net_g_190000.pth')
        if legacy_path.is_file():
            args.model = str(legacy_path)
    if args.model is None:
        if args.mode == 'gray_psfenc':
            exp_name = 'NAFNet-PSF-DIV2K-Gray-psfEnc-width64'
        elif args.mode == 'rgb_psfenc':
            exp_name = 'NAFNet-PSF-DIV2K-psfEnc-width64'
        else:
            exp_name = 'NAFNet-PSF-DIV2K-width64'
        exp_dir = Path('experiments') / exp_name / 'models'
        pth_files = list(exp_dir.glob('*.pth'))
        if not pth_files:
            parser.error(f'No .pth files found in {exp_dir}; use --model')
        model_path = str(max(pth_files, key=lambda p: p.stat().st_mtime))
        print(f'Auto-selected model: {model_path}')
    else:
        model_path = args.model

    device = torch.device(args.device)
    net = load_model(
        model_path,
        mode=args.mode,
        width=args.width,
        device=device,
        network=args.network, network_opt=network_opt)

    fixed_psf = None
    psf_bank = None
    try:
        if args.psf is not None:
            fixed_psf = make_psf_entry(args.psf, args.mode)
            print(f'Using fixed PSF: {args.psf} '
                  f'(cx={fixed_psf["cx"]}, cy={fixed_psf["cy"]})')
        elif args.psf_dir is not None:
            psf_bank = load_psf_bank(args.psf_dir, args.mode)
            print(f'Loaded PSF bank: {len(psf_bank)} kernels; '
                  'selecting by tile sensor position')
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    def process_one(input_path, output_path):
        try:
            image = load_image(input_path, args.mode, args.cfa,
                               args.black_level, args.white_level,
                               args.input_format, wb_gains)
        except IOError as exc:
            print(f'  [skip] {input_path}: {exc}')
            return None
        h_img, w_img = image.shape[:2]
        print(f'  [{Path(input_path).name}] {w_img}x{h_img}')
        tiling_stats = {} if tiling_options is not None else None
        start = time.perf_counter()
        result = inference_full(
            net,
            image,
            device,
            mode=args.mode,
            fixed_psf=fixed_psf,
            psf_bank=psf_bank,
            tile_size=args.tile_size,
            sensor_size=(dataset.get('sensor_w', SENSOR_W), dataset.get('sensor_h', SENSOR_H)),
            psf_at_center=dataset.get('psf_at_center', False),
            linear_rgb=bool(dataset.get('psf_degradation')),
            input_domain=args.input_domain or (
                'linear' if Path(input_path).suffix.lower() in ('.npy', '.npz') else 'srgb'),
            tiling_options=tiling_options,
            tiling_stats=tiling_stats)
        _sync_device(device)
        elapsed = time.perf_counter() - start
        os.makedirs(os.path.dirname(str(output_path)) or '.', exist_ok=True)
        if args.mode == 'gray_psfenc':
            orig = (image if image.ndim == 2 else cv2.cvtColor(
                image, cv2.COLOR_RGB2GRAY))
            res = result[:, :, 0]
            cv2.imwrite(str(output_path), res)
        else:
            orig = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            res = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), res)
        orig_path = output_path.with_name(output_path.stem + '_orig' +
                                          output_path.suffix)
        cv2.imwrite(str(orig_path), orig)
        print(f'  Inference time: {elapsed:.2f} s')
        if tiling_stats is not None:
            tiling_stats['total_seconds'] = elapsed
            metrics_path = output_path.with_suffix('.tiling.json')
            with metrics_path.open('w', encoding='utf-8') as file:
                json.dump(tiling_stats, file, indent=2, allow_nan=False)
            print(f'  {tiling_stats["tile_count"]} tiles | '
                  f'extra input {tiling_stats["extra_input_ratio"]:.1%} | '
                  f'PSF error {tiling_stats["mean_psf_error"]:.4f}')
            print(f'  saved: {metrics_path}')
        print(f'  saved: {output_path}')
        print(f'  saved: {orig_path} (original)')
        return elapsed

    input_path = Path(args.input)
    if input_path.is_dir():
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.npz', '.npy'}
        inputs = sorted(
            p for p in input_path.iterdir() if p.suffix.lower() in exts)
        if not inputs:
            parser.error(f'No images found in {args.input}')
        output_dir = Path(args.output) / (opt['name'] if args.opt else args.mode)
        output_dir.mkdir(parents=True, exist_ok=True)
        ok = 0
        timings = []
        for p in inputs:
            elapsed = process_one(p, output_dir / (p.stem + '.png'))
            if elapsed is not None:
                ok += 1
                timings.append(elapsed)
        total = sum(timings)
        print(f'Done: {ok}/{len(inputs)} images -> {output_dir} | '
              f'total {total:.2f} s | avg {total / max(len(timings), 1):.2f} s')
    else:
        if not input_path.is_file():
            parser.error(f'Input image does not exist: {args.input}')
        process_one(input_path, Path(args.output))


if __name__ == '__main__':
    main()
