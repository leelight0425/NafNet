"""Single-image inference for the NAFNet PSF variants.

Examples:
    # RGB + XY model
    python inference_psf.py --mode rgb_xy --input blurry.png \
        --output deblur.png --model checkpoint.pth

    # Gray PSF-encoder model with a known kernel
    python inference_psf.py --mode gray_psfenc --input blurry.png \
        --psf path/to/kernel.npz --output deblur.png --model checkpoint.pth

    # Select a position-dependent kernel for each tile and simulate blur
    python inference_psf.py --mode gray_psfenc --input clean.png \
        --psf_dir npz_07131 --simulate_blur --output deblur.png \
        --model checkpoint.pth
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.signal import convolve2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basicsr.models.archs.NAFNet_arch import NAFNet, NAFNetLocal

SENSOR_W = 4080
SENSOR_H = 3060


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
    if mode == 'gray_psfenc':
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


def select_psf(psf_bank, top, left, img_h, img_w):
    """Select the PSF nearest to a tile's top-left sensor position."""
    sensor_x = left / max(img_w - 1, 1) * (SENSOR_W - 1)
    sensor_y = top / max(img_h - 1, 1) * (SENSOR_H - 1)
    distances = [
        (entry['cx'] - sensor_x)**2 + (entry['cy'] - sensor_y)**2
        for entry in psf_bank
    ]
    return psf_bank[int(np.argmin(distances))]


def load_model(model_path,
               mode,
               width=64,
               device='cpu',
               network='local'):
    """Load a checkpoint with architecture settings matching the mode."""
    if mode == 'gray_psfenc':
        img_channel, out_channel, kernel_channels = 1, 1, 16
    else:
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


def process_tile(net,
                 tile,
                 top,
                 left,
                 img_h,
                 img_w,
                 device,
                 mode,
                 kernel=None):
    """Run one tile and return an HWC uint8 prediction."""
    h, w = tile.shape[:2]
    if mode == 'gray_psfenc':
        if tile.ndim == 3:
            tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        lq = tile.astype(np.float32)[..., None] / 255.0
    else:
        xy = make_xy_grid(h, w, top, left, img_h, img_w)
        lq = np.concatenate([
            tile.astype(np.float32) / 255.0, xy
        ], axis=2)

    lq_t = torch.from_numpy(lq.transpose(2, 0, 1)).unsqueeze(0).to(device)
    kwargs = {}
    if kernel is not None:
        kwargs['kernel'] = kernel.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = net(lq_t, **kwargs)

    pred_np = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    pred_np = np.clip(pred_np, 0, 1)
    return (pred_np * 255).round().astype(np.uint8)


def inference_full(net,
                   image,
                   device,
                   mode,
                   fixed_psf=None,
                   psf_bank=None,
                   simulate_blur=False,
                   tile_size=None):
    """Run full-image inference with optional overlapping tiles."""
    h_img, w_img = image.shape[:2]
    out_channels = 1 if mode == 'gray_psfenc' else 3

    if tile_size is None and (mode == 'gray_psfenc'
                              or (simulate_blur and psf_bank is not None)):
        tile_size = 256

    def run_tile(tile, top, left):
        if fixed_psf is not None:
            psf_entry = fixed_psf
        elif psf_bank is not None:
            psf_entry = select_psf(psf_bank, top, left, h_img, w_img)
        else:
            psf_entry = None

        if simulate_blur:
            if psf_entry is None:
                raise ValueError('PSF is required when --simulate_blur is set')
            tile = simulate_blur_image(tile, psf_entry['psf'], mode)

        kernel = psf_entry['kernel'] if psf_entry is not None else None
        return process_tile(net, tile, top, left, h_img, w_img, device,
                            mode, kernel)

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


def simulate_blur_image(image, psf, mode):
    """Apply one selected PSF to an image tile for pipeline testing."""
    if mode == 'gray_psfenc':
        image_float = image.astype(np.float32) / 255.0
        blurred = convolve2d(
            image_float, psf[:, :, 0], mode='same', boundary='symm')
        return np.clip(blurred * 255, 0, 255).astype(np.uint8)

    blurred = np.zeros_like(image, dtype=np.float32)
    for ch in range(3):
        blurred[:, :, ch] = convolve2d(
            image[:, :, ch].astype(np.float32) / 255.0,
            psf[:, :, ch],
            mode='same',
            boundary='symm')
    return np.clip(blurred * 255, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description='NAFNet-PSF inference')
    parser.add_argument(
        '--mode',
        choices=['rgb_xy', 'gray_psfenc'],
        default='rgb_xy',
        help='Model mode: RGB+XY or grayscale PSF encoder')
    parser.add_argument('--input', type=str, required=True, help='input image')
    parser.add_argument(
        '--output', type=str, default='output.png', help='output image')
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
    parser.add_argument(
        '--simulate_blur',
        action='store_true',
        help='blur each tile with its selected PSF before inference')
    parser.add_argument('--tile_size', type=int, default=None)
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    if args.psf is not None and not Path(args.psf).is_file():
        parser.error(f'PSF file does not exist: {args.psf}')
    if args.psf_dir is not None and not Path(args.psf_dir).is_dir():
        parser.error(f'PSF directory does not exist: {args.psf_dir}')
    if args.psf is not None and args.psf_dir is not None:
        parser.error('use either --psf or --psf_dir, not both')
    if args.simulate_blur and args.psf is None and args.psf_dir is None:
        parser.error('--simulate_blur requires --psf or --psf_dir')
    if args.mode == 'gray_psfenc' and args.psf is None and args.psf_dir is None:
        parser.error('gray_psfenc requires --psf_dir or --psf')

    if args.model is None:
        if args.mode == 'gray_psfenc':
            exp_name = 'NAFNet-PSF-DIV2K-Gray-xy-psfEnc-width64'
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
        network=args.network)

    read_flag = cv2.IMREAD_GRAYSCALE if args.mode == 'gray_psfenc' else cv2.IMREAD_COLOR
    image = cv2.imread(args.input, read_flag)
    if image is None:
        parser.error(f'Cannot read input image: {args.input}')
    if args.mode == 'rgb_xy':
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h_img, w_img = image.shape[:2]
    print(f'Input image: {w_img}x{h_img}')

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

    print(f'Inference (mode={args.mode}, device={device}, '
          f'tile_size={args.tile_size})...')
    result = inference_full(
        net,
        image,
        device,
        mode=args.mode,
        fixed_psf=fixed_psf,
        psf_bank=psf_bank,
        simulate_blur=args.simulate_blur,
        tile_size=args.tile_size)

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    if args.mode == 'gray_psfenc':
        cv2.imwrite(args.output, result[:, :, 0])
    else:
        cv2.imwrite(args.output, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f'Result saved: {args.output}')


if __name__ == '__main__':
    main()
