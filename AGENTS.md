# AGENTS.md

## What this is

NAFNet (Simple Baselines for Image Restoration, ECCV2022), forked and customized for **PSF-based deblurring on a 4080x3060 sensor with spatially-varying PSF kernels**. Built on BasicSR conventions (`options/` YAML → `create_dataset` / `create_model` / `train.py` / `test.py`).

All upstream GoPro/SIDD/REDS/NAFSSR configs were deleted — only DIV2K PSF configs remain under `options/{train,test}/DIV2K/`. `predict.py` and `cog.yaml` reference the deleted configs and will fail; ignore them.

## Commands (always run from repo root)

- Setup: `pip install -r requirements.txt` then `python setup.py develop --no_cuda_ext` (`--no_cuda_ext` avoids compiling the deform_conv/fused_act/upfirdn2d CUDA extensions).
- Train: `python basicsr/train.py -opt options/train/DIV2K/NAFNet-psfenc-width64.yml`
- Test: `python basicsr/test.py -opt options/test/DIV2K/NAFNet-psfenc-width64.yml`
- Single-image RGB+XY inference: `python inference_psf.py --mode rgb_xy --input <img> --output <out> [--model <ckpt.pth>]` (omitting `--model` auto-picks the latest `.pth` in `experiments/NAFNet-PSF-DIV2K-width64/models/`).
- Single-image gray PSF-encoder inference: `python inference_psf.py --mode gray_psfenc --input <img> --psf_dir ./npz_07131 --output <out> [--model <ckpt.pth>]`; this is for real blurred photos, and each tile selects the nearest kernel by sensor position. Simulation belongs in `basicsr/test.py` via the PSF dataset. The PSF kernel is required because the encoder is conditioned on it.

All dataset paths in configs are relative to the repo root (resolved from `options.py`), so always run from `E:\code\NAFNet`.

## Gotchas

- `basicsr/test.py` imports `parse_options` from `basicsr/train.py`. Both read the same `-opt` flag, whose default is hardcoded in `basicsr/train.py` (currently a test config — an uncommitted working-tree edit). Always pass `-opt` explicitly.
- `basicsr/train.py:8` hardcodes `sys.path.insert(0, r'E:\code\NAFNet')` — breaks if the repo moves.
- Training **auto-resumes** from the highest `.state` in `experiments/<name>/training_states/` (see `basicsr/train.py` main). Delete that dir to start fresh. Checkpoints land in `experiments/<name>/models/net_g_<iter>.pth` / `net_g_latest.pth`, saved under the `params` key.
- Test configs point `pretrain_network_g` at absolute paths *outside* the repo (e.g. `E:\model\...`) — update per machine. `inference_psf.py` accepts checkpoints with `params` or `params_ema` keys.
- Config consistency is critical — dataset `use_xy`, `network_g.img_channel`, and `network_g.kernel_channels` must match each other and the checkpoint:
  - `use_xy: true` → 5-channel input (RGB + XY position); requires `img_channel: 5`.
  - `kernel_channels: 16` → PSF encoder; the model expects a PSF `kernel` input each forward (dataset supplies it; `ImageRestorationModel.feed_data` forwards it). PSF-encoder configs use `NAFNet`; XY configs use `NAFNetLocal`. Several configs contain inconsistent/duplicate keys — read them before trusting.
- `NAFNetLocal` (local inference variant, auto-converts to a fixed 256-based size) and `NAFNet` both live in `basicsr/models/archs/NAFNet_arch.py`, along with `PSFKernelEncoder` and `tile_psf_feature`.

## Data

- `datasets/DIV2K/DIV2K_train_HR` and `DIV2K_valid_HR` folders (the `.lmdb` variants are unused; configs use `io_backend: disk`).
- `npz_07131/` — 104 PSF kernels, one per sensor position. Each `.npz` holds `psf` (31x31x3 float32) plus `cx`/`cy` center coordinates.
- `basicsr/data/div2k_psf_dataset.py` (`DIV2KPSFDataset`) does on-the-fly degradation: flip/rot augmentation of the full image first → random crop → nearest PSF by crop offset in sensor coords → per-channel RGB convolution → optional XY channels (normalized to [-1,1]). Augmentation runs BEFORE degradation so kernel/XY/blur always describe the same sensor position. A `DIV2KPSFGrayDataset` variant exists too. New datasets auto-register via the `*_dataset.py` filename scan in `basicsr/data/__init__.py`.
- `inference_psf.py` reimplements its own XY-grid generation (mirrors the dataset, constants `SENSOR_W=4080`/`SENSOR_H=3060`); keep it in sync with `div2k_psf_dataset.py` if you change the mapping.

## Style / quality

- flake8 + yapf + isort config in `setup.cfg` (line length 79). No tests, no CI, no pre-commit hooks.
