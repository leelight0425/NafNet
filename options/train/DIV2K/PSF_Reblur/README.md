# 基于实测 RGB PSF 的再模糊消融实验

在 NAFNet 仓库根目录运行。训练按图块中心坐标从 `./npz_07131` 选取实测核。训练开始前核对 `dataroot_gt` 和 `psf_dir`。

| 组别 | 独立 YAML | 损失 |
| --- | --- | --- |
| R0 | R0_pixel_only.yml | L1 像素重建 |
| R1 | R1_equal_reblur.yml | L1 加等权再模糊 |
| R2 | R2_shift_weighted.yml | L1 加相对位移加权再模糊 |
| R3 | R3_shape_weighted.yml | L1 加尺度加权再模糊 |
| R4 | R4_shift_shape_weighted.yml | L1 加相对位移和尺度加权再模糊 |
| R5 | R5_noise_weighted.yml | L1 加噪声加权再模糊 |
| R6 | R6_joint_weighted.yml | L1 加相对位移、尺度和噪声联合加权再模糊 |

各组沿用 G 组分通道 FiLM 骨干，使用相同的线性 RGB 退化配置、训练轮数和验证图块。R0 也需用这些新配置重新训练。每个测试 YAML 加载对应组的 `net_g_latest.pth`。

```powershell
python basicsr/train.py -opt options/train/DIV2K/PSF_Reblur/R6_joint_weighted.yml
python basicsr/test.py -opt options/test/DIV2K/PSF_Reblur/R6_joint_weighted.yml
```

## 观测、输入核与损失

清晰图像按 sRGB 编码读取，先做逆 sRGB 转换，再用原始实测 PSF 生成线性 RGB 模糊图像。噪声方差为 `shot_scale × 无噪声模糊强度 + noise_std²`。输入标定核另行扰动，并用于网络条件和可微分再模糊。两者的随机流独立。

- `datasets.*.psf_degradation.input_shift_std` 以 PSF 像素计，控制 R、B 相对 G 的扰动。`input_log_scale_std` 控制通道的对数尺度变化，缩放中心是各通道自身质心。
- `train.reblur_opt.shift_std` 和 `log_scale_std` 控制从输入核生成候选核的分布，与数据集的核失配开关独立。R4 和 R6 用 4 次采样，候选核的平移标准差为 0.25 px，对数尺度标准差为 0.05。各参数是仿真设定，暂无重复测量用于估计标定误差。
- 用清晰 GT 分别和候选核、输入核卷积，在观测域计算均方差 \(V_k\)。加权版本使用 `sigma_ref² / (sigma_ref² + kernel_weight × Vk + Vn)`。下限为 0.05，关闭某项加权时，该项方差取 0。各组的再模糊项前 5000 步线性升权，`sigma_ref: 0.05` 和 `loss_weight: 1.0` 是初始实验设定。
- 损失使用真正的二维卷积并根据核大小裁除边界。观测达到 0 或 1 的像素不参与再模糊损失。加权残差以有效像素数归一化，避免遇到高噪声时把已经下降的整体权重重新放大。
- 测试入口只调用复原网络。`basicsr/test.py` 的 PSNR、SSIM 和保存结果均采用线性 RGB 的 8 bit 标度。用于论文展示时，可把副本转换为 sRGB 以便观看。

单图推理可使用 `python inference_psf.py --opt options/test/DIV2K/PSF_Reblur/R6_joint_weighted.yml --input blurry.png --output restored.png`。普通图像默认按 sRGB 读取，NPY、NPZ 默认按线性强度读取。若输入编码与默认设定不同，使用 `--input-domain srgb` 或 `--input-domain linear`。

## 3×3 测试矩阵

每组的测试文件包含九个数据集条目。固定图块、标定位置、噪声种子和核扰动种子。行是加性高斯噪声标准差，列是输入核失配等级。

| 等级 | n0 | n1 | n2 |
| --- | ---: | ---: | ---: |
| 线性 RGB 噪声标准差 | 0 | 0.02 | 0.05 |

| 等级 | k0 | k1 | k2 |
| --- | ---: | ---: | ---: |
| R/B 位移标准差（PSF px） | 0 | 0.25 | 0.50 |
| 对数尺度标准差 | 0 | 0.05 | 0.10 |

日志按 `DIV2K_noise<n>_mismatch<k>` 报告每格 PSNR、SSIM。优先比较 R0、R1、R4、R6，再用 R2、R3、R5 拆解贡献。配置默认复用 DIV2K 验证集做测试；需要独立测试集时，请为七组同步改成同一测试图像目录。
