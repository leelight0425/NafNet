# NAFNet 的 RGB PSF 消融实验

在 `D:\project\NAFNet` 根目录运行。训练和测试文件同名，各自包含完整参数。实验名、权重目录和测试结果按组分开。新配置需要项目中的新版 `psf_condition.py` 及配套代码。

| 组别 | 文件名 | 网络条件与注入方式 | 模型参数量 |
| --- | --- | --- | ---: |
| A | `A_baseline.yml` | 基线，仅向网络输入 RGB 图像和 XY 坐标 | 67,889,987 |
| B | `B_mean_concat.yml` | 均值核，输入拼接 | 67,924,675 |
| C | `C_rgb_concat.yml` | 分通道核，输入拼接 | 67,925,699 |
| D | `D_rgb_shift_concat.yml` | 分通道核和相对位移，输入拼接 | 67,925,827 |
| E | `E_mean_film.yml` | 均值核，多尺度 FiLM | 67,982,915 |
| F | `F_rgb_film.yml` | 分通道核，多尺度 FiLM | 67,983,939 |
| G | `G_rgb_shift_film.yml` | 分通道核和相对位移，多尺度 FiLM | 67,984,067 |
| H | `H_rgb_shift_recenter_film.yml` | 记录相对位移后逐通道居中提取形状，多尺度 FiLM | 67,984,067 |

## 选择对照组

- B 与 C、E 与 F 对比均值核和分通道核。两个分支都共享同一套单通道 CNN 权重。
- C 与 D、F 与 G 对比是否额外提供四维质心位移。核本身也可能包含位置信息。
- B 与 E、C 与 F、D 与 G 对比输入拼接和多尺度 FiLM。表中列出了模型实际参数量。
- G 与 H 只改变形状分支是否居中。两组先从原始归一化核计算位移，H 再把三个核分别平移到核中心并重新归一化。
- A 仍采用同样的 PSF 合成模糊，网络只接收 RGB 和逐像素 XY。B–H 还会将图块中心 XY 加入条件向量，因此 A 与其他组的差异反映整个条件分支的作用。

## 数据与运行

- 将清晰图像放在 `./datasets/DIV2K/DIV2K_train_HR` 和 `./datasets/DIV2K/DIV2K_valid_HR`。路径不同时调整训练、验证和测试的 `dataroot_gt`。
- PSF 库默认位于 `./npz_07131`，由 `psf_dir` 指定。每个 NPZ 包含 RGB 顺序的 `psf` 数组（通常 31×31×3）和传感器坐标 `cx`、`cy`。默认读取 `sensor_config.py`。
- 训练用单卡，批量大小 1，图块 256×256，共 200,000 步，AdamW、L1 损失，初始学习率 0.0003。退化使用实测 RGB PSF 在线性 RGB 域卷积（`psf_degradation`，`noise_std`、`shot_scale`、`input_shift_std`、`input_log_scale_std` 均设为 0）：清晰图像先由 sRGB 解码到线性域，GT 与 LQ 均在线性 RGB 域参与训练和评测，条件核等于实测核。各组使用相同的验证集和固定的图块采样种子 42，报告线性 RGB 域的 PSNR 和 SSIM。测试默认复用 DIV2K 验证集。此前在 sRGB 域训练的权重与当前配置的数据域不一致，需要重新训练。
- 用 G 组举例。运行其他组时，替换命令中的 YAML 文件名。

```powershell
python basicsr/train.py -opt options/train/DIV2K/PSF_Ablation/G_rgb_shift_film.yml
python basicsr/test.py -opt options/test/DIV2K/PSF_Ablation/G_rgb_shift_film.yml
python inference_psf.py --opt options/test/DIV2K/PSF_Ablation/G_rgb_shift_film.yml --input blurry.png --output restored.png
```

训练结束后，测试从 `./experiments/NAFNet_PSF_G_rgb_shift_film/models/net_g_latest.pth` 加载完整网络，包含条件编码器和 FiLM。中途评估可改测试 YAML 的 `path.pretrain_network_g`。第三条命令处理实拍图，按图块中心在 PSF 库中选核。可用 `--psf kernel.npz` 指定单个核。

## 自定义实验

在训练和测试文件中同步修改 `network_g.psf_condition`。新增实验时同时修改实验名与测试权重路径，避免自动续训读取已有实验。原配置未提供该字段时继续使用原有网络接口。

| 开关 | 含义 |
| --- | --- |
| `enabled` | 控制整个 PSF 条件分支。关闭后逐像素 XY 仍由 `use_xy` 控制。 |
| `encoding` | `mean` 求均值后归一化，`rgb` 对三通道分别归一化并共享 CNN。 |
| `use_shift`、`shift_scale` | 按 R−G、B−G 的顺序各取 Δx、Δy，向右、向下为正。偏移量以核像素计，除以 `shift_scale`。 |
| `recenter` | 在逐通道编码前做双线性平移。需要 `encoding: rgb` 和 `use_shift: true`。 |
| `use_xy`、`use_position` | 分别控制逐像素 XY 输入与图块中心 XY 条件，范围为 [−1, 1]。数据加载会自动提供所需的坐标，网络的 RGB 基础输入通道数保持 3。 |
| `feat_dim` | 每个核的编码维度以及融合后的条件维度。默认 16，G、H 的融合层为 54→32→16。 |
| `injection`、`film_stages` | `concat` 将条件广播后拼接到输入。`film` 默认在 enc1、enc2、enc3、enc4、middle 独立生成缩放与偏置，初始为恒等变换。也可选择 dec1 至 dec4，dec1 对应最高分辨率。 |

只检查配置和模型连接时，可运行 `python -m unittest discover -s tests -p test_psf_ablation.py`。该检查用小模型和合成 PSF，不需要 DIV2K、实测 PSF 或已训练的权重。

---

# Restormer 的 RGB PSF 消融实验

在 `D:\project\Restormer` 根目录运行。训练和测试文件同名，各自包含完整参数。实验名、权重目录和测试结果按组分开。新配置需要项目中的新版 `psf_condition.py` 及配套代码。

| 组别 | 文件名 | 网络条件与注入方式 | 模型参数量 |
| --- | --- | --- | ---: |
| A | `A_baseline.yml` | 基线，仅向网络输入 RGB 图像和 XY 坐标 | 26,127,523 |
| B | `B_mean_concat.yml` | 均值核，输入拼接 | 26,159,907 |
| C | `C_rgb_concat.yml` | 分通道核，输入拼接 | 26,160,931 |
| D | `D_rgb_shift_concat.yml` | 分通道核和相对位移，输入拼接 | 26,161,059 |
| E | `E_mean_film.yml` | 均值核，多尺度 FiLM | 26,177,475 |
| F | `F_rgb_film.yml` | 分通道核，多尺度 FiLM | 26,178,499 |
| G | `G_rgb_shift_film.yml` | 分通道核和相对位移，多尺度 FiLM | 26,178,627 |
| H | `H_rgb_shift_recenter_film.yml` | 记录相对位移后逐通道居中提取形状，多尺度 FiLM | 26,178,627 |

## 选择对照组

- B 与 C、E 与 F 对比均值核和分通道核。两个分支都共享同一套单通道 CNN 权重。
- C 与 D、F 与 G 对比是否额外提供四维质心位移。核本身也可能包含位置信息。
- B 与 E、C 与 F、D 与 G 对比输入拼接和多尺度 FiLM。表中列出了模型实际参数量。
- G 与 H 只改变形状分支是否居中。两组先从原始归一化核计算位移，H 再把三个核分别平移到核中心并重新归一化。
- A 仍采用同样的 PSF 合成模糊，网络只接收 RGB 和逐像素 XY。B–H 还会将图块中心 XY 加入条件向量，因此 A 与其他组的差异反映整个条件分支的作用。

## 数据与运行

- 将清晰图像放在 `../NAFNet/datasets/DIV2K/DIV2K_train_HR` 和 `../NAFNet/datasets/DIV2K/DIV2K_valid_HR`。路径不同时调整训练、验证和测试的 `dataroot_gt`。
- PSF 库默认位于 `../NAFNet/npz_07131`，由 `npz_dir` 指定。每个 NPZ 包含 RGB 顺序的 `psf` 数组（通常 31×31×3）和传感器坐标 `cx`、`cy`。YAML 指定 `sensor_w: 4000` 和 `sensor_h: 3000`，与 NAFNet 默认值相同。
- 训练用单卡，批量大小 1，图块 256×256，共 200,000 步，AdamW、L1 损失，初始学习率 0.0003，关闭额外噪声。各组使用相同的验证集和固定的图块采样种子 42，报告 RGB PSNR 和 SSIM。测试默认复用 DIV2K 验证集。
- 用 G 组举例。运行其他组时，替换命令中的 YAML 文件名。

```powershell
python basicsr/train.py -opt PSF_Deblurring/Options/PSF_Ablation/train/G_rgb_shift_film.yml
python basicsr/test.py -opt PSF_Deblurring/Options/PSF_Ablation/test/G_rgb_shift_film.yml
python PSF_Deblurring/batch_eval.py --opt PSF_Deblurring/Options/PSF_Ablation/test/G_rgb_shift_film.yml
```

训练结束后，测试从 `./experiments/Restormer_PSF_G_rgb_shift_film/models/net_g_latest.pth` 加载完整网络，包含条件编码器和 FiLM。中途评估可改测试 YAML 的 `path.pretrain_network_g`。第三条命令批量评估该组保存的各次模型，默认取测试 YAML 中权重所在目录。

## 自定义实验

在训练和测试文件中同步修改 `network_g.psf_condition`。新增实验时同时修改实验名与测试权重路径，避免自动续训读取已有实验。原配置未提供该字段时继续使用原有网络接口。

| 开关 | 含义 |
| --- | --- |
| `enabled` | 控制整个 PSF 条件分支。关闭后逐像素 XY 仍由 `use_xy` 控制。 |
| `encoding` | `mean` 求均值后归一化，`rgb` 对三通道分别归一化并共享 CNN。 |
| `use_shift`、`shift_scale` | 按 R−G、B−G 的顺序各取 Δx、Δy，向右、向下为正。偏移量以核像素计，除以 `shift_scale`。 |
| `recenter` | 在逐通道编码前做双线性平移。需要 `encoding: rgb` 和 `use_shift: true`。 |
| `use_xy`、`use_position` | 分别控制逐像素 XY 输入与图块中心 XY 条件，范围为 [−1, 1]。数据加载会自动提供所需的坐标，网络的 RGB 基础输入通道数保持 3。 |
| `feat_dim` | 每个核的编码维度以及融合后的条件维度。默认 16，G、H 的融合层为 54→32→16。 |
| `injection`、`film_stages` | `concat` 将条件广播后拼接到输入。`film` 默认在 enc1、enc2、enc3、middle 独立生成缩放与偏置，初始为恒等变换。也可选择 dec1 至 dec3，dec1 对应最高分辨率。 |

只检查配置和模型连接时，可运行 `python -m unittest discover -s tests -p test_psf_ablation.py`。该检查用小模型和合成 PSF，不需要 DIV2K、实测 PSF 或已训练的权重。
