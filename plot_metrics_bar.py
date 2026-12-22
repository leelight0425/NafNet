import os

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 在此填入各模型在验证集上的平均 PSNR / SSIM
RESULTS = {
    "Base": {"psnr": 41.96, "ssim": 0.9582},
    "XY归一化": {"psnr": 46.57, "ssim": 0.9795},
    "PSF Encoder": {"psnr": 44.73, "ssim": 0.9791},
}

MODELS = list(RESULTS.keys())

# 颜色选择:紫色/灰色系,按模型顺序对应,可自行增删
COLORS = ["#6A4C93", "#9D8BC7", "#A8A8A8"]

# 整图比例 4:3
FIG_SIZE = (10, 7.5)

fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)

for ax, metric, title in zip(axes, ["psnr", "ssim"], ["PSNR (dB)", "SSIM"]):
    values = [RESULTS[m][metric] for m in MODELS]
    bars = ax.bar(MODELS, values, color=COLORS, width=0.55)
    ax.set_title(title, fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    if metric == "ssim":
        ax.set_ylim(0, 1.08)
    else:
        ax.set_ylim(0, max(values) * 1.15)

fig.tight_layout()
out_path = os.path.join("results", "metrics_comparison.png")
fig.savefig(out_path, dpi=300)
print(f"saved to {out_path}")
