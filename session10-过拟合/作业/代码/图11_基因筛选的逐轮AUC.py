"""比较 E4 选择 5 或 20 个特征时各轮验证 AUC。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


def read_rounds(path):
    records = pd.read_csv(path)
    groups = records.groupby(["method", "repeat"])
    if (set(records["method"]) != {"fold_pipeline", "global_selection_leaky"}
            or not groups.size().eq(5).all()
            or not groups["fold"].nunique().eq(5).all()):
        raise ValueError(f"{path} 的验证折不完整")
    rounds = groups["auc"].mean().unstack("method")
    if len(rounds) != 20 or rounds.isna().any().any():
        raise ValueError(f"{path} 的重复轮次不完整")
    return rounds


def draw_rounds(k5, k20, output):
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
    font = next((name for name in candidates if name in available), None)
    if font is None:
        raise RuntimeError("请安装微软雅黑、思源黑体或黑体后重试。")
    plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(6.05, 1.91))
    fig.subplots_adjust(left=0.19, right=0.99, top=0.87, bottom=0.27)
    teal, orange, grey = "#287A87", "#C47737", "#637078"
    ax.axvline(0.5, lw=0.9, color=grey, ls="--", zorder=1)
    ax.text(0.5, 1.03, "随机水平 0.50", ha="center", transform=ax.get_xaxis_transform(),
            fontsize=8, color=grey)
    labels = []
    for group, (k, rounds) in enumerate([(5, k5), (20, k20)]):
        for offset, (method, name, color) in enumerate([
            ("fold_pipeline", "折内", teal), ("global_selection_leaky", "全局", orange)
        ]):
            row = group * 2 + offset
            scores = np.sort(rounds[method].to_numpy())
            # 在数值很接近的点间错开高度，横坐标始终保留原始 AUC。
            offsets = [0, -0.17, 0.17, -0.32, 0.32]
            placed = []
            for value in scores:
                for shift in offsets:
                    if all(abs(value - x) >= 0.009 or abs(shift - y) >= 0.15 for x, y in placed):
                        break
                placed.append((value, shift))
            ax.scatter(scores, [row + y for x, y in placed], s=16, color=color, alpha=0.87,
                       edgecolors="white", linewidths=0.3, zorder=3)
            labels.append(f"K={k}  {name}筛选")
        diff = rounds["global_selection_leaky"] - rounds["fold_pipeline"]
        print(f"K={k}: {len(rounds)} paired rounds; global > within in {(diff > 0).sum()} rounds; "
              f"average paired difference {diff.mean():.4f}")
        print(rounds.agg(["mean", "min", "max"]).round(4))
    ax.axhline(1.5, color="#D9DEE0", lw=0.55)
    ax.set(xlim=(0.31, 0.97), ylim=(3.55, -0.55), xlabel="每轮五折验证的平均 AUC")
    ax.set_yticks(range(4), labels, fontsize=8.5)
    ax.set_xticks(np.arange(0.35, 0.961, 0.10))
    ax.tick_params(axis="x", labelsize=8.5, length=3, colors=grey)
    ax.tick_params(axis="y", length=0, colors="#232930")
    ax.xaxis.label.set_size(9)
    ax.xaxis.label.set_color("#232930")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(grey)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.grid(axis="x", lw=0.5, color="#E2E6E7")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    results = assignment / "实验结果"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k5", type=Path, default=results / "改条件_K5" / "E4-feature-selection.csv",
                        help="K=5 原始分折结果 CSV")
    parser.add_argument("--k20", type=Path, default=results / "原始结果" / "E4-feature-selection.csv",
                        help="K=20 原始分折结果 CSV")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "genes.png",
                        help="输出 PNG 路径")
    args = parser.parse_args()
    draw_rounds(read_rounds(args.k5), read_rounds(args.k20), args.output)