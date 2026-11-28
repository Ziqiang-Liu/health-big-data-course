"""读取 E6 原始结果，绘制每轮从 200 个候选中入选者的配对 AUC。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw_winners(input_path, output_path):
    if input_path.is_dir():
        input_path = input_path / "E6-repeated-selection.csv"
    raw = pd.read_csv(input_path)
    paired = raw.loc[raw["candidates"] == 200].sort_values("repeat")
    if len(paired) != 100 or paired["repeat"].nunique() != 100:
        raise ValueError("需要候选数为 200 的 100 轮，每轮一条入选记录。")
    x = paired["reused_holdout_auc"]
    y = paired["fresh_audit_auc"]
    if not (x.between(0, 1).all() and y.between(0, 1).all()):
        raise ValueError("两列 AUC 都应在 0 到 1 之间。")
    delta = x - y

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
    font = next((name for name in preferred if name in fonts), None)
    if font is None:
        raise RuntimeError("请先安装微软雅黑、思源黑体或黑体，再运行绘图脚本。")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#637078", "axes.linewidth": 0.65,
        "axes.labelcolor": "#232930", "xtick.color": "#515E64",
        "ytick.color": "#515E64", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.axisbelow": True, "axes.unicode_minus": False
    })
    teal, orange = "#287A87", "#C47737"
    fig, (scatter, hist) = plt.subplots(
        1, 2, figsize=(6.25, 2.60), gridspec_kw={"width_ratios": [1.05, 1.10]})
    fig.subplots_adjust(left=0.105, right=0.97, top=0.93, bottom=0.235, wspace=0.42)
    scatter.set_aspect("equal", adjustable="box")
    # 相同的两轴范围和物理刻度使 y=x 在印刷时为 45°。
    limits = (0.40, 0.78)
    scatter.plot(limits, limits, "--", color="#81878B", linewidth=1, zorder=1)
    scatter.text(0.446, 0.478, "两边 AUC 相等", color="#637078", fontsize=7.4,
                 rotation=45, rotation_mode="anchor")
    scatter.scatter(x, y, s=12, color=teal, alpha=0.7, edgecolor="white",
                    linewidth=0.35, zorder=3)
    scatter.set(xlim=limits, ylim=limits, xlabel="留出集 AUC", ylabel="新数据 AUC")
    scatter.set_xticks([0.4, 0.5, 0.6, 0.7])
    scatter.set_yticks([0.4, 0.5, 0.6, 0.7])
    scatter.grid(linewidth=0.45, color="#E4E8E8")

    edges = np.arange(0, 0.301, 0.025)
    counts, _, _ = hist.hist(delta, bins=edges, color=teal, edgecolor="white", linewidth=0.85)
    high = max(counts) * 1.16
    hist.axvline(delta.mean(), color=orange, linewidth=1.5, linestyle="--")
    hist.text(delta.mean() + 0.008, high * 0.96, f"平均 {delta.mean():.3f}", color="#985621",
              va="top", fontsize=8)
    hist.set(xlim=(0, 0.30), ylim=(0, high), xlabel="留出集 AUC 减去新数据 AUC", ylabel="轮数")
    hist.set_xticks([0, 0.10, 0.20, 0.30])
    hist.grid(axis="y", linewidth=0.55, color="#D9DEE0")
    for ax in [scatter, hist]:
        ax.tick_params(length=2.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"留出集平均 AUC = {x.mean():.6f}，新数据平均 AUC = {y.mean():.6f}")
    print(f"{(x > y).sum()} / {len(paired)} 轮中留出集 AUC 较高，平均差 = {delta.mean():.6f}")


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    raw = assignment / "实验结果" / "原始结果"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=raw / "E6-repeated-selection.csv",
                        help="原始结果目录或 E6 CSV 路径")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "winner.png",
                        help="输出 PNG 路径")
    args = parser.parse_args()
    draw_winners(args.input, args.output)
