"""图 5　按记录与按患者划分。直接运行生成图表/q5.png。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

TEAL = "#287A87"
ORANGE = "#C47737"
TEXT = "#232930"
GREY = "#637078"
GRID = "#D9DEE0"


def setup():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
    font = next((name for name in preferred if name in fonts), None)
    if font is None:
        raise RuntimeError("请安装微软雅黑、思源黑体或黑体，再运行绘图脚本。")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 9,
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65, "axes.edgecolor": GREY, "axes.labelcolor": TEXT,
        "axes.axisbelow": True, "xtick.color": GREY, "ytick.color": GREY,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.2,
        "legend.frameon": False, "text.color": TEXT, "savefig.facecolor": "white"
    })


def patient_split(src):
    df = pd.read_csv(src / "E5-patient-split.csv").groupby("method").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.46))
    fig.subplots_adjust(left=0.10, right=0.965, bottom=0.18, top=0.92, wspace=0.38)
    order = ["row_split_leaky", "group_split"]
    panels = [
        ("auc", "验证 AUC", [0, 0.25, 0.5, 0.75, 1], 1.17, 3),
        ("overlap_patients", "两边重叠患者数（人）", [0, 20, 40, 60, 80], 92, 1)
    ]
    for ax, (col, label, ticks, high, digits) in zip(axes, panels):
        values = df.loc[order, col].to_numpy()
        bars = ax.bar([0, 1], values, width=0.46, color=[ORANGE, TEAL])
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.016 * high,
                    f"{value:.{digits}f}", ha="center", va="bottom", fontsize=8.3)
        ax.set(xlim=(-0.6, 1.6), ylim=(0, high), ylabel=label)
        ax.set_xticks([0, 1], ["按行", "按患者"])
        ax.set_yticks(ticks)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
    return fig


def main():
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果",
                        help="实验结果 CSV 所在目录")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "q5.png",
                        help="输出 PNG 文件路径")
    args = parser.parse_args()

    setup()
    fig = patient_split(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
