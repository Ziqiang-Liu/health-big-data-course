"""图 4　标准化与特征筛选。直接运行生成图表/q4.png。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np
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


def new_chart(height=2.55):
    fig, ax = plt.subplots(figsize=(6.3, height))
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.23, top=0.79)
    return fig, ax


def auc_axis(ax, label="AUC"):
    ax.set_ylabel(label)
    ax.grid(axis="y", linewidth=0.55, color=GRID)
    ax.tick_params(length=3)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def legend_above(ax, anchor=1.03):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, anchor), ncol=2,
              handlelength=2.1, columnspacing=2.5, borderaxespad=0)


def paired_bars(groups, series, digits=3):
    fig, ax = new_chart(2.52)
    fig.subplots_adjust(bottom=0.18)
    xs = np.arange(len(groups))
    width = 0.27
    for shift, (label, values, color) in zip([-0.5, 0.5], series):
        bars = ax.bar(xs + shift * width, values, width=width * 0.92, label=label, color=color)
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.016,
                    f"{value:.{digits}f}", ha="center", va="bottom", fontsize=8.2, color=TEXT)
    ax.set_xticks(xs, groups)
    ax.set(xlim=(-0.55, len(groups) - 0.45), ylim=(0, 1.19))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    auc_axis(ax)
    legend_above(ax, anchor=1.02)
    return fig


def preprocessing(src):
    scaling = pd.read_csv(src / "E3-scaling.csv").set_index("scaler_fit")["auc"]
    selection = pd.read_csv(src / "E4-feature-selection.csv").groupby("method")["auc"].mean()
    return paired_bars(["标准化", "特征筛选"], [
        ("含验证数据", [scaling["all_X_leaky"], selection["global_selection_leaky"]], ORANGE),
        ("仅训练数据", [scaling["training_only"], selection["fold_pipeline"]], TEAL)
    ])


def main():
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果",
                        help="实验结果 CSV 所在目录")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "q4.png",
                        help="输出 PNG 文件路径")
    args = parser.parse_args()

    setup()
    fig = preprocessing(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
