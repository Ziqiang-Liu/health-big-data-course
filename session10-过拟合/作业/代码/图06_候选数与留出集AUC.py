"""图 6　候选数与留出集AUC。直接运行生成图表/q6.png。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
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


def line(ax, x, y, label, color, marker):
    ax.plot(x, y, label=label, color=color, marker=marker, markersize=4.3,
            linewidth=1.7, linestyle="-" if marker == "o" else "--", zorder=3)


def selection_bias(src):
    df = pd.read_csv(src / "E6-repeated-selection.csv").groupby("candidates").mean(numeric_only=True)
    fig, ax = new_chart()
    line(ax, df.index, df["reused_holdout_auc"], "用于挑选的留出集", ORANGE, "s")
    line(ax, df.index, df["fresh_audit_auc"], "独立新数据", TEAL, "o")
    ax.set_xscale("log")
    ax.set_xticks(df.index, [str(x) for x in df.index])
    ax.minorticks_off()
    ax.set(xlabel="候选数（对数刻度）", ylim=(0.47, 0.71))
    ax.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70])
    auc_axis(ax, "被选中者的平均 AUC")
    legend_above(ax)
    return fig


def main():
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果",
                        help="实验结果 CSV 所在目录")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "q6.png",
                        help="输出 PNG 文件路径")
    args = parser.parse_args()

    setup()
    fig = selection_bias(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
