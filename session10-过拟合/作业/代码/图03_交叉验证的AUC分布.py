"""图 3　交叉验证的AUC分布。直接运行生成图表/q3.png。"""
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


def legend_above(ax, anchor=1.03):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, anchor), ncol=2,
              handlelength=2.1, columnspacing=2.5, borderaxespad=0)


def cv_scores(src):
    df = pd.read_csv(src / "E2-cv.csv")
    fig, ax = new_chart(2.5)
    fig.subplots_adjust(left=0.14, right=0.965)
    rng = np.random.default_rng(0)
    for row, model in enumerate(["logistic", "tree"]):
        scores = df.loc[df["model"].eq(model), "auc"]
        jitter = rng.uniform(-0.17, 0.17, len(scores))
        ax.scatter(scores, row + jitter, color=TEAL, alpha=0.65, s=16,
                   edgecolor="white", linewidth=0.35, zorder=3,
                   label="每个验证折" if row == 0 else None)
        ax.scatter(scores.mean(), row, marker="D", color=ORANGE, zorder=4,
                   s=34, edgecolor="white", linewidth=0.6, label="25 折均值" if row == 0 else None)
    ax.set(ylim=(-0.55, 1.55), xlim=(0.875, 1.004), xlabel="验证折 AUC")
    ax.set_yticks([0, 1], ["逻辑回归", "决策树"])
    ax.set_xticks(np.arange(0.88, 1.001, 0.02))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="x", linewidth=0.55, color=GRID)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    legend_above(ax)
    return fig


def main():
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果",
                        help="实验结果 CSV 所在目录")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "q3.png",
                        help="输出 PNG 文件路径")
    args = parser.parse_args()

    setup()
    fig = cv_scores(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
