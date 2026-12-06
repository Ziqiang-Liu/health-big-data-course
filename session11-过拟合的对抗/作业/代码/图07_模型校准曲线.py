"""图 7　模型校准曲线。直接运行生成图表/q3.png。"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties


def read_csv(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def bin_label_position(x, y, n):
    # 两个同高点的文字分置左右，保证小箱的样本量仍能辨认。
    if n == 39:
        return -3, -10, "right"
    if n == 1:
        return 3, 5, "left"
    if x < .20:
        return 2, 6, "left"
    if x > .8:
        return -1, -10, "right"
    if .2 <= x < .4 and y > .85:
        return 0, -12, "center"
    if .4 <= x < .8 and y > .82:
        return 0, -13, "center"
    return 0, 6, "center"


def calibration(rows):
    figure, axes = plt.subplots(1, 3, figsize=(6.1, 2.57))
    figure.subplots_adjust(left=.09, right=.988, bottom=.19, top=.88, wspace=.25)
    models = ["Nearly unregularized", "L2 C=1", "L2 C=0.01"]
    titles = ["近似无惩罚", "L2，C = 1", "L2，C = 0.01"]
    for ax, model, title in zip(axes, models, titles):
        bins = [r for r in rows if r["model"] == model and int(r["n"]) > 0]
        predicted = [float(r["mean_probability"]) for r in bins]
        observed = [float(r["observed_fraction"]) for r in bins]
        ax.plot([0, 1], [0, 1], color="#7b7b7b", ls="--", lw=.85, zorder=1)
        ax.plot(predicted, observed, color="#155989", lw=1, marker="o", markersize=4)
        ax.set(title=title, aspect="equal", xlim=(-.055, 1.055), ylim=(-.055, 1.08))
        ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
        ax.grid(lw=.4, alpha=.25)
        ax.tick_params(length=2.5)
        for x, y, row in zip(predicted, observed, bins):
            n = int(row["n"])
            dx, dy, align = bin_label_position(x, y, n)
            ax.annotate(f"n={n}", (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=align, va="baseline", fontsize=6.8, color="#161616",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .84, "pad": .2})
    axes[0].set_ylabel("观察阳性率")
    figure.text(.54, .085, "组内平均预测概率", ha="center", size=9)
    return figure


def main():
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "q3.png")
    args = parser.parse_args()
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    plt.rcParams.update({"font.family": FontProperties(fname=str(font)).get_name(), "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8.5, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": .7, "savefig.dpi": 280,
                         "axes.unicode_minus": False})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure = calibration(read_csv(args.input, "E3-calibration.csv"))
    figure.savefig(args.output, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
