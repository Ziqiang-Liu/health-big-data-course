"""图 2　正则化路径。直接运行生成图表/q1.png。"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullLocator


COLORS = ["#155989", "#B45925", "#36705C"]
STYLES = ["-", "--", "-."]
MARKERS = ["o", "s", "^"]


def read_csv(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def plot_by_penalty(ax, rows, value_column, penalties, labels):
    for i, (penalty, label) in enumerate(zip(penalties, labels)):
        series = sorted((r for r in rows if r["model"] == penalty),
                        key=lambda r: float(r["C"]))
        ax.plot([float(r["C"]) for r in series], [float(r[value_column]) for r in series],
                label=label, color=COLORS[i], linestyle=STYLES[i], marker=MARKERS[i],
                markersize=4, markerfacecolor="white", linewidth=1.4, markeredgewidth=1)


def log_axis(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", linewidth=.5, color="#d9d9d9")
    ax.tick_params(length=3, color="#707070")
    ax.set_xlabel("C（对数刻度）")


def regularization_path(rows):
    figure, axes = plt.subplots(1, 2, figsize=(6.05, 2.65))
    figure.subplots_adjust(left=.085, right=.985, bottom=.18, top=.80, wspace=.37)
    for ax, value, title in zip(axes, ("nonzero", "validation_auc"), ("非零系数数目", "验证 AUC")):
        plot_by_penalty(ax, rows, value, ["L1", "L2"], ["L1", "L2"])
        log_axis(ax, [.001, .01, .1, 1, 10, 100])
        ax.set_ylabel(title)
    axes[0].set(ylim=(-.7, 31.5), yticks=[0, 10, 20, 30])
    axes[1].set(ylim=(.47, 1.017), yticks=[.5, .6, .7, .8, .9, 1])
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(.52, .975), ncols=2, frameon=False)
    return figure


def main():
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "q1.png")
    args = parser.parse_args()
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    plt.rcParams.update({"font.family": FontProperties(fname=str(font)).get_name(), "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8.5, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": .7, "savefig.dpi": 280,
                         "axes.unicode_minus": False})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure = regularization_path(read_csv(args.input, "E1-path.csv"))
    figure.savefig(args.output, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
