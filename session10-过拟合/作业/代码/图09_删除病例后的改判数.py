"""按每次留一重训后改判的验证记录数，汇总单条训练记录的影响。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


def deletion_chart(csv_file, output_file, validation_size=171):
    data = pd.read_csv(csv_file)
    if not data.removed_train_index.is_unique:
        raise ValueError("检测到重复的删除索引。")
    # 课件的不限深度树在验证集上输出 0/1，因此总绝对概率变化就是改判条数。
    totals = data.mean_absolute_probability_change.to_numpy() * validation_size
    counts = np.rint(totals)
    if not np.allclose(totals, counts, atol=1e-8, rtol=0) or np.any(counts < 0):
        raise ValueError("当前结果不能按 0/1 概率换算为改判条数。")
    edges = [-0.5, 0.5, 4.5, 9.5, 14.5, np.inf]
    frequencies, _ = np.histogram(counts, bins=edges)
    labels = ["0", "1–4", "5–9", "10–14", "≥15"]

    installed_fonts = {item.name for item in font_manager.fontManager.ttflist}
    names = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
    font = next((name for name in names if name in installed_fonts), None)
    if font is None:
        raise RuntimeError("需要可显示中文的字体。")
    with plt.rc_context({"font.family": [font, "DejaVu Sans"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#637078", "axes.linewidth": 0.65,
                         "text.color": "#232930", "axes.labelcolor": "#232930",
                         "xtick.color": "#637078", "ytick.color": "#637078"}):
        fig, ax = plt.subplots(figsize=(6.0, 2.0))
        fig.subplots_adjust(left=0.12, right=0.985, top=0.95, bottom=0.30)
        bars = ax.bar(labels, frequencies, width=0.53, color="#287A87", zorder=3)
        ax.bar_label(bars, labels=[str(int(y)) for y in frequencies], padding=2.5, fontsize=9)
        top = frequencies.max()
        ax.set_ylim(0, top * 1.17)
        ax.set_ylabel("删除次数")
        ax.set_xlabel("每次删去一条训练记录后，验证集中改判的条数", labelpad=4)
        ax.tick_params(labelsize=8.5, length=3)
        ax.grid(axis="y", color="#D9DEE0", linewidth=0.55)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=300, facecolor="white")
        plt.close(fig)
    return frequencies


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    raw = assignment / "实验结果" / "原始结果"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=raw / "E2-case-deletion.csv",
                        help="E2-case-deletion.csv 路径")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "deletion.png",
                        help="输出 PNG 路径")
    parser.add_argument("--validation-size", type=int, default=171)
    args = parser.parse_args()
    print(deletion_chart(args.input, args.output, args.validation_size).tolist())
