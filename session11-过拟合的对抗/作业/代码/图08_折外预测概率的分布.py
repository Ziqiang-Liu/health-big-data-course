"""图 8　比较三种 L2 模型在五个预测概率区间中的样本数。"""

import argparse
import csv
import os
from functools import lru_cache
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


MODELS = (
    ("Nearly unregularized", "近似无惩罚"),
    ("L2 C=1", "L2，C = 1"),
    ("L2 C=0.01", "L2，C = 0.01"),
)
BINS = tuple((i / 5, (i + 1) / 5) for i in range(5))


def read_counts(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    counts = {}
    for model, _ in MODELS:
        values = {}
        for row in rows:
            if row["model"] != model:
                continue
            interval = (float(row["lower"]), float(row["upper"]))
            if interval in values:
                raise ValueError(f"{model} 的概率区间重复：{interval}")
            values[interval] = int(row["n"])
        if set(values) != set(BINS):
            raise ValueError(f"{model} 的分箱边界与课件的五个等宽区间不一致")
        counts[model] = [values[b] for b in BINS]
    if len({sum(values) for values in counts.values()}) != 1:
        raise ValueError("比较的模型使用了不同数量的开发样本")
    return counts


@lru_cache(maxsize=None)
def font(size, bold=False):
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return ImageFont.truetype(str(folder / ("msyhbd.ttc" if bold else "msyh.ttc")), size)


def plot(counts, destination):
    image = Image.new("RGB", (1800, 840), "white")
    draw = ImageDraw.Draw(image)
    ink, secondary = "#1D3540", "#475E66"
    teal, pale, guide = "#2B7481", "#F0F6F6", "#D1DDE0"

    def text(x, y, value, size, *, bold=False, color=ink, anchor="lm"):
        draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    first_y, row_step = 170, 116
    centers_y = [first_y + r * row_step for r in range(5)]
    plot_bottom = centers_y[-1] + 58
    bar_width = 372
    max_count = max(max(values) for values in counts.values())
    tick_step = max(1, ceil(max_count / 3 / 10) * 10)
    axis_end = tick_step * 3

    # 淡色背景标出中间三个概率区间，便于沿同一行比较不同模型。
    draw.rectangle((12, centers_y[1] - 55, 1788, centers_y[3] + 55), fill=pale)
    text(34, 55, "预测恶性概率", 38, bold=True)
    for i, (lower, upper) in enumerate(BINS):
        right = "]" if i == len(BINS) - 1 else ")"
        tick = f"[{lower:.0%}, {upper:.0%}{right}"
        text(34, centers_y[i], tick, 38, color=secondary)

    draw.line((12, 107, 1788, 107), fill=guide, width=3)
    for panel, (model, title) in enumerate(MODELS):
        left = 307 + 508 * panel
        text(left + bar_width / 2, 55, title, 43, bold=True, anchor="mm")
        for tick in range(4):
            x = round(left + bar_width * tick / 3)
            draw.line((x, 120, x, plot_bottom), fill=guide, width=2)
            text(x, plot_bottom + 39, str(tick * tick_step), 32,
                 anchor="mm", color=secondary)
        for y, n in zip(centers_y, counts[model]):
            end = left + n / axis_end * bar_width
            if n:
                draw.rectangle((left, y - 17, max(left + 1, round(end)), y + 17), fill=teal)
            text(end + 11, y, str(n), 36, bold=True)
    text(1030, 797, "区间内样本数（例）", 38, anchor="mm", color=secondary)

    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, dpi=(300, 300))


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "risk_bins.png")
    args = parser.parse_args()
    plot(read_counts(args.input / "E3-calibration.csv"), args.output)

