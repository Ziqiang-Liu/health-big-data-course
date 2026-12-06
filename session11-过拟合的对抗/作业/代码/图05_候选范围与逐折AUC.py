"""图 5　在相同的五个外层折上比较两种候选范围。直接运行生成图表/fold_comparison.png。"""
import argparse
import csv
import os
from math import ceil, floor, isclose
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read_folds(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return [
            (int(row["外层折"]), float(row["原始外层AUC"]), float(row["固定C外层AUC"]))
            for row in csv.DictReader(source)
            if row["外层折"].isdigit()
        ]


def draw_pairs(rows, output):
    rows = sorted(rows)
    if len(rows) != 5 or [row[0] for row in rows] != list(range(1, 6)):
        raise ValueError("图 5 需要外层第 1 至 5 折各一组配对结果")

    image = Image.new("RGB", (1800, 744), "white")
    draw = ImageDraw.Draw(image)
    blue, orange, ink = "#155989", "#B45925", "#253640"
    grey, grid = "#526772", "#DBE2E5"
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

    def label(x, y, text, size=34, color=ink, anchor="mm", bold=False):
        face = ImageFont.truetype(str(fonts / ("msyhbd.ttc" if bold else "msyh.ttc")), size)
        draw.text((x, y), text, font=face, fill=color, anchor=anchor)

    def original_dot(x, y):
        draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill="white", outline=blue, width=6)

    def fixed_dot(x, y):
        draw.polygon(((x, y - 10), (x + 10, y), (x, y + 10), (x - 10, y)), fill=orange)

    # 使用共同的横轴；重合的两个点以空心圆套菱形表示。
    low = floor(min(min(a, b) for _, a, b in rows) * 100) / 100
    high = ceil(max(max(a, b) for _, a, b in rows) * 100) / 100
    if low == high:
        low -= 0.01

    left, right = 238, 1335
    def xpos(value):
        return round(left + (right - left) * (value - low) / (high - low))

    original_dot(202, 61)
    label(239, 61, "原范围（12 种配置）", color=blue, anchor="lm")
    fixed_dot(683, 61)
    label(718, 61, "固定 C = 1（3 种配置）", color=orange, anchor="lm")
    label(1620, 58, "AUC 差值", size=37, bold=True)
    label(1620, 104, "固定 C 减原范围", size=29, color=grey)

    axis_y = 609
    ticks = [low + i * (high - low) / 4 for i in range(5)]
    for tick in ticks:
        x = xpos(tick)
        draw.line((x, 119, x, axis_y), fill=grid, width=2)
        draw.line((x, axis_y, x, axis_y + 8), fill=grey, width=3)
        label(x, 650, f"{tick:.3f}", size=32, color=grey)

    draw.line((1491, 140, 1491, axis_y - 8), fill=grid, width=3)
    for row_number, (fold, full, fixed) in enumerate(rows):
        y = 169 + 97 * row_number
        x1, x2 = xpos(full), xpos(fixed)
        label(92, y, f"第 {fold} 折", size=39)
        if isclose(full, fixed, rel_tol=0.0, abs_tol=1e-12):
            original_dot(x1, y)
            fixed_dot(x2, y)
            label(x1 - 30, y, f"{full:.4f}", color=grey, anchor="rm")
            label(1620, y, "0.0000", color=grey)
        else:
            draw.line((x1, y, x2, y), fill="#809BA7", width=7)
            original_dot(x1, y)
            fixed_dot(x2, y)
            if full < fixed:
                label(x1 - 30, y, f"{full:.4f}", color=blue, anchor="rm")
                label(x2 + 23, y, f"{fixed:.4f}", color=orange, anchor="lm")
            else:
                label(x1 + 30, y, f"{full:.4f}", color=blue, anchor="lm")
                label(x2 - 23, y, f"{fixed:.4f}", color=orange, anchor="rm")
            label(1620, y, f"{fixed - full:+.4f}", size=37, color=orange, bold=True)

    draw.line((left, axis_y, right, axis_y), fill=grey, width=3)
    label((left + right) // 2, 708, "外层留出 AUC", size=36)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, dpi=(300, 300))


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "汇总表" / "Q2_候选范围与外层AUC.csv")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "fold_comparison.png")
    args = parser.parse_args()
    draw_pairs(read_folds(args.input), args.output)

