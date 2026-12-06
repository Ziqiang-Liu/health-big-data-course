"""图 6　按实际诊断查看锁定测试集的预测结果。直接运行生成图表/test_cases.png。"""
import argparse
import csv
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read_counts(source):
    with source.open(encoding="utf-8-sig", newline="") as file:
        metrics, = csv.DictReader(file)
    tp, fn, tn, fp = [int(metrics[key]) for key in ("tp", "fn", "tn", "fp")]
    if tp + fn != int(metrics["positives"]) or tp + fn + tn + fp != int(metrics["n"]):
        raise ValueError("四格计数与样本总数不一致")
    return tp, fn, tn, fp


def draw_cases(source, output):
    tp, fn, tn, fp = read_counts(source)
    ink, teal, copper = "#203C44", "#287A87", "#A05A23"
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

    # 让两组各排成约六行，单个标记在两组中保持同一尺寸。
    groups = [("实际恶性", tp, fn, "判为恶性", "漏诊", "敏感度"),
              ("实际良性", tn, fp, "判为良性", "误报", "特异度")]
    columns = [max(1, math.ceil((correct + error) / 6)) for _, correct, error, *_ in groups]
    cell = 55
    widths = [max(620, n * cell + 125) for n in columns]
    image = Image.new("RGB", (sum(widths) + 80, 705), "white")
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, color=ink, bold=False, anchor="lm"):
        face = "msyhbd.ttc" if bold else "msyh.ttc"
        draw.text((x, y), label, font=ImageFont.truetype(str(fonts / face), size),
                  fill=color, anchor=anchor)

    def marker(x, y, error):
        if error:
            r = 20
            draw.polygon([(x, y-r), (x+r, y), (x, y+r), (x-r, y)], fill=copper)
        else:
            r = 16
            draw.ellipse((x-r, y-r, x+r, y+r), fill=teal)

    text(24, 45, "每个标记代表 1 例", 36)
    marker(500, 45, False)
    text(533, 45, "判断正确", 35)
    marker(850, 45, True)
    text(883, 45, "判断错误", 35)

    left = 20
    for (name, correct, error, correct_label, error_label, metric), cols, width in zip(groups, columns, widths):
        total = correct + error
        center = left + width // 2
        draw.rounded_rectangle((left, 100, left+width, 680), radius=18, fill="#F3F7F7")
        text(center, 159, f"{name}　{total} 例", 46, bold=True, anchor="mm")
        start = center - (cols-1)*cell/2
        for index in range(total):
            row, col = divmod(index, cols)
            marker(round(start + col*cell), 238 + row*cell, index >= correct)
        draw.line((left+28, 556, left+width-28, 556), fill="#CADADB", width=2)
        text(center, 594, f"{correct_label} {correct} 例　·　{error_label} {error} 例",
             36, bold=True, anchor="mm")
        text(center, 645, f"{metric}  {correct}/{total} = {correct/total:.1%}", 34,
             color="#47646A", anchor="mm")
        left += width + 40
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, dpi=(300, 300))


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=assignment / "实验结果" / "原始结果" / "E3-metrics.csv")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "test_cases.png")
    args = parser.parse_args()
    draw_cases(args.input, args.output)

