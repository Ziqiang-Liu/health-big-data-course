"""图 1　三种惩罚下的标准化系数。读取 E1-coefficients.csv，生成图表/coefficients.png。"""
import argparse
import csv
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


MODELS = ("L1", "L2", "Elastic Net")
FEATURES = (
    ("radius", "半径"), ("texture", "纹理"), ("perimeter", "周长"),
    ("area", "面积"), ("smoothness", "光滑度"), ("compactness", "紧凑度"),
    ("concavity", "凹陷度"), ("concave_points", "凹点数"),
    ("symmetry", "对称性"), ("fractal_dimension", "分形维数"),
)
MEASURES = (("mean_{}", "均值"), ("{}_error", "标准误"), ("worst_{}", "最差值"))
PAPER, INK = "#ffffff", "#243a40"
NEGATIVE, NEUTRAL, POSITIVE = (166, 79, 35), (242, 246, 245), (19, 101, 111)


def read_coefficients(source):
    values = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] in MODELS:
                key = (row["model"], row["feature"])
                if key in values:
                    raise ValueError(f"数据中有重复的模型和特征：{key}")
                values[key] = float(row["coefficient"])
    expected = {(model, form.format(feature)) for model in MODELS
                for feature, _ in FEATURES for form, _ in MEASURES}
    if values.keys() != expected:
        raise ValueError("每个模型都应包含 30 个细胞核测量特征")
    return values


def coefficient_color(value, limit):
    saturated = NEGATIVE if value < 0 else POSITIVE
    weight = min(abs(value) / limit, 1.0)
    return tuple(round(start + weight * (end - start))
                 for start, end in zip(NEUTRAL, saturated))


def value_label(value):
    if value == 0:
        return "—"
    digits = 3 if abs(value) < 0.01 else 2
    return f"{value:+.{digits}f}".replace("-", "−")


def draw_heatmap(values, destination):
    image = Image.new("RGB", (1840, 945), PAPER)
    pen = ImageDraw.Draw(image)
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    label_font = ImageFont.truetype(str(fonts / "msyh.ttc"), 35)
    number_font = ImageFont.truetype(str(fonts / "msyh.ttc"), 35)
    small_font = ImageFont.truetype(str(fonts / "msyh.ttc"), 32)
    model_font = ImageFont.truetype(str(fonts / "msyhbd.ttc"), 45)
    limit = max(1.0, math.ceil(max(abs(v) for v in values.values())))
    table_top, row_height, cell_width = 146, 61, 163
    panel_starts = (234, 772, 1310)

    for row, (_, chinese) in enumerate(FEATURES):
        y = table_top + (row + 0.5) * row_height
        pen.text((202, y), chinese, font=label_font, fill=INK, anchor="rm")

    for model, left in zip(MODELS, panel_starts):
        active = sum(abs(v) > 1e-6 for (kind, _), v in values.items() if kind == model)
        title = "弹性网" if model == "Elastic Net" else model
        pen.text((left, 41), title, font=model_font, fill=INK, anchor="lm")
        pen.text((left + cell_width * 3 - 4, 44), f"{active} 项非零",
                 font=small_font, fill="#50686b", anchor="rm")
        pen.line((left, 78, left + 3 * cell_width - 4, 78), fill="#bdd3d1", width=3)
        for column, (form, chinese) in enumerate(MEASURES):
            x = left + column * cell_width
            pen.text((x + cell_width / 2, 113), chinese, font=small_font,
                     fill=INK, anchor="mm")
            for row, (feature, _) in enumerate(FEATURES):
                y = table_top + row * row_height
                val = values[(model, form.format(feature))]
                fill = coefficient_color(val, limit)
                pen.rectangle((x, y, x + cell_width - 4, y + row_height - 4), fill=fill)
                brightness = 0.21 * fill[0] + 0.72 * fill[1] + 0.07 * fill[2]
                text_color = "#ffffff" if brightness < 148 else INK
                if val == 0:
                    text_color = "#889997"
                pen.text((x + (cell_width - 4) / 2, y + (row_height - 4) / 2),
                         value_label(val), font=number_font, fill=text_color, anchor="mm")

    # 三个面板共用以零为中心的线性色阶，横线单独标记原始系数为零。
    bar_left, bar_right, bar_y = 290, 988, 802
    pen.text((45, bar_y + 13), "标准化系数", fill=INK, font=label_font, anchor="lm")
    for x in range(bar_left, bar_right + 1):
        val = limit * (2 * (x - bar_left) / (bar_right - bar_left) - 1)
        pen.line((x, bar_y, x, bar_y + 23), fill=coefficient_color(val, limit))
    for x, label in [(bar_left, f"−{limit:g}"), ((bar_left + bar_right) / 2, "0"),
                     (bar_right, f"+{limit:g}")]:
        pen.text((x, bar_y + 50), label, font=small_font, fill=INK, anchor="mm")
    pen.text((1100, bar_y + 13), "—  表示系数为零", fill=INK, font=label_font, anchor="lm")
    pen.text((45, 907), "最差值取每个样本中该项测量最大三个值的均值。",
             font=small_font, fill="#52686b", anchor="lm")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, dpi=(300, 300))


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=assignment / "实验结果" / "原始结果")
    parser.add_argument("--output", type=Path, default=assignment / "图表" / "coefficients.png")
    args = parser.parse_args()
    draw_heatmap(read_coefficients(args.input / "E1-coefficients.csv"), args.output)

