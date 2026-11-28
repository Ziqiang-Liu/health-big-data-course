"""绘制 Q8 的新患者预测流程。可选参数为输出 PNG 路径。"""
import argparse
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw_workflow(output):
    image = Image.new("RGB", (1840, 947), "white")
    draw = ImageDraw.Draw(image)
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    ink, line, edge = "#1C2C3A", "#485D6A", "#879CA8"
    dev_fill = "#EFF4F7"

    def text_at(x, y, content, size, bold=False, color=ink, anchor="mm"):
        font = ImageFont.truetype(str(fonts / ("msyhbd.ttc" if bold else "msyh.ttc")), size)
        draw.text((x, y), content, font=font, fill=color, anchor=anchor)

    def box(bounds, fill, outline=edge):
        draw.rounded_rectangle(bounds, 18, fill=fill, outline=outline, width=3)

    def path(points):
        draw.line(points, fill=line, width=5, joint="curve")

    def arrow(x, y):
        draw.polygon([(x, y), (x - 13, y - 18), (x + 13, y - 18)], fill=line)

    box((360, 9, 1480, 102), "#E2EAF0")
    text_at(920, 53, "按患者划分，保留每位患者的全部原始样本", 45, True)
    path([(920, 103), (920, 131), (665, 131), (665, 163)])
    arrow(665, 168)
    path([(920, 131), (1560, 131), (1560, 163)])
    arrow(1560, 168)

    box((18, 172, 1312, 270), dev_fill)
    text_at(665, 217, "开发集按患者分成五折，轮流留一折验证", 43, True)
    box((1350, 172, 1770, 314), "#F5F5F3", "#9D9D97")
    text_at(1560, 216, "锁定测试集", 44, True)
    text_at(1560, 270, "患者与开发集无重叠", 35)
    path([(665, 271), (665, 306)])
    arrow(665, 310)

    box((18, 315, 1312, 551), "white")
    draw.line((49, 430, 1280, 430), fill="#CDD7DB", width=3)
    text_at(55, 370, "训练折", 39, True, "#25475B", "lm")
    text_at(245, 370, "增强样本，依次拟合筛选器、标准化器和模型", 39, anchor="lm")
    text_at(55, 487, "验证折", 39, True, "#25475B", "lm")
    text_at(245, 463, "保留原始样本，沿用训练折的特征和尺度", 39, anchor="lm")
    text_at(245, 511, "用已拟合的模型预测并计算 AUC", 39, anchor="lm")
    path([(665, 552), (665, 587)])
    arrow(665, 592)

    box((18, 597, 1312, 737), dev_fill)
    text_at(665, 641, "按五折平均 AUC 选定模型和参数", 43, True)
    text_at(665, 697, "在全部开发集上重新增强、筛选、标准化并训练模型", 39)
    path([(665, 738), (665, 786), (920, 786), (920, 824)])
    path([(1560, 315), (1560, 786), (920, 786)])
    arrow(920, 830)

    box((189, 835, 1651, 931), "#E2EAF0")
    text_at(920, 881, "用重训后的流程预测测试集患者，只计算一次测试 AUC", 43, True)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, dpi=(300, 300), optimize=True)


if __name__ == "__main__":
    assignment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="绘制 Q8 患者分组流程图")
    parser.add_argument("output", nargs="?", type=Path,
                        default=assignment / "图表" / "q8.png")
    draw_workflow(parser.parse_args().output)