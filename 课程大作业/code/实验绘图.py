"""从《对照实验.py》生成的 CSV 重绘论文图 1 至图 6。使用随文结果可跳过训练。
在 code 中运行 python -B 对照实验.py --plots-only --input-results ../实验结果
输出位于工作目录的 six_ec/figures，包含 Word 可用的字体转曲 SVG 和高分辨率 PNG。
"""

import csv
import os
from pathlib import Path
from 数据处理与特征构建 import main, BASE
from 模型训练 import methods
import numpy as np

# 论文插图。所有坐标和版心尺寸按印刷点计算，数据均来自当前分区和结果表。
U = BASE
source = U / "results"
out = U / "figures"
WIDTH = 178 / 25.4 * 72
INK, GRAY = "#162B39", "#455A68"
BLUE, ORANGE, TEAL = "#165F91", "#C95622", "#00817D"
PALE, ACCENT = "#9CB5C5", "#B33122"
DISPLAY = {"Ada": "AdaBoost", "XGB": "XGBoost"}
EC_NAMES = ("氧化还原酶", "转移酶", "水解酶", "裂合酶", "异构酶", "连接酶", "易位酶")


def prepare_plots():
    global plt, Line2D, Patch, out
    cache = U / "plot_cache"
    cache.mkdir(exist_ok=True)
    for k in ("TEMP", "TMP", "TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
        os.environ[k] = str(cache)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    out.mkdir(parents=True, exist_ok=True)
    for filename in ("times.ttf", "timesbd.ttf", "timesi.ttf", "simsun.ttc"):
        path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
        if path.exists():
            fm.fontManager.addfont(str(path))
    if not {"Times New Roman", "SimSun"}.issubset({f.name for f in fm.fontManager.ttflist}):
        raise RuntimeError("绘图需要 Times New Roman 和宋体 SimSun。可用 --no-plots 单独执行统计。")
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimSun", "Arial"],
            "font.size": 9.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "font.weight": "normal",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": GRAY,
            "axes.linewidth": 0.65,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "text.usetex": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "ecfirst",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "figure.facecolor": "white",
        }
    )


def read(key):
    with (source / (key + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def canvas(height):
    return plt.figure(figsize=(WIDTH / 72, height / 72), dpi=300)


def frame(fig, key, title, x, y, w, h, *, indent=27, rise=13):
    """从左上角定位绘图区。面板字母随坐标轴定位，不依赖字号或分辨率换算。"""
    ht = fig.get_figheight() * 72
    ax = fig.add_axes([x / WIDTH, 1 - (y + h) / ht, w / WIDTH, h / ht])
    ax.text(
        -indent / w,
        1 + rise / h,
        key,
        fontweight="bold",
        fontsize=12.5,
        transform=ax.transAxes,
        va="center",
        ha="left",
    )
    if title:
        ax.text(
            (15 - indent) / w,
            1 + rise / h,
            title,
            fontweight="bold",
            fontsize=10,
            transform=ax.transAxes,
            va="center",
            ha="left",
        )
    return ax


def legend(fig, handles, x, y, *, fontsize=9, gap=1.25, handle=1.15):
    return fig.legend(
        handles=handles,
        loc="center",
        ncol=len(handles),
        bbox_to_anchor=(x / WIDTH, 1 - y / (72 * fig.get_figheight())),
        borderaxespad=0,
        borderpad=0,
        handletextpad=0.42,
        handlelength=handle,
        columnspacing=gap,
        fontsize=fontsize,
    )


def categories(ax, labels, *, tilt=0, fontsize=9.2, pad=0.55):
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=fontsize)
    ax.set_xlim(-pad, len(labels) - 1 + pad)
    ax.tick_params(axis="x", length=0, pad=5)
    if tilt:
        plt.setp(
            ax.get_xticklabels(), rotation=tilt, ha="right", va="center", rotation_mode="anchor"
        )


def guides(ax, ticks, *, labels=None):
    ax.set_yticks(ticks, labels=labels)
    ax.grid(axis="y", color="#DFE6E9", linewidth=0.45, zorder=0)


def export(fig, key):
    """图内区域不得越界或交叠。图中矢量文字转曲，避免跨机器替换字体。"""
    fig.canvas.draw()
    bounds = fig.get_window_extent()
    for i, ax in enumerate(fig.axes):
        a = ax.get_window_extent()
        if not (bounds.contains(a.x0, a.y0) and bounds.contains(a.x1, a.y1)):
            raise ValueError(f"{key} 面板超出版心。")
        for other in fig.axes[:i]:
            b = other.get_window_extent()
            if min(a.x1, b.x1) > max(a.x0, b.x0) and min(a.y1, b.y1) > max(a.y0, b.y0):
                raise ValueError(f"{key} 面板相交。")
    for label in fig.findobj(plt.Text):
        if not label.get_visible() or not label.get_text():
            continue
        b = label.get_window_extent()
        if b.x0 < -1 or b.y0 < -1 or b.x1 > bounds.x1 + 1 or b.y1 > bounds.y1 + 1:
            raise ValueError(f"{key} 文字超出版心 {label.get_text()}")
    fig.savefig(out / f"{key}.svg", metadata={"Date": None})
    fig.savefig(out / f"{key}.png", dpi=600)
    plt.close(fig)
    print("完成绘图", out / f"{key}.svg", flush=True)


def heatmap(ax, values, names, rows=main, chosen=()):
    """统一色阶的百分数矩阵。红框只表示按验证集选中的分类器。"""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    cm = LinearSegmentedColormap.from_list(
        "sequence", ["#F6F9FB", "#E2EFF3", "#B0D7DE", "#5FA5B5", "#1C667F", "#0F354C"]
    )
    values = np.asarray(values)
    height, width = values.shape
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError("指标超出概率范围")
    xx, yy = np.meshgrid(np.arange(width + 1), np.arange(height + 1))
    ax.pcolormesh(xx, yy, values, cmap=cm, vmin=0, vmax=1, edgecolors="white", linewidth=0.95)
    ax.set_ylim(height, 0)
    ax.set_xlim(0, width)
    ax.set_yticks(np.arange(height) + 0.5, rows, fontsize=9.05)
    ax.set_xticks(np.arange(width) + 0.5, names, fontsize=9.0)
    ax.tick_params(top=False, bottom=False, labeltop=True, labelbottom=False, length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, j in np.ndindex(values.shape):
        score = values[i, j]
        best = bool(chosen) and j == chosen[i]
        if best:
            ax.add_patch(
                Rectangle((j + 0.033, i + 0.036), 0.934, 0.928, fc="none", ec="#A63910", lw=1.4)
            )
        ax.text(
            j + 0.5,
            i + 0.5,
            f"{100 * score:.1f}",
            color="white" if score >= 0.665 else "#092536",
            fontweight="bold" if best else "normal",
            fontsize=9.5 if chosen else 8.7,
            va="center",
            ha="center",
        )


def dot_axes(ax, labels=main, xmax=1.0, ticks=None):
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=9.1)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, xmax)
    if ticks is None:
        ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E2E7EA", lw=0.45)
    for j in range(len(labels)):
        ax.axhline(j, color="#E7ECEF", lw=0.42, zorder=0)


def single_feature_figure():
    records = read("分类指标")
    by = {(r["stage"], r["feature"], r["method"]): r for r in records}
    selected = {
        r["feature"]: r["method"]
        for r in records
        if r["stage"] == "val" and int(r["selected_for_feature"])
    }
    winners = [methods.index(selected[k]) for k in main]
    fig = canvas(450)
    for col, (p, title) in enumerate([("internal", "内部测试"), ("external", "外部测试")]):
        for row, (metric, name) in enumerate([("accuracy", "准确率"), ("macro_f1", "宏平均 F1")]):
            ax = frame(
                fig,
                "abcd"[row * 2 + col],
                title + "的" + name + "（%）",
                39 + 256 * col,
                44 + 230 * row,
                207,
                169,
                indent=37,
                rise=32,
            )
            values = [[float(by[p, k, m][metric]) for m in methods] for k in main]
            heatmap(ax, values, methods, chosen=winners)
    export(fig, "fig1")


def coverage_figure():
    coverage = read("六肽词表覆盖率")
    layers = read("按六肽覆盖率分层")
    layers = {(r["stage"], int(r["bin"])): r for r in layers if r["feature"] == "6-mer"}
    assert [r["stage"] for r in coverage] == ["train", "val", "internal", "external"]
    fig = canvas(208.5)
    a = frame(fig, "a", "各分区的六肽窗口覆盖率", 45, 50, 186, 134, indent=43, rise=39)
    b = frame(fig, "b", "不同覆盖率下的 6-mer 分类准确率", 289, 50, 210, 120, indent=28, rise=39)
    legend(
        fig,
        [Patch(fc=TEAL, label="已收录"), Patch(fc="#E9E1D8", label="未收录")],
        133,
        31,
        fontsize=8.9,
    )
    legend(
        fig, [Patch(fc=BLUE, label="内部测试"), Patch(fc=ORANGE, label="外部测试")], 394, 31, fontsize=8.9
    )
    dot_axes(a, ["训练集", "验证集", "内部测试", "外部测试"])
    for j, r in enumerate(coverage):
        cov = float(r["coverage"])
        a.barh(j, 1, color="#E9E1D8", height=0.56, edgecolor="none")
        a.barh(j, cov, color=TEAL, height=0.56, edgecolor="none")
        a.text(
            cov - 0.027,
            j,
            f"{cov:.2%}",
            va="center",
            ha="right",
            fontsize=9.25,
            color="white",
            weight="bold",
        )
    # 各覆盖率区间并列展示两个测试集。柱高为准确率，须线为 Wilson 95% 置信区间。
    b.set_xlim(-0.52, 2.52)
    b.set_ylim(0, 0.8)
    ticks = np.arange(0.0, 0.81, 0.2)
    guides(b, ticks, labels=[f"{t:.0%}" for t in ticks])
    b.set_xticks(range(3), ["低于 50%", "50% 至不足 75%", "至少 75%"], fontsize=8.7)
    b.tick_params(axis="x", length=0, pad=15)
    b.tick_params(axis="y", length=0, pad=3)
    b.spines["left"].set_visible(False)
    for i in range(3):
        for part, offset, color in (("internal", -0.205, BLUE), ("external", 0.205, ORANGE)):
            r = layers[part, i]
            n = int(r["n"])
            if n == 0:
                continue
            mid, lo, hi = [float(r[z]) for z in ("accuracy", "lower", "upper")]
            x = i + offset
            b.bar(x, mid, width=0.36, color=color, zorder=2)
            # 高反差误差线在彩色柱内和白底上都能辨认。
            for stroke, weight in (("white", 2.0), (INK, 0.9)):
                b.errorbar(
                    x,
                    mid,
                    yerr=[[mid - lo], [hi - mid]],
                    fmt="none",
                    ecolor=stroke,
                    elinewidth=weight,
                    capthick=weight,
                    capsize=3,
                    zorder=3 if stroke == "white" else 4,
                )
            b.annotate(
                f"{mid:.1%}",
                (x, 0.041),
                xytext=(0, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color="white",
                zorder=5,
            )
            b.annotate(
                f"({n:,})",
                (x, 0),
                xytext=(0, -3.1),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=8.0,
                color=INK,
                annotation_clip=False,
            )
    export(fig, "fig2")


def neighbor_figure():
    """对每条外部序列先找 10 条近邻，再计算属于相同反应大类的平均条数。"""
    rows = read("近邻与分类结果")
    assert [r["feature"] for r in rows] == main
    fig = canvas(259)
    a = frame(fig, "a", "每 10 条近邻中，平均有几条同类酶？", 42, 49, 198, 178, indent=40, rise=38)
    b = frame(fig, "b", "模型判对和误判时，同类近邻各有几条？", 299, 49, 198, 178, indent=40, rise=38)
    for ax in (a, b):
        ax.set_yticks(np.arange(len(rows)), main, fontsize=9.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, 6.5)
        ax.set_xticks(range(7))
        ax.set_xlabel("平均同类近邻数（条）", labelpad=2.5, fontsize=9)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_color(PALE)
        ax.spines["bottom"].set_bounds(0, 6)
        ax.grid(axis="x", color="#DFE6E9", linewidth=0.5, zorder=0)
    random_mean = 10 * float(rows[0]["random_share"])
    legend(
        fig,
        [
            Patch(fc=TEAL, label="全部外部序列"),
            Line2D([], [], color=GRAY, lw=1.0, ls=(0, (3, 2)), label=f"随机抽取 {random_mean:.2f} 条"),
        ],
        125,
        32,
        fontsize=9,
    )
    legend(fig, [Patch(fc=BLUE, label="判对组"), Patch(fc=ORANGE, label="误判组")], 392, 32)

    def count_bar(ax, y, mean, color, height):
        ax.barh(y, mean, height=height, color=color, zorder=2)
        ax.annotate(
            f"{mean:.2f}",
            (mean, y),
            xytext=(3.2, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=color,
            weight="bold",
            fontsize=9.1,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.18),
        )

    for i, r in enumerate(rows):
        mean, correct, wrong = [10 * float(r[x]) for x in ("share10", "correct_10", "incorrect_10")]
        accuracy = float(r["accuracy"])
        if not np.isclose(mean, accuracy * correct + (1 - accuracy) * wrong):
            raise ValueError("两组加权平均与全体同类近邻数不一致。")
        count_bar(a, i, mean, TEAL, 0.50)
        count_bar(b, i - 0.185, correct, BLUE, 0.31)
        count_bar(b, i + 0.185, wrong, ORANGE, 0.31)
    # 参照线贯穿全部六行，位置为随机抽取 10 条训练序列时的同类期望数。
    a.axvline(random_mean, color="white", lw=2.0, zorder=3)
    a.axvline(random_mean, color=GRAY, lw=1.0, ls=(0, (3, 2)), zorder=4)
    export(fig, "fig3")


def classes_figure():
    """每行对应一个酶类。数字为正确识别条数，底色深浅按该类的召回率确定。"""
    from matplotlib.colors import LinearSegmentedColormap

    records = read("逐类指标与混淆矩阵")
    obs = {
        (r["stage"], r["feature"], int(r["ec"])): r
        for r in records
        if int(r["selected_for_feature"])
    }
    cmap = LinearSegmentedColormap.from_list(
        "recovery", ["#F7FAFC", "#D9EBEF", "#98CED2", "#287D8B", "#0F435D"]
    )
    fig = canvas(219)
    for j, (part, title) in enumerate([("internal", "内部测试"), ("external", "外部测试")]):
        sizes = [int(obs[part, main[0], ec]["n"]) for ec in range(1, 8)]
        ax = frame(
            fig, "ab"[j], f"{title}中找回的条数（共 {sum(sizes):,} 条序列）",
            74 + j * 256, 42, 173, 171, indent=72, rise=31,
        )
        counts = np.array([[int(obs[part, f, ec]["hits"]) for f in main] for ec in range(1, 8)])
        ratios = counts / np.array(sizes)[:, None]
        for i, ec in enumerate(range(1, 8)):
            for col, feat in enumerate(main):
                rec = obs[part, feat, ec]
                assert int(rec["n"]) == sizes[i] and np.isclose(float(rec["recall"]), ratios[i, col])
        ax.set_xlim(0, 6)
        ax.set_ylim(7, 0)
        ax.set_axis_off()
        ax.pcolormesh(
            np.arange(7), np.arange(8), ratios,
            cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=0.95,
        )
        ax.text(-2.46, -0.46, "酶类", ha="left", va="center", fontsize=8.8, weight="bold")
        ax.text(-0.54, -0.46, "实际数", ha="center", va="center", fontsize=8.45, weight="bold")
        for col, feat in enumerate(main):
            ax.text(col + 0.5, -0.46, feat, ha="center", va="center", fontsize=8.4, weight="bold")
        for i, (name, total) in enumerate(zip(EC_NAMES, sizes, strict=True)):
            ax.text(-2.46, i + 0.5, name, ha="left", va="center", fontsize=8.35)
            ax.text(-0.54, i + 0.5, f"{total:,}", ha="center", va="center", fontsize=9.1,
                    color=INK, weight="bold")
            ax.plot([-2.47, -0.02], [i, i], lw=0.5, color="#D8E3E7", clip_on=False)
            for col in range(len(main)):
                ax.text(
                    col + 0.5, i + 0.5, f"{counts[i, col]:,}",
                    ha="center", va="center", fontsize=8.85,
                    color="white" if ratios[i, col] >= 0.68 else "#102D3F",
                )
        ax.plot([-2.47, -0.02], [7, 7], lw=0.5, color="#D8E3E7", clip_on=False)
    export(fig, "fig4")


def screening_figure():
    """按每类的模型预测数固定复核规模，比较实际找回数和等量随机抽取的期望数。"""
    records = read("等量复核")
    if len(records) != 7 or any(int(r["n"]) == 0 for r in records):
        raise ValueError("绘制图 5 需七类均有外部测试样本。")
    width, height = 242.0, 211.0
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=300)
    ax = fig.add_axes([70 / width, 29 / height, 168 / width, 159 / height])
    fig.legend(
        handles=[Patch(fc=BLUE, label="按模型复核"), Patch(fc=ORANGE, label="等量随机抽取（期望）")],
        loc="center", bbox_to_anchor=(0.5, 0.951), ncol=2, handletextpad=0.4,
        handlelength=1.05, columnspacing=1.2, borderpad=0, fontsize=8.8, frameon=False,
    )
    ax.set_xlim(0, 108)
    ax.set_ylim(6.5, -0.5)
    ax.set_yticks(range(7), [r["name"] + f" ({int(r['review'])})" for r in records], fontsize=8.35)
    ax.set_xticks(range(0, 101, 20), fontsize=8.35, labels=list(map(str, range(0, 101, 20))))
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", pad=1.5)
    ax.set_xlabel("找回目标酶的数量（条）", labelpad=2.5, fontsize=8.7)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.spines["left"].set_color(PALE)
    ax.grid(axis="x", color="#DEE7EA", lw=0.55, zorder=0)
    for i, r in enumerate(records):
        count = int(r["hits"])
        expected = float(r["random_hits"])
        assert np.isclose(expected, int(r["review"]) * int(r["n"]) / int(r["total"]))
        for y, v, label, color in (
            (i - 0.192, count, str(count), BLUE),
            (i + 0.192, expected, f"{expected:.2f}" if expected else "0", ORANGE),
        ):
            ax.barh(y, v, 0.32, color=color, zorder=2)
            ax.annotate(
                label, (v, y), xytext=(2.5, 0), textcoords="offset points",
                ha="left", va="center", color=color, fontsize=8.0, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.08),
            )
    export(fig, "fig5")


def dataset_figure():
    """按唯一序列统计各大类的占比，以及 EC 编号含未定或暂定部分的序列占比。"""
    names = ("训练集", "验证集", "内部测试集", "外部测试集")
    stages = ("train", "val", "internal", "external")
    records = {r["stage"]: r for r in read("数据集构成")}
    summary = []
    for stage in stages:
        r = records[stage]
        freq = [int(r[f"ec{j}"]) for j in range(1, 8)]
        total, incomplete = int(r["n"]), int(r["incomplete"])
        assert sum(freq) == total and 0 <= incomplete <= total
        summary.append((total, freq, incomplete))
    fig = canvas(213)
    colors = ("#A5BAC9", TEAL, BLUE, ORANGE)
    labels = [f"{name} {v[0]:,} 条" for name, v in zip(names, summary, strict=True)]
    legend(
        fig,
        [Patch(fc=c, label=s) for c, s in zip(colors, labels, strict=True)],
        WIDTH / 2,
        9,
        fontsize=9.1,
        gap=2.0,
    )
    a = frame(fig, "a", "各类酶在不同数据集中的占比", 24, 50, 291, 129, indent=22, rise=18)
    b = frame(fig, "b", "编号含未定或暂定部分的序列占比", 350, 50, 152, 129, indent=22, rise=18)
    categories(a, [f"{s}\nEC {j}" for j, s in enumerate(EC_NAMES, 1)], fontsize=8.3, pad=0.58)
    categories(b, ["训练集", "验证集", "内部\n测试集", "外部\n测试集"], fontsize=8.6, pad=0.55)
    for ax, limit in ((a, 40), (b, 80)):
        ticks = np.arange(5) * (limit // 4)
        guides(ax, ticks, labels=[f"{t}%" for t in ticks])
        ax.set_ylim(0, limit * 1.045)
    for j, (total, counts, incomplete) in enumerate(summary):
        freq = 100 * np.array(counts) / total
        pct = 100 * incomplete / total
        if np.max(freq) > 40 or pct > 80:
            raise ValueError("数据分区占比超出纵轴范围。")
        a.bar(np.arange(7) + (j - 1.5) * 0.198, freq, 0.18, color=colors[j])
        b.bar(j, pct, 0.63, color=colors[j])
        b.annotate(
            f"{pct:.2f}%", (j, pct), xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold",
        )
    export(fig, "fig6")
    return summary


def plot_all(results, destination):
    global source, out
    source = Path(results)
    out = Path(destination)
    prepare_plots()
    single_feature_figure()
    coverage_figure()
    neighbor_figure()
    classes_figure()
    screening_figure()
    dataset_figure()


if __name__ == "__main__":
    plot_all(BASE / "results", BASE / "figures")

