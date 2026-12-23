"""EC 第一级六组序列特征的独立比较。建议用 Python 3.12，在 code 目录运行。

python -m pip install numpy==2.3.5 scipy==1.16.3 scikit-learn==1.7.2 xgboost==3.1.3 matplotlib==3.10.7
python -B 对照实验.py --all --jobs 8    # 从四份固定 CSV 构建六个矩阵、训练、审计和绘图
python -B 对照实验.py --resume --jobs 8 # 同一版本、同一参数条件下续跑
python -B 对照实验.py                    # 仅从本地模型预测重新生成统计及图表
python -B 对照实验.py --plots-only       # 从结果表绘图（指定 --input-results 时无需重新训练）

代码目录与 data 同级，默认使用项目 .tmp/EC六组特征复算/six_ec。
用 --no-plots 可跳过绘图。--input-results 可以指定随文的“实验结果”目录。
--all 将在工作目录重建特征和模型。只在缓存与当前版本、分区和参数完全一致时才可续跑。
训练、验证、内部测试及外部测试固定为四个不相交的分区。所有拟合统计只来自训练集。
每种输入各用 8 个分类器、每个分类器 24 套配置。选择模型只用验证集。
同一 CPU 线程数、软件版本和随机种子有助于减小并行浮点运算造成的差异。
"""

import sys

sys.dont_write_bytecode = True
import argparse
import csv
import json
import hashlib
from pathlib import Path
import 数据处理与特征构建 as data
from 数据处理与特征构建 import BASE, DATA, TABLES, seed, main, dims, build, verify_features
from 模型训练 import (
    CLASSES,
    GRIDS,
    MODEL_DIR,
    STAGES,
    methods,
    train_all,
    load_study,
    read_grid,
    rank,
    grid_for,
    features,
)
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    matthews_corrcoef,
    cohen_kappa_score,
    f1_score,
    confusion_matrix,
)

RES = BASE / "results"
RES.mkdir(exist_ok=True, parents=True)
EC_NAMES = ("氧化还原酶", "转移酶", "水解酶", "裂合酶", "异构酶", "连接酶", "易位酶")
TESTS = ("internal", "external")
LABELS = {"train": "训练集", "val": "验证集", "internal": "内部测试", "external": "外部测试"}


def plan():
    return [(k, m) for k in main for m in methods]


def width(k):
    return dims[k]


def save(name, rows):
    with (RES / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        rows = iter(rows)
        first = next(rows)
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def dump(name, contents):
    (RES / (name + ".json")).write_text(
        json.dumps(contents, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


def predictions(key, method, stage, ix):
    """检查原始行索引和分值，按七列分值逐条重算最终分类标签。"""
    path = MODEL_DIR / key / method / (stage + ".npz")
    with np.load(path, allow_pickle=False) as raw:
        p, score = raw["pred"], raw["score"]
        if (
            not np.array_equal(raw["index"], ix)
            or p.shape != ix.shape
            or score.shape != (len(ix), 7)
            or not np.isfinite(score).all()
            or not np.array_equal(p, score.argmax(1) + 1)
        ):
            raise ValueError(f"预测文件未通过逐行检查 {path}")
        return p, score


def performance(y, p, scores=None):
    cm = np.bincount(7 * (y.astype(int) - 1) + p - 1, minlength=49).reshape(7, 7)
    tp = np.diag(cm)
    n, called = cm.sum(axis=1), cm.sum(axis=0)
    recall = tp / np.maximum(n, 1)
    precision = tp / np.maximum(called, 1)
    f1 = 2 * tp / np.maximum(n + called, 1)
    hits = int(tp.sum())
    macro = float(f1.mean())
    if scores is None:
        return dict(accuracy=hits / len(y), macro_f1=macro)
    # 七类各自对其余六类，保留同分名次。SVM 直接用判别值，不拟合概率校准器。
    true_ovr = (y[:, None] == CLASSES[None, :]).astype(int)
    auc = roc_auc_score(true_ovr, scores, average=None)
    ap = average_precision_score(true_ovr, scores, average=None)
    interval = binomtest(hits, len(y)).proportion_ci(method="wilson")
    result = dict(
        n=len(y),
        hits=hits,
        accuracy=hits / len(y),
        lower=float(interval.low),
        upper=float(interval.high),
        macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),
        macro_f1=macro,
        weighted_f1=float(np.average(f1, weights=n)),
        mcc=float(matthews_corrcoef(y, p)),
        kappa=float(cohen_kappa_score(y, p, labels=CLASSES)),
        macro_roc_auc=float(auc.mean()),
        macro_ap=float(ap.mean()),
    )
    rows = [
        dict(
            ec=i + 1,
            n=int(n[i]),
            called=int(called[i]),
            hits=int(tp[i]),
            precision=float(precision[i]),
            recall=float(recall[i]),
            f1=float(f1[i]),
            roc_auc=float(auc[i]),
            ap=float(ap[i]),
            **{f"pred_{j + 1}": int(cm[i, j]) for j in range(7)},
        )
        for i in range(7)
    ]
    return result, rows


def select_models(val_ix, y_val):
    """重算每个候选的验证指标。先选配置，再在各输入内选分类器，最后选单特征参照。"""
    candidates, selected = [], {}
    for key, method in plan():
        folder = MODEL_DIR / key / method
        grid = grid_for(key, method)
        report = read_grid(key, method)
        if (
            report != json.loads((folder / "locked.json").read_text("utf-8"))
            or (key, method, seed) != (report["key"], report["method"], report["seed"])
            or [row["params"] for row in report["grid"]] != grid
        ):
            raise ValueError(f"候选和锁定文件不符 {key} {method}")
        with np.load(folder / "candidates.npz", allow_pickle=False) as raw:
            preds = raw["pred"]
            if (
                not np.array_equal(raw["index"], val_ix)
                or preds.shape != (len(grid), len(val_ix))
                or not np.isin(preds, CLASSES).all()
            ):
                raise ValueError(f"候选预测列错位 {key} {method}")
        rows = []
        for i, params in enumerate(grid):
            stats = performance(y_val, preds[i])
            if not np.allclose(rank(stats), rank(report["grid"][i]), rtol=0, atol=1e-12):
                raise ValueError(f"验证指标未复现 {key} {method} {i + 1}")
            rows.append(
                dict(
                    feature=key,
                    method=method,
                    dim=width(key),
                    candidate=i + 1,
                    params=json.dumps(params, ensure_ascii=False, sort_keys=True),
                    **stats,
                )
            )
        index = max(range(len(grid)), key=lambda i: rank(rows[i]))
        p = predictions(key, method, "val", val_ix)[0]
        if report["best"] != index or not np.array_equal(preds[index], p):
            raise ValueError(f"验证入选项不一致 {key} {method}")
        if key in main:
            candidates.extend(dict(**r, selected=int(i == index)) for i, r in enumerate(rows))
            selected[key, method] = dict(
                **rows[index],
                first_accuracy=rows[0]["accuracy"],
                improvement_pp=100 * (rows[index]["accuracy"] - rows[0]["accuracy"]),
            )
    winners = {key: max((selected[key, m] for m in methods), key=rank) for key in features}
    chosen = dict(
        per_method={m: max((selected[k, m] for k in main), key=rank) for m in methods},
        best=max((winners[k] for k in main), key=rank),
        per_feature={k: winners[k] for k in main},
    )
    if len(candidates) != len(features) * sum(map(len, GRIDS.values())) or len(selected) != 48:
        raise ValueError("候选数或入选数不符合实验设计。")
    save("tuning_grid", candidates)
    save("selected_params", selected.values())
    dump("selection", chosen)
    print("验证入选", chosen["best"], flush=True)
    return chosen


def with_aupr(rows):
    """为各组模型计算七类 PR 曲线梯形面积的宏平均，保留原有 AP。"""
    entries = list(rows)
    with np.load(BASE / "split.npz", allow_pickle=False) as split:
        labels = split["y"]
        by_stage = {stage: split[stage] for stage in STAGES}
    out_rows = []
    for row in entries:
        ix = by_stage[row["stage"]]
        truth = labels[ix]
        pred, scores = predictions(row["feature"], row["method"], row["stage"], ix)
        if len(ix) != int(row["n"]) or np.count_nonzero(pred == truth) != int(row["hits"]):
            raise ValueError("入选模型统计量与预测分值对应的记录不符。")
        areas = []
        for j, cls in enumerate(CLASSES):
            target = truth == cls
            if not target.any() or target.all():
                raise ValueError("逐类 AUPR 需要同时包含正例与负例。")
            precision, recall, _ = precision_recall_curve(target, scores[:, j])
            areas.append(auc(recall, precision))
        out_rows.append({**row, "macro_aupr": float(np.mean(areas))})
    return out_rows


def same_class_fraction(reference, queries, reference_y, query_y, sizes=(5, 10, 20)):
    """仅用于描述特征空间。每个查询权重相同，距离并列的边界记录平分剩余权重。"""
    from scipy.spatial.distance import cdist

    if len(reference) < max(sizes) or min(sizes) < 1:
        raise ValueError("要比较的训练记录数不合适。")
    ref = np.asarray(reference)
    q = np.ascontiguousarray(queries, dtype=np.float64)
    fractions = np.empty((len(q), len(sizes)), dtype=float)
    ties = np.zeros(len(sizes), dtype=int)
    # 平方距离的顺序与欧氏距离相同。用双精度直接累加分量差，分批控制内存。
    for start in range(0, len(q), 24):
        stop = min(len(q), start + 24)
        distances = np.empty((stop - start, len(ref)), dtype=np.float64)
        for lo in range(0, len(ref), 8192):
            hi = min(lo + 8192, len(ref))
            distances[:, lo:hi] = cdist(q[start:stop], ref[lo:hi], metric="sqeuclidean")
        limits = np.array(sizes) - 1
        cuts = np.partition(distances, limits, axis=1)[:, limits]
        for j, (d, bounds) in enumerate(zip(distances, cuts, strict=True), start):
            candidates = np.flatnonzero(d <= bounds.max())
            small = d[candidates]
            same = reference_y[candidates] == query_y[j]
            for col, (k, lim) in enumerate(zip(sizes, bounds, strict=True)):
                closer, boundary = small < lim, small == lim
                left = k - int(closer.sum())
                n_tied = int(boundary.sum())
                if not 0 < left <= n_tied:
                    raise ValueError("距离排序与边界样本数不一致。")
                ties[col] += int(left < n_tied)
                fractions[j, col] = (same[closer].sum() + left * same[boundary].sum() / n_tied) / k
    return fractions, ties


def representation_check(x, rows, train_y, test):
    """十六字节摘要仅作索引，再检查所有匹配项，排除不同向量共享摘要的可能。"""

    def signature(a):
        if a.dtype.kind == "f" and (a == 0).any():
            a = a.copy()
            a[a == 0] = 0.0
        return hashlib.blake2b(a, digest_size=16).digest()

    by = {}
    counts = {}
    ex_match = 0
    for j, i in enumerate(rows):
        sig = signature(x[i])
        if sig not in by:
            by[sig] = j
        else:
            h = by[sig]
            assert np.array_equal(x[rows[h]], x[i])
            counts.setdefault(h, [h]).append(j)
    for i in test:
        sig = signature(x[i])
        if sig in by:
            assert np.array_equal(x[rows[by[sig]]], x[i])
            ex_match += 1
    diff = [ids for ids in counts.values() if len(set(train_y[ids])) > 1]
    return dict(
        n_train=len(rows),
        unique=len(by),
        repeated_vectors=len(counts),
        repeated_rows=sum(map(len, counts.values())),
        multiclass_vectors=len(diff),
        multiclass_rows=sum(map(len, diff)),
        external_exact=ex_match,
    )


def split_check():
    """分别检查序列、登录号、统计特征或编号序列的跨分区重复，不使用类别选样。"""
    data.check_token_cache()
    ids, _, lengths, seqs, split = data._read_tables()
    # _read_tables 已逐表验证全部字段、登录号及原始序列互不重复。
    seq_info = dict(
        records=len(ids),
        unique_ids=len(set(ids)),
        unique_sequences=len(set(seqs)),
        train_only_vocabulary=True,
        vocab_sha256=data.EXPECTED_VOCAB,
        input_digests=data.RECORD_HASH,
    )
    dump("数据划分核验", seq_info)
    del seqs
    details = []
    records = []
    from itertools import combinations

    for key in main:
        a = np.load(BASE / (key + ".npy"), mmap_mode="r", allow_pickle=False)

        def signature(row):
            if row.dtype.kind == "f":
                row = row.copy()
                row[row == 0] = 0.0
            return hashlib.blake2b(row, digest_size=16).digest()

        signatures = [signature(r) for r in a]
        for left, right in combinations(split, 2):
            one = {signatures[i]: int(i) for i in split[left]}
            count = 0
            for j in split[right]:
                i = one.get(signatures[j])
                if i is None:
                    continue
                if not np.array_equal(a[i], a[j]):
                    raise ValueError("摘要相同但原始向量不一致。")
                count += 1
                details.append(
                    dict(
                        feature=key,
                        reference=left,
                        query=right,
                        reference_example_id=ids[i],
                        query_id=ids[j],
                        ref_length=int(lengths[i]),
                        query_length=int(lengths[j]),
                    )
                )
            records.append(
                dict(
                    feature=key,
                    reference=left,
                    query=right,
                    n=len(split[right]),
                    exact_vector_matches=count,
                    matched_share=count / len(split[right]),
                )
            )
            del one
        del a, signatures
        print("核对跨分区重复", key, flush=True)
    save("跨分区重复检查", records)
    if details:
        save("跨分区相同向量明细", details)
    return details


def validation_stability(ids, truth, val_ix, chosen):
    """只在验证分区中去掉与训练集完全同向量的样本，复算全部候选的排序稳定性。"""
    rows = read("跨分区相同向量明细") if (RES / "跨分区相同向量明细.csv").is_file() else []
    matched = {r["query_id"] for r in rows if r["reference"] == "train" and r["query"] == "val"}
    keep = ~np.isin(ids[val_ix], list(matched))
    valid = truth[keep]
    revised = {}
    checks = []
    for k, m in plan():
        folder = MODEL_DIR / k / m
        with np.load(folder / "candidates.npz", allow_pickle=False) as batch:
            if not np.array_equal(batch["index"], val_ix):
                raise ValueError("验证样本顺序不一致")
            predictions_val = batch["pred"][:, keep]
        scores = [performance(valid, one) for one in predictions_val]
        prior = read_grid(k, m)["best"]
        revised_index = max(range(len(scores)), key=lambda i: rank(scores[i]))
        row = dict(
            feature=k,
            method=m,
            n=len(val_ix),
            excluded=int((~keep).sum()),
            retained=len(valid),
            original_index=prior + 1,
            revised_index=revised_index + 1,
            changed=int(prior != revised_index),
            original_retained_accuracy=scores[prior]["accuracy"],
            **scores[revised_index],
        )
        revised[k, m] = row
        checks.append(row)
    leaders = {k: max((revised[k, m] for m in methods), key=rank) for k in main}
    best = max(leaders.values(), key=rank)
    for r in checks:
        k, m = r["feature"], r["method"]
        r.update(
            original_for_feature=int(chosen["per_feature"][k]["method"] == m),
            revised_for_feature=int(r is leaders[k]),
            original_overall=int(chosen["best"]["feature"] == k and chosen["best"]["method"] == m),
            revised_overall=int(r is best),
        )
    save("排除相同向量后的验证排序", checks)
    print(
        "验证集排序复核",
        len(valid),
        best["feature"],
        best["method"],
        best["revised_index"],
        flush=True,
    )


def sensitivity(chosen, ids, y, split):
    """事后核对表征重复对测试指标的影响。固定已选模型，六组在同一批序列上复算。"""
    if not (RES / "跨分区重复检查.csv").is_file():
        split_check()
    matches = read("跨分区相同向量明细") if (RES / "跨分区相同向量明细.csv").is_file() else []
    summaries = []
    for p in TESTS:
        ix = split[p]
        # 仅按与训练、验证分区中向量是否完全一致标记，不利用测试标签或测试预测。
        excluded = {
            r["query_id"] for r in matches if r["query"] == p and r["reference"] in ("train", "val")
        }
        keep = ~np.isin(ids[ix], list(excluded))
        for k in main:
            m = chosen["per_feature"][k]["method"]
            pred = predictions(k, m, p, ix)[0]
            raw = performance(y[ix], pred)
            sub = performance(y[ix][keep], pred[keep])
            summaries.append(
                dict(
                    stage=p,
                    feature=k,
                    method=m,
                    n=len(ix),
                    excluded=int((~keep).sum()),
                    retained=int(keep.sum()),
                    accuracy=raw["accuracy"],
                    macro_f1=raw["macro_f1"],
                    retained_accuracy=sub["accuracy"],
                    retained_macro_f1=sub["macro_f1"],
                    delta_pp=100 * (sub["accuracy"] - raw["accuracy"]),
                )
            )
    save("排除跨分区相同向量的复核", summaries)


def neighborhood(x, ids, y, split):
    """距离仅作事后分析，先保存近邻同类比例，再与各模型的判别结果对照。"""
    t, e = split["train"], split["external"]
    chance = float(np.mean((np.bincount(y[t], minlength=8) / len(t))[y[e]]))
    records = []
    for k in main:
        a = x[k]
        stats = representation_check(a, t, y[t], e)
        share, ties = same_class_fraction(a[: len(t)], a[e], y[t], y[e])
        assert np.isfinite(share).all() and np.all((share >= 0) & (share <= 1))
        save(
            "近邻逐条_" + k,
            [
                dict(id=ids[r], truth=int(y[r]), share5=s[0], share10=s[1], share20=s[2])
                for r, s in zip(e, share, strict=True)
            ],
        )
        records.append(
            dict(
                feature=k,
                dim=dims[k],
                **stats,
                random_share=chance,
                share5=share[:, 0].mean(),
                share10=share[:, 1].mean(),
                share20=share[:, 2].mean(),
                ties5=int(ties[0]),
                ties10=int(ties[1]),
                ties20=int(ties[2]),
            )
        )
        print("特征近邻核验", k, stats, flush=True)
    save("特征重复与近邻", records)


def feature_qc():
    """各分区只查冻结词表。覆盖率的分母为窗口总数，按重复次数计入。"""
    ids, y, length, seqs, split = data._read_tables()
    info = json.loads((BASE / "encoding.json").read_text(encoding="utf-8"))
    assert (info["sequences"], info["fit_partition"], info["train_hash"]) == (
        len(split["train"]),
        "train",
        TABLES["train"][2],
    )
    assert info["transform_only"] == ["val", "internal", "external"]
    with data.VOCAB_FILE.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == info["vocabulary_sha256"]
    cover = []
    for p, ix in split.items():
        d = info[p]
        count = d["windows"]
        assert len(ix) == d["n"] and int(np.sum(length[ix] - 5)) == count
        cover.append(
            dict(
                stage=p,
                n=len(ix),
                windows=count,
                unknown=d["unknown"],
                known=count - d["unknown"],
                unseen_share=d["unknown"] / count,
                coverage=1 - d["unknown"] / count,
                padded=d["padded"],
                truncated=d["truncated"],
                empty=d["empty"],
            )
        )
    save("六肽词表覆盖率", cover)
    dump("六肽词表信息", info)
    query = []
    for part in TESTS:
        ix = split[part]
        for lo in range(0, len(ix), 512):
            block = ix[lo : lo + 512]
            c, r, _ = data._window_codes([seqs[j] for j in block])
            known = np.bincount(r[data.vocabulary()[c] > 0], minlength=len(block))
            for j, m in zip(block, known, strict=True):
                n = int(length[j]) - 5
                query.append(
                    dict(stage=part, id=ids[j], total=n, known=int(m), coverage=float(m / n))
                )
        assert (
            sum(v["total"] - v["known"] for v in query if v["stage"] == part)
            == info[part]["unknown"]
        )
    save("测试序列六肽覆盖率", query)
    with data.VOCAB_FILE.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == info["vocabulary_sha256"]
    features_hash = {}
    for key in main:
        with (BASE / (key + ".npy")).open("rb") as fp:
            features_hash[key] = hashlib.file_digest(fp, "sha256").hexdigest()
    dump("矩阵校验", features_hash)
    del seqs, ids, y, length, query
    data._vocabulary = None
    x, ids, y, split = load_study()
    neighborhood(x, ids, y, split)
    del x
    split_check()


def read(key):
    with (RES / (key + ".csv")).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def feature_diagnostics(chosen, y, ids, split):
    checks = read("特征重复与近邻")
    assert [r["feature"] for r in checks] == main
    neighbors = []
    ix = split["external"]
    for row in checks:
        k = row["feature"]
        m = chosen["per_feature"][k]["method"]
        p = predictions(k, m, "external", ix)[0]
        rows = read("近邻逐条_" + k)
        assert [r["id"] for r in rows] == ids[ix].tolist()
        right = p == y[ix]
        result = dict(
            **row, method=m, n_external=len(ix), hits=int(right.sum()), accuracy=float(right.mean())
        )
        for size in (5, 10, 20):
            vals = np.asarray([float(r[f"share{size}"]) for r in rows])
            for tag, mask in (("correct", right), ("incorrect", ~right)):
                result[f"{tag}_{size}"] = float(vals[mask].mean()) if mask.any() else None
        neighbors.append(result)
    save("近邻与分类结果", neighbors)
    split_rows = read("测试序列六肽覆盖率")
    out = []
    for p in TESTS:
        a = split[p]
        sub = [q for q in split_rows if q["stage"] == p]
        assert [q["id"] for q in sub] == ids[a].tolist()
        cov = np.asarray([float(q["coverage"]) for q in sub])
        group = np.digitize(cov, bins=(0.50, 0.75))
        for k in main:
            m = chosen["per_feature"][k]["method"]
            pred = predictions(k, m, p, a)[0]
            for j in range(3):
                mask = group == j
                n = int(mask.sum())
                c = int(np.count_nonzero(pred[mask] == y[a][mask]))
                ci = binomtest(c, n).proportion_ci(method="wilson") if n else None
                out.append(
                    dict(
                        stage=p,
                        feature=k,
                        method=m,
                        bin=j,
                        n=n,
                        hits=c,
                        accuracy=c / n if n else None,
                        lower=ci.low if ci else None,
                        upper=ci.high if ci else None,
                    )
                )
    save("按六肽覆盖率分层", out)


def comparison_tables(results, chosen):
    """将验证记录与两套测试结果横向对齐，便于直接核对论文表和汇报。"""
    results_by = {(r["feature"], r["method"], r["stage"]): r for r in results}
    records, lines = [], []
    for k, m in plan():
        v, a, b = [results_by[k, m, s] for s in STAGES]
        assert (
            abs(v["accuracy"] - read_grid(k, m)["grid"][read_grid(k, m)["best"]]["accuracy"])
            < 1e-12
        )
        intro = {"特征": k, "输入维度": dims[k], "分类器": m}
        scores = {
            "验证准确率": f"{v['accuracy']:.4%}",
            "验证宏平均F1": f"{v['macro_f1']:.4f}",
            "内部测试判对数": a["hits"],
            "内部测试样本数": a["n"],
            "内部测试准确率": f"{a['accuracy']:.4%}",
            "内部测试宏平均F1": f"{a['macro_f1']:.4f}",
            "外部测试判对数": b["hits"],
            "外部测试样本数": b["n"],
            "外部测试准确率": f"{b['accuracy']:.4%}",
            "外部测试宏平均F1": f"{b['macro_f1']:.4f}",
            "外部减内部（百分点）": round(100 * (b["accuracy"] - a["accuracy"]), 4),
        }
        row = {
            **intro,
            **scores,
            "该组特征的入选模型": "是" if a["selected_for_feature"] else "否",
            "验证集全局入选": "是" if a["overall_model"] else "否",
        }
        records.append(row)
        if a["selected_for_feature"]:
            assert chosen["per_feature"][k]["method"] == m
            lines.append({**intro, **scores, "验证集全局入选": row["验证集全局入选"]})
    assert (
        len(records) == 48
        and len(lines) == 6
        and sum(r["验证集全局入选"] == "是" for r in lines) == 1
    )
    save("六组特征对照", lines)
    save("48种组合的分类结果", records)


def evaluate(use_qc=False):
    x, ids, y, split = load_study()
    v = split["val"]
    chosen = select_models(v, y[v])
    # 所有选择均在这里结束。后续只生成描述性结果或配对比较。
    best = chosen["best"]
    results = []
    classes = []
    for stage in STAGES:
        idx = split[stage]
        truth = y[idx]
        detailed = dict(id=ids[idx], truth=truth)
        for k, m in plan():
            pred, scores = predictions(k, m, stage, idx)
            stats, rows = performance(truth, pred, scores)
            assert np.isclose(
                stats["macro_f1"],
                f1_score(truth, pred, labels=CLASSES, average="macro", zero_division=0),
            )
            report = read_grid(k, m)
            assert (
                abs(rank(report["grid"][report["best"]])[0] - rank(stats)[0]) < 1e-12
                if stage == "val"
                else True
            )
            lead = chosen["per_feature"][k]["method"] == m
            tops = chosen["per_method"][m]["feature"] == k
            info = dict(
                feature=k,
                method=m,
                stage=stage,
                dim=dims[k],
                selected_for_feature=int(lead),
                selected_for_method=int(tops),
                overall_model=int(best["feature"] == k and best["method"] == m),
            )
            results.append({**info, **stats})
            cm = confusion_matrix(truth, pred, labels=CLASSES)
            assert np.array_equal(cm, np.array([[r[f"pred_{i}"] for i in CLASSES] for r in rows]))
            for r in rows:
                classes.append({**info, **r})
            detailed[k + "_" + m] = pred
        save(
            LABELS[stage] + "逐条预测",
            (
                dict(zip(detailed, values, strict=True))
                for values in zip(*detailed.values(), strict=True)
            ),
        )
        print("核验完成", stage, len(idx), flush=True)
    results = with_aupr(results)
    comparison_tables(results, chosen)
    save("分类指标", results)
    save("逐类指标与混淆矩阵", classes)
    save(
        "表1_每组特征的入选模型",
        [
            r
            for k in main
            for r in results
            if r["feature"] == k and r["stage"] in TESTS and r["selected_for_feature"]
        ],
    )
    save(
        "表2_入选模型分大类结果",
        [
            r
            for i in CLASSES
            for r in classes
            if r["ec"] == i and r["stage"] in TESTS and r["overall_model"]
        ],
    )
    save("表4_各分类器入选参数", [chosen["per_method"][m] for m in methods])
    screening_summary(classes)
    # 与 AAC 在同一分类器下比较，仅在全部模型锁定后统计。差值由未舍入结果计算。
    delta = []
    for p in TESTS:
        ix = split[p]
        for m in methods:
            standard = predictions("AAC", m, p, ix)[0] == y[ix]
            for k in main[1:]:
                hit = predictions(k, m, p, ix)[0] == y[ix]
                plus = int(np.count_nonzero(hit & ~standard))
                loss = int(np.count_nonzero(~hit & standard))
                delta.append(
                    dict(
                        stage=p,
                        method=m,
                        feature=k,
                        n=len(ix),
                        new_hits=plus,
                        new_misses=loss,
                        net_hits=plus - loss,
                        delta_pp=(plus - loss) / len(ix) * 100,
                    )
                )
    save("相对AAC的配对变化", delta)
    param_sets = len(main) * len(methods) * 24
    assert (
        len(results) == 144
        and len(classes) == 1008
        and len(read("tuning_grid")) == param_sets == 1152
    )
    if not use_qc:
        feature_qc()
    feature_diagnostics(chosen, y, ids, split)
    sensitivity(chosen, ids, y, split)
    validation_stability(ids, y[v], v, chosen)
    dataset = []
    for part, (name, n, _) in TABLES.items():
        with (DATA / name).open(encoding="utf-8-sig", newline="") as handle:
            full = list(csv.DictReader(handle))
        row = dict(stage=part, n=n)
        for ec in CLASSES:
            row[f"ec{ec}"] = int(np.count_nonzero(y[split[part]] == ec))
        row["incomplete"] = sum(r["complete"] == "0" for r in full)
        row["multiple"] = sum(r["one_code"] == "0" for r in full)
        row["both"] = sum(r["one_code"] == "0" and r["complete"] == "0" for r in full)
        row["short"] = sum(len(r["seq"]) <= 30 for r in full)
        dataset.append(row)
    save("数据集构成", dataset)
    import xgboost, sklearn, scipy, platform

    dump(
        "实验配置",
        dict(
            seed=seed,
            features=dims,
            methods=methods,
            configs_each=24,
            combinations=len(plan()),
            parameter_sets=param_sets,
            fit="train",
            selection="val",
            test=list(TESTS),
            python=platform.python_version(),
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            scipy=scipy.__version__,
            xgboost=xgboost.__version__,
            xgb_device=read_grid("AAC", "XGB").get("xgb_device"),
        ),
    )
    print("全部候选均经逐条复算。锁定模型", best["feature"], best["method"], flush=True)


def screening_summary(rows):
    selected = [r for r in rows if r["stage"] == "external" and int(r["overall_model"])]
    N = sum(int(r["n"]) for r in selected)
    assert len(selected) == 7 and N == TABLES["external"][1] == sum(
        int(r["called"]) for r in selected
    )
    screen = []
    for r in selected:
        ec = int(r["ec"])
        n, rev, hits = map(int, (r["n"], r["called"], r["hits"]))
        chance = rev * n / N
        screen.append(
            dict(
                ec=ec,
                name=EC_NAMES[ec - 1],
                feature=r["feature"],
                method=r["method"],
                total=N,
                n=n,
                review=rev,
                hits=hits,
                missed=n - hits,
                false_positives=rev - hits,
                random_hits=chance,
                recall=hits / n,
                expected_recall=rev / N,
                precision=(hits / rev if rev else 0.0),
                enrichment=hits / chance if chance else None,
            )
        )
    save("等量复核", screen)
    return screen


def cli():
    global RES
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--plots-only", action="store_true")
    modes.add_argument("--screening", action="store_true")
    modes.add_argument(
        "--audit-splits", action="store_true", help="复核登录号、序列及各组向量的跨分区重复"
    )
    modes.add_argument("--feature-qc", action="store_true", help="计算覆盖率、训练集重复和外部近邻")
    ap.add_argument("--reuse-qc", action="store_true", help="仅在已核对特征矩阵相同时复用近邻分析")
    ap.add_argument("--input-results", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--xgb-device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    print("工作目录", BASE, flush=True)
    if args.input_results is not None:
        if not args.plots_only:
            ap.error("--input-results 只用于 --plots-only")
        RES = args.input_results.resolve()
        if (RES / "明细" / "分类指标.csv").is_file():
            RES = RES / "明细"
    if args.audit_splits:
        split_check()
        return
    if args.feature_qc:
        feature_qc()
        return
    if args.screening:
        screening_summary(read("逐类指标与混淆矩阵"))
        return
    if args.all or args.resume:
        if args.all or not (BASE / "encoding.json").is_file():
            build()
        verify_features()
        train_all(jobs=args.jobs, resume=args.resume, xgb_device=args.xgb_device)
    if not args.plots_only:
        if args.reuse_qc:
            hashes = json.loads((RES / "矩阵校验.json").read_text(encoding="utf-8"))
            for name in main:
                with (BASE / (name + ".npy")).open("rb") as fp:
                    assert hashlib.file_digest(fp, "sha256").hexdigest() == hashes[name]
        evaluate(use_qc=args.reuse_qc)
    if not args.no_plots:
        from 实验绘图 import plot_all

        plot_all(RES, BASE / "figures")


if __name__ == "__main__":
    cli()
