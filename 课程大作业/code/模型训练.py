"""一级 EC 单标签分类器的训练、验证集选参和预测。

先用 数据处理与特征构建.py 生成矩阵，再运行以下命令。
    python -B 模型训练.py --jobs 2              # 训练全部模型，默认 CPU
    python -B 模型训练.py --method RF --feature AAC  # 仅调一种输入和方法
    python -B 模型训练.py --method XGB --xgb-device cuda  # 可选 GPU
    python -B 模型训练.py --predict 查询.fasta   # 采用验证集入选的单组模型
    python -B 模型训练.py --predict 查询.fasta --method RF --feature AAC

按验证集 Accuracy、Macro F1 和预设顺序选择参数。六组特征分别建模，使用同一批序列。
新序列预测只拟合指定的已选配置，不重新调参。

Python 3.12，NumPy 2.3.5，scikit-learn 1.7.2，XGBoost 3.1.3。
每组特征独立选参，缓存分开存放。
"""

import sys

sys.dont_write_bytecode = True

import argparse
from copy import copy
import csv
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import warnings

from 数据处理与特征构建 import (
    AA,
    dtype_for,
    check_token_cache,
    BASE,
    DATA,
    TABLES,
    WORK,
    dims,
    encode,
    main,
    read_inputs,
    seed,
)
import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

methods = ["LR", "SVM", "NB", "DT", "RF", "ET", "Ada", "XGB"]
features = list(main)

STAGES = ("val", "internal", "external")
PARTS = {key: spec[1] for key, spec in TABLES.items()}
MODEL_DIR = BASE / "models"
CLASSES = np.arange(1, 8)
# 声明候选的顺序也规定验证准确率、宏 F1 同时打平时的优先级。
# 每个分类器在每一种输入上评估 24 项配置。树数或轮数取同一拟合轨迹的指定前缀。
TREE_SIZES = (16, 32, 48, 64, 96, 128)
GRIDS = {
    "LR": [
        dict(C=c, class_weight=w)
        for w in (None, "balanced")
        for c in (1e-3, 1e-5, 3e-5, 1e-4, 3e-4, 3e-3, 1e-2, 3e-2, 1e-1)
    ],
    "SVM": [
        dict(C=c, class_weight=w)
        for w in (None, "balanced")
        for c in (1e-4, 1e-6, 3e-6, 1e-5, 3e-5, 3e-4, 1e-3, 3e-3, 1e-2)
    ],
    "NB": [
        dict(var_smoothing=v, prior=p)
        for p in ("empirical", "uniform")
        for v in (1e-9, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
    ],
    "DT": [
        dict(min_samples_leaf=leaf, max_depth=d, splitter=split)
        for split in ("best", "random")
        for leaf in (1, 4, 8)
        for d in (12, 18, 24, None)
    ],
    **{
        key: [
            dict(max_depth=d, max_features=f, n_estimators=n)
            for d in (20, None)
            for f in ("sqrt", "log2")
            for n in TREE_SIZES
        ]
        for key in ("RF", "ET")
    },
    "Ada": [
        dict(max_depth=d, learning_rate=r, n_estimators=n)
        for d in (1, 3, 5, 7)
        for r in (0.5, 1.0)
        for n in (20, 40, 80)
    ],
    "XGB": [
        dict(max_depth=d, learning_rate=r, n_estimators=n)
        for d in (6, 10)
        for r in (0.15, 0.3)
        for n in (30, 60, 100, 150, 210, 280)
    ],
}
# 线性模型和高斯朴素贝叶斯各补充 6 项。
for name, points in (("LR", (5e-4, 5e-3, 5e-2)), ("SVM", (5e-5, 5e-4, 5e-3))):
    GRIDS[name].extend(dict(C=c, class_weight=w) for w in (None, "balanced") for c in points)
GRIDS["NB"].extend(
    dict(var_smoothing=v, prior=pr) for pr in ("empirical", "uniform") for v in (3e-5, 3e-2, 1.0)
)
assert list(GRIDS) == methods and all(len(g) == 24 for g in GRIDS.values())


def load_study():
    """确认四张表与特征缓存逐行对应，防止旧划分或过期标签混入训练。"""
    index_file = BASE / "split.npz"
    if not index_file.is_file() or not all((BASE / (k + ".npy")).is_file() for k in main):
        raise FileNotFoundError(
            "缺少划分或单组特征文件，请先运行 python -B 数据处理与特征构建.py。"
        )
    check_token_cache()
    ids, y, lengths = read_inputs()
    ids, y = np.asarray(ids), np.asarray(y)
    with np.load(index_file, allow_pickle=False) as meta:
        if not all(
            np.array_equal(meta[key], values)
            for key, values in (("ids", ids), ("y", y), ("lengths", lengths))
        ):
            raise ValueError("缓存中的登录号、类别或长度与四表不符，请重新构建特征。")
        split = {key: meta[key] for key in PARTS}
    start = 0
    for name, count in PARTS.items():
        index = split[name]
        if index.dtype.kind not in "iu" or not np.array_equal(
            index, np.arange(start, start + count)
        ):
            raise ValueError(f"{name} 的行号与四表顺序不一致，请重新构建特征。")
        start += count
    x = {key: np.load(BASE / (key + ".npy"), mmap_mode="r", allow_pickle=False) for key in main}
    if any(x[k].shape != (start, dims[k]) or x[k].dtype != dtype_for(k) for k in main):
        raise ValueError("单组特征尺寸或类型不正确。")
    if y.shape != (start,) or not np.isin(y, CLASSES).all():
        raise ValueError("样本数量或 EC 编号超出范围。")
    return x, ids, y, split


def save_npz(path, **arrays):
    pending = path.with_suffix(".partial.npz")
    np.savez(pending, **arrays)
    os.replace(pending, path)


def save_json(path, contents):
    pending = path.with_suffix(".partial.json")
    pending.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    os.replace(pending, path)


def read_grid(key, method):
    return json.loads((MODEL_DIR / key / method / "grid.json").read_text("utf-8"))


def rank(row):
    return row["accuracy"], row["macro_f1"]


def validate(folder, key, method, grid, val_ix, truth, produce):
    """仅用验证集标签选参。生成器逐项给出验证分值，保存入选模型的状态。"""
    rows, preds = [], []
    winner, best, val_score = None, None, None
    timer = time.perf_counter()
    for i, (params, score, state) in enumerate(produce):
        if params != grid[i]:
            raise ValueError("实际训练顺序与声明的参数顺序不一致。")
        pred = np.argmax(score, axis=1).astype(np.int8) + 1
        if score.shape != (len(val_ix), 7) or not np.isfinite(score).all():
            raise ValueError(f"{key} {method} 的分值有误。")
        acc = float(accuracy_score(truth, pred))
        f1 = float(f1_score(truth, pred, average="macro", labels=CLASSES, zero_division=0))
        row = dict(
            params=params,
            accuracy=acc,
            macro_f1=f1,
            seconds=time.perf_counter() - timer,
        )
        rows.append(row)
        preds.append(pred)
        if best is None or rank(row) > rank(rows[best]):
            # 冻结当前树列表，避免后续 warm_start 修改已选配置。
            if method in ("RF", "ET") and hasattr(state, "estimators_"):
                winner = copy(state)
                winner.estimators_ = list(state.estimators_)
            else:
                winner = state
            best, val_score = i, score.copy()
        print(
            f"{key:12s} {method:4s} {i + 1}/{len(grid)}   验证 Acc={acc:.6f}  "
            f"macro F1={f1:.6f}   {row['seconds']:.1f}s  {params}",
            flush=True,
        )
        timer = time.perf_counter()
    if len(rows) != len(grid):
        raise ValueError("验证未覆盖全部候选配置。")
    save_npz(folder / "candidates.npz", index=val_ix, pred=np.stack(preds))
    report = dict(key=key, method=method, seed=seed, grid=rows, best=best)
    save_json(folder / "locked.json", report)
    return report, winner, val_score


def predict_score(method, model, a):
    """各列依次为 EC 1 至 7。SVM 输出判别值，NB 输出对数后验，其余为各类别的模型分值。"""
    if method == "SVM":
        return model.decision_function(a)
    if method == "NB":
        return np.concatenate(
            [model.predict_log_proba(a[i : i + 1024]) for i in range(0, len(a), 1024)]
        )
    if method == "XGB":
        tree, rounds = model
        return tree.predict_proba(a, iteration_range=(0, rounds))
    return model.predict_proba(a)


def fitted(method, x, target, valid, jobs, xgb_device, configs=None):
    """每种输入从相同的训练行重新拟合，逐项返回候选设置和验证分值。"""
    previous = None
    configs = GRIDS[method] if configs is None else configs
    for params in configs:
        if method in ("RF", "ET"):
            if previous is None or any(
                params[k] != previous[k] for k in ("max_depth", "max_features")
            ):
                cls = RandomForestClassifier if method == "RF" else ExtraTreesClassifier
                model = cls(
                    max_features=params["max_features"],
                    max_depth=params["max_depth"],
                    bootstrap=method == "RF",
                    max_samples=0.5 if method == "RF" else None,
                    random_state=seed,
                    warm_start=True,
                    n_jobs=jobs,
                )
            model.set_params(n_estimators=params["n_estimators"]).fit(x, target)
        elif method == "DT":
            model = DecisionTreeClassifier(
                random_state=seed, max_features=min(64, x.shape[1]), **params
            ).fit(x, target)
        elif method in ("LR", "SVM"):
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=ConvergenceWarning)
                if method == "LR":
                    model = LogisticRegression(
                        solver="lbfgs",
                        penalty="l2",
                        max_iter=1500,
                        tol=1e-4,
                        random_state=seed,
                        **params,
                    )
                else:
                    model = LinearSVC(
                        dual=False,
                        loss="squared_hinge",
                        penalty="l2",
                        max_iter=1500,
                        tol=1e-4,
                        random_state=seed,
                        **params,
                    )
                model.fit(x, target)
        elif method == "NB":
            priors = None if params["prior"] == "empirical" else np.full(7, 1 / 7)
            model = GaussianNB(priors=priors, var_smoothing=params["var_smoothing"]).fit(x, target)
        elif method == "Ada":
            # SAMME。一次训练到本组最大轮数，截取同一弱分类器序列的前缀。
            depth, lr = params["max_depth"], params["learning_rate"]
            if previous is None or any(
                params[k] != previous[k] for k in ("max_depth", "learning_rate")
            ):
                total = max(
                    p["n_estimators"]
                    for p in configs
                    if p["max_depth"] == depth and p["learning_rate"] == lr
                )
                ensemble = AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=depth,
                        min_samples_leaf=2,
                        max_features="log2",
                        random_state=seed,
                    ),
                    learning_rate=lr,
                    n_estimators=total,
                    random_state=seed,
                ).fit(x, target)
            n = params["n_estimators"]
            model = copy(ensemble)
            model.n_estimators = n
            model.estimators_ = ensemble.estimators_[:n]
            model.estimator_weights_ = ensemble.estimator_weights_[:n].copy()
            model.estimator_errors_ = ensemble.estimator_errors_[:n].copy()
        elif method == "XGB":
            from xgboost import XGBClassifier

            depth, lr = params["max_depth"], params["learning_rate"]
            if previous is None or any(
                params[k] != previous[k] for k in ("max_depth", "learning_rate")
            ):
                total = max(
                    p["n_estimators"]
                    for p in configs
                    if p["max_depth"] == depth and p["learning_rate"] == lr
                )
                booster = XGBClassifier(
                    objective="multi:softprob",
                    max_depth=depth,
                    n_estimators=total,
                    learning_rate=lr,
                    tree_method="hist",
                    max_bin=32,
                    max_leaves=192,
                    max_cached_hist_node=192,
                    device=xgb_device,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    random_state=seed,
                    n_jobs=jobs,
                    eval_metric="mlogloss",
                )
                print("拟合 XGBoost", depth, lr, total, time.strftime("%H:%M:%S"), flush=True)
                from threadpoolctl import threadpool_limits

                with threadpool_limits(limits=jobs, user_api="openmp"):
                    booster.fit(x, target - 1)
                actual = json.loads(booster.get_booster().save_config())["learner"][
                    "generic_param"
                ]["device"]
                if not actual.startswith(xgb_device):
                    raise RuntimeError(f"XGBoost 实际设备 {actual} 与请求设备 {xgb_device} 不符。")
                booster.set_params(device="cpu")
            model = (booster, params["n_estimators"])
        else:
            raise ValueError(method)
        previous = params
        val_score = None if valid is None else predict_score(method, model, valid)
        yield params, val_score, model


def design_matrix(matrix, indices, key, method):
    dtype = np.float64 if method in ("LR", "SVM", "NB") else np.float32
    if (
        len(indices)
        and indices[-1] - indices[0] + 1 == len(indices)
        and np.all(np.diff(indices) == 1)
    ):
        return np.ascontiguousarray(matrix[key][indices[0] : indices[-1] + 1], dtype=dtype)
    return np.ascontiguousarray(matrix[key][indices], dtype=dtype)


def training_input(matrix, train, key, method):
    x = design_matrix(matrix, train, key, method)
    scaler = None
    if method in ("LR", "SVM"):
        scaler = StandardScaler().fit(x)
        scaler.transform(x, copy=False)
    return x, scaler


def forest_paths(x, target, valid, method, grid, jobs, tmp):
    """按树顺序累计概率，每 16 棵为一批。按需在任务临时目录暂存，减少峰值内存。"""
    import pickle
    from itertools import groupby

    factory = RandomForestClassifier if method == "RF" else ExtraTreesClassifier

    def kind(p):
        return p["max_depth"], p["max_features"]

    for branch, ((depth, feat), items) in enumerate(groupby(grid, key=kind)):
        # 同一轨迹复用随机数生成器，分批边界不改变森林中各棵树的种子。
        rng = np.random.RandomState(seed)
        paths = []
        sums = np.zeros((len(valid), len(CLASSES)), dtype=np.float64)
        completed = 0
        for params in items:
            total = params["n_estimators"]
            while completed < total:
                n = min(16, total - completed)
                forest = factory(
                    n_estimators=n,
                    max_depth=depth,
                    max_features=feat,
                    bootstrap=method == "RF",
                    max_samples=0.5 if method == "RF" else None,
                    random_state=rng,
                    n_jobs=jobs,
                ).fit(x, target)
                path = Path(tmp) / f"branch{branch}_from{completed}.pkl"
                with path.open("wb") as stream:
                    pickle.dump(forest.estimators_, stream, protocol=5)
                for tree in forest.estimators_:
                    sums += tree.predict_proba(valid)
                del tree, forest
                paths.append(path)
                completed += n
            yield params, sums / total, tuple(paths)


def forest_test(paths, a):
    """只在验证结果锁定后读取入选森林，按原树序计算测试分值。"""
    import pickle

    score = np.zeros((len(a), len(CLASSES)))
    count = 0
    for path in paths:
        with path.open("rb") as stream:
            trees = pickle.load(stream)  # 仅加载当前进程刚写入的临时树
        for tree in trees:
            score += tree.predict_proba(a)
            count += 1
        del tree, trees
    return score / count


def fit_one(matrix, y_train, y_val, split, key, method, folder, jobs, xgb_device):
    """训练集拟合缩放器及分类器。锁定本组参数后只计算测试分值，不接触测试标签。"""
    x, scaler = training_input(matrix, split["train"], key, method)

    def inputs(part):
        a = design_matrix(matrix, split[part], key, method)
        return scaler.transform(a, copy=False) if scaler is not None else a

    grid = grid_for(key, method)

    def batches(x_train):
        valid = inputs("val")
        yield from fitted(method, x_train, y_train, valid, jobs, xgb_device, grid)

    if method in ("RF", "ET"):
        with TemporaryDirectory(dir=WORK / "tmp", prefix="trees_") as tmp:
            stream = forest_paths(x, y_train, inputs("val"), method, grid, jobs, tmp)
            report, paths, score = validate(folder, key, method, grid, split["val"], y_val, stream)
            del x
            save_predictions(folder, "val", split["val"], score)
            for part in ("internal", "external"):
                save_predictions(folder, part, split[part], forest_test(paths, inputs(part)))
            save_json(folder / "grid.json", report)
        return
    stream = batches(x)
    report, winner, score = validate(folder, key, method, grid, split["val"], y_val, stream)
    if method == "XGB":
        report["xgb_device"] = xgb_device
    save_json(folder / "locked.json", report)
    del x
    for part in STAGES:
        if part != "val":
            score = predict_score(method, winner, inputs(part))
        save_predictions(folder, part, split[part], score)
    save_json(folder / "grid.json", report)


def save_predictions(folder, part, index, score, **extras):
    if score.shape != (len(index), 7) or not np.isfinite(score).all():
        raise ValueError(f"{part} 预测分值行数或数值错误。")
    pred = score.argmax(axis=1).astype(np.int8) + 1
    save_npz(folder / (part + ".npz"), index=index, pred=pred, score=score, **extras)


def candidate_grid(key, method):
    """避免小特征块的 sqrt(d) 与 log2(d) 取整后产生重复配置。"""
    grid = GRIDS[method]
    if method not in ("RF", "ET"):
        return grid
    d = dims[key]
    # sklearn 的 sqrt 与 log2 均向下取整。两者相同时缩减后者。
    narrow = max(1, int(np.sqrt(d)) - 1) if int(np.sqrt(d)) == int(np.log2(d)) else "log2"
    width = {"log2": narrow, "sqrt": "sqrt"}
    return [dict(p, max_features=width[p["max_features"]]) for p in grid]


def selected_method(key):
    """同分按方法声明顺序。只从验证记录中读取，缺少任一方法时不作全局选择。"""

    def criterion(method):
        report = read_grid(key, method)
        if report["seed"] != seed or [q["params"] for q in report["grid"]] != candidate_grid(
            key, method
        ):
            raise ValueError(f"{method} 的候选网格或种子已改变，请重新训练。")
        return rank(report["grid"][report["best"]])

    return max(methods, key=criterion)


def grid_for(key, method):
    return candidate_grid(key, method)


def train_all(jobs=2, methods_used=None, keys=None, resume=False, xgb_device=None):
    if jobs < 1:
        raise ValueError("--jobs 必须是正整数。")
    matrix, ids, y, split = load_study()
    # 训练和选参仅接收训练集、验证集标签；内部和外部测试标签不传给分类器。
    y_train, y_val = y[split["train"]], y[split["val"]]

    def run(key, method):
        device = xgb_device or "cpu"
        folder = MODEL_DIR / key / method
        folder.mkdir(parents=True, exist_ok=True)
        complete = folder / "grid.json"
        if resume and complete.is_file():
            report = read_grid(key, method)
            required = [
                "val.npz",
                "internal.npz",
                "external.npz",
                "candidates.npz",
                "locked.json",
            ]
            if (
                report.get("method") == method
                and report.get("key") == key
                and (folder / "locked.json").is_file()
                and report == json.loads((folder / "locked.json").read_text("utf-8"))
                and [item["params"] for item in report["grid"]] == grid_for(key, method)
                and report["seed"] == seed
                and (method != "XGB" or report.get("xgb_device") == device)
                and all((folder / name).is_file() for name in required)
            ):
                return
        complete.unlink(missing_ok=True)
        print(time.strftime("%H:%M:%S"), "开始", key, method, flush=True)
        fit_one(matrix, y_train, y_val, split, key, method, folder, jobs, device)
        gc.collect()

    for method in methods_used or methods:
        for key in keys or features:
            if key in features:
                run(key, method)
    print(time.strftime("%H:%M:%S"), "已完成选定的实验。", flush=True)


def read_fasta(path):
    """支持多条、多行序列，保留原顺序，以每条 FASTA 标题的首个字段为标识。"""
    names, rows = [], []
    with path.open(encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                fields = line[1:].split()
                if not fields:
                    raise ValueError(f"第 {lineno} 行的 FASTA 标题缺少 ID。")
                names.append(fields[0])
                rows.append([])
            else:
                if not names:
                    raise ValueError(f"第 {lineno} 行之前缺少以 > 开头的 FASTA 标题。")
                text = "".join(line.split())
                if not text.isascii() or set(text.upper()).difference(AA):
                    raise ValueError(f"{names[-1]} 第 {lineno} 行含非标准残基，仅支持 {AA}。")
                rows[-1].append(text.upper())
    if not names:
        raise ValueError("未读取到 FASTA 序列。")
    seqs = ["".join(parts) for parts in rows]
    for name, seq in zip(names, seqs, strict=True):
        if len(seq) < 6:
            raise ValueError(f"{name} 不足 6 个残基，无法编码 6-mer。")
    return names, seqs


def predict_fasta(path=None, key=None, method=None, jobs=2, xgb_device=None):
    """用给定输入的入选模型或用户指定模型进行预测。"""
    if key is None:

        def score(k):
            record = read_grid(k, selected_method(k))
            return rank(record["grid"][record["best"]])

        key = max(main, key=score)
    if key not in features or jobs < 1:
        raise ValueError("请选择一组有效特征，并指定正整数线程数。")
    if method is None:
        method = selected_method(key)
    if method not in methods:
        raise ValueError("未知分类器。")
    suffix = f"_{key}_{method}"
    out = BASE / "results" / f"predictions_fasta{suffix}.csv"
    if path is None:
        with (DATA / TABLES["external"][0]).open(encoding="utf-8-sig", newline="") as stream:
            sample = next(csv.DictReader(stream))
        names, seqs = [sample["id"]], [sample["seq"]]
    else:
        path = Path(path).expanduser().resolve()
        if path == out.resolve():
            raise ValueError("输入文件与预测输出不能相同。")
        names, seqs = read_fasta(path)
    report = read_grid(key, method)
    if [item["params"] for item in report["grid"]] != candidate_grid(key, method) or report[
        "seed"
    ] != seed:
        raise ValueError("配置已变化，请重新训练此组合。")
    params = report["grid"][report["best"]]["params"]
    if xgb_device is None:
        xgb_device = report.get("xgb_device", "cpu")
    if method == "XGB" and xgb_device != report.get("xgb_device", "cpu"):
        warnings.warn("预测所用训练设备已改变，树结构及预测结果可能与归档记录不同。")
    matrix, ids, y, split = load_study()
    train = split["train"]
    target = y[train]
    x, scaler = training_input(matrix, train, key, method)
    _, _, model = next(fitted(method, x, target, None, jobs, xgb_device, [params]))
    del x
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fasta_", dir=WORK / "tmp") as folder:
        pending = Path(folder) / out.name
        with pending.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "pred_ec1", "feature", "method"])
            for start in range(0, len(seqs), 128):
                batch = slice(start, start + 128)
                queries = encode(names[batch], seqs[batch])
                a = design_matrix(queries, np.arange(len(queries[key])), key, method)
                if scaler is not None:
                    scaler.transform(a, copy=False)
                score = predict_score(method, model, a)
                if not np.isfinite(score).all():
                    raise ValueError("查询得到非有限的分值。")
                for j, name in enumerate(names[batch]):
                    pred = int(score[j].argmax() + 1)
                    writer.writerow([name, pred, key, method])
        os.replace(pending, out)
    if len(names) == 1:
        print(f"{names[0]}  {key} {method} 预测一级 EC 类别 {pred}")
    print(f"已预测 {len(names)} 条序列，结果保存到 {out}")
    return out


def cli():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--xgb-device",
        choices=("cpu", "cuda"),
        default=None,
        help="训练默认为 CPU。查询默认沿用入选配置的训练设备",
    )
    parser.add_argument("--jobs", type=int, default=2, help="树集成方法的 CPU 线程数")
    parser.add_argument("--method", nargs="+", choices=methods, help="只运行指定方法，可指定多个")
    parser.add_argument(
        "--feature",
        nargs="+",
        choices=features,
        help="只运行指定输入，可指定多个",
    )
    parser.add_argument("--resume", action="store_true", help="跳过相同网格已完整运行的组合")
    parser.add_argument(
        "--predict",
        nargs="?",
        const="",
        metavar="文件.fasta",
        help="预测给定 FASTA。省略文件时用外部测试集第一条演示",
    )
    args = parser.parse_args()
    try:
        if args.predict is None:
            train_all(args.jobs, args.method, args.feature, args.resume, args.xgb_device)
        else:
            if len(args.method or []) > 1 or len(args.feature or []) > 1:
                parser.error("预测时请指定单个分类器和单个输入方案。")
            method = args.method[0] if args.method else None
            key = args.feature[0] if args.feature else None
            predict_fasta(args.predict or None, key, method, args.jobs, args.xgb_device)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
