"""一级 EC 分类数据与序列特征。Python 3.12，NumPy 2.3.5，scikit-learn 1.7.2。

在 code 下执行 python -B 数据处理与特征构建.py --check 核验四表。
不加参数时构建六个独立特征矩阵、6-mer 词表与 split.npz。预测新序列时使用相同的 encode。
可选 --verify-features 以四分区的代表样本核对六组特征。
可选 --verify-keras 使用 Keras-Preprocessing 1.1.2 对照六肽编码，需已构建特征。
可选 --verify-release 原表目录 uniprot_sprot.dat.gz 从原版资料逐行复核 EC。
"""

import argparse
import csv
import json
import hashlib
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = next((p for p in ROOT.parents if (p / "AGENTS.md").is_file()), ROOT.parent)
DATA = Path(os.getenv("EC1_DATA") or ROOT.parent / "data").expanduser().resolve()
# 大型特征缓存和预测分数留在项目内的独立工作目录。只读入 data 中的原表。
DEFAULT_WORK = PROJECT / ".tmp" / "EC六组特征复算"
WORK = Path(os.getenv("EC1_WORK") or DEFAULT_WORK).expanduser().resolve()
if (
    not WORK.is_relative_to(PROJECT)
    or WORK == PROJECT
    or WORK.is_relative_to(DATA)
    or WORK.is_relative_to(ROOT)
):
    raise ValueError("请将 EC1_WORK 指向项目内独立于 code 和 data 的工作目录。")
BASE = WORK / "six_ec"
BASE.mkdir(exist_ok=True, parents=True)
os.environ.update(EC1_DATA=str(DATA), EC1_WORK=str(WORK), PYTHONUTF8="1")
(WORK / "tmp").mkdir(exist_ok=True)
for key in (
    "TEMP",
    "TMP",
    "TMPDIR",
    "JOBLIB_TEMP_FOLDER",
    "MPLCONFIGDIR",
    "PYTHONPYCACHEPREFIX",
    "NUMBA_CACHE_DIR",
    "XDG_CACHE_HOME",
):
    os.environ[key] = str(WORK / "tmp")
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = os.environ.get("EC1_THREADS", "1")

import numpy as np
from sklearn.preprocessing import normalize

seed = 20261212
main = ["AAC", "PseAAC", "CTD", "Moran", "DPC", "6-mer"]
dims = dict(zip(main, [20, 50, 273, 240, 400, 500], strict=True))
AA = "ACDEFGHIKLMNPQRSTVWY"
BATCH = 256
LAGS = 30

# 四表已按论文方案拆分。校验值只依赖 id、seq、ec1 与行序，不受 BOM 和换行符影响。
TABLES = {
    "train": (
        "训练集.csv",
        167858,
        "1538110855e771b3801bc270c7a2627d7463eb12844db2c612022c6fa1f600bd",
    ),
    "val": (
        "验证集.csv",
        20982,
        "29cb2515841c1ca5e4162140068ef0be8c84facd4e5bb60776142641eea6c269",
    ),
    "internal": (
        "内部测试集.csv",
        20983,
        "e5dc123039ad0b5e11cb8dd638233d9ad4cbfcdf93b24fb4191ada0212dc6c48",
    ),
    "external": (
        "外部测试集.csv",
        458,
        "e219b804b3ef9799405459f8784e5806a1657b084e9da97c4a60c7fd02e0d9bc",
    ),
}
N_TRAIN = TABLES["train"][1]  # 唯一允许拟合词表的样本数
N_TEST = TABLES["external"][1]


# 全部七列的独立校验同时覆盖后续分层分析使用的注释标记。
COLUMNS = ("id", "seq", "ec1", "one_code", "complete", "in30", "group_size")
RECORD_HASH = {
    "train": "6667c7c27f5c53def07723e70747f8d663f59d12b055f421c6e1570296358be4",
    "val": "1f3186db714d5b6f2bc947286c14bda07b1b7708db28e37ba7a5d87c54f67997",
    "internal": "8a5c77675a56ecc8f89d683685c3e1bebefa245bd26010f9c46f202edceab911",
    "external": "b91dbd80012a7ceaeeb54a3b7bc80640cb3c8a8bc369dd4f5ee327ce78c6db83",
}


def _read_tables():
    ids, seqs, labels = [], [], []
    parts = {}
    for part, (file, size, expected) in TABLES.items():
        start = len(ids)
        digest = hashlib.sha256()
        content = hashlib.sha256(("\t".join(COLUMNS) + "\n").encode("utf-8"))
        with (DATA / file).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or []) != COLUMNS:
                raise ValueError(f"{file} 的列名或列序不符。")
            for row in reader:
                name, seq, label = row["id"], row["seq"], row["ec1"]
                if not name or not seq or label not in {"1", "2", "3", "4", "5", "6", "7"}:
                    raise ValueError(
                        f"{file} 第 {reader.line_num} 行缺少登录号、序列或有效一级 EC 标签。"
                    )
                digest.update(f"{name}\t{seq}\t{label}\n".encode("utf-8"))
                if None in row or None in row.values():
                    raise ValueError(f"{file} 第 {reader.line_num} 行列数异常。")
                content.update(("\t".join(row[k] for k in COLUMNS) + "\n").encode("utf-8"))
                ids.append(name)
                seqs.append(seq)
                labels.append(int(label))
        if len(ids) - start != size or digest.hexdigest() != expected:
            raise ValueError(f"{file} 记录数、建模字段或行序与论文不符。")
        if content.hexdigest() != RECORD_HASH[part]:
            raise ValueError(f"{file} 注释标记或其他字段不符。")
        parts[part] = np.arange(start, len(ids), dtype=np.int64)
        print(f"{file} 核验通过，共 {size:,} 条。", flush=True)
    if len(set(ids)) != len(ids) or len(set(seqs)) != len(seqs):
        raise ValueError("四表中存在重复登录号或完全重复的序列。")
    lengths = np.fromiter(map(len, seqs), dtype=np.int64)
    return np.asarray(ids), np.asarray(labels, dtype=np.int32), lengths, seqs, parts


def read_inputs():
    """依训练、验证、内部测试、外部测试的顺序返回登录号、一级类别和长度。"""
    return _read_tables()[:3]


# 参考 iFeature 的 PAAC.txt、AAidx.txt 及 CTD 分组，Chen 等，2018，doi:10.1093/bioinformatics/bty140。
# 数值表的列按 PROP_ORDER 排列。先按属性在 20 种残基间标准化，再按 AA 重排。
PROP_ORDER = "ARNDCQEGHILKMFPSTWYV"
PROPS = {
    "Hydrophobicity": [
        0.62,
        -2.53,
        -0.78,
        -0.9,
        0.29,
        -0.85,
        -0.74,
        0.48,
        -0.4,
        1.38,
        1.06,
        -1.5,
        0.64,
        1.19,
        0.12,
        -0.18,
        -0.05,
        0.81,
        0.26,
        1.08,
    ],
    "Hydrophilicity": [
        -0.5,
        3,
        0.2,
        3,
        -1,
        0.2,
        3,
        0,
        -0.5,
        -1.8,
        -1.8,
        3,
        -1.3,
        -2.5,
        0,
        0.3,
        -0.4,
        -3.4,
        -2.3,
        -1.5,
    ],
    "SideChainMass": [
        15,
        101,
        58,
        59,
        47,
        72,
        73,
        1,
        82,
        57,
        57,
        73,
        75,
        91,
        42,
        31,
        45,
        130,
        107,
        43,
    ],
}
W = 0.05
AAINDEX = {
    "CIDH920105": [
        0.02,
        -0.42,
        -0.77,
        -1.04,
        0.77,
        -1.1,
        -1.14,
        -0.8,
        0.26,
        1.81,
        1.14,
        -0.41,
        1,
        1.35,
        -0.09,
        -0.97,
        -0.77,
        1.71,
        1.11,
        1.13,
    ],
    "BHAR880101": [
        0.357,
        0.529,
        0.463,
        0.511,
        0.346,
        0.493,
        0.497,
        0.544,
        0.323,
        0.462,
        0.365,
        0.466,
        0.295,
        0.314,
        0.509,
        0.507,
        0.444,
        0.305,
        0.42,
        0.386,
    ],
    "CHAM820101": [
        0.046,
        0.291,
        0.134,
        0.105,
        0.128,
        0.18,
        0.151,
        0,
        0.23,
        0.186,
        0.186,
        0.219,
        0.221,
        0.29,
        0.131,
        0.062,
        0.108,
        0.409,
        0.298,
        0.14,
    ],
    "CHAM820102": [
        -0.368,
        -1.03,
        0,
        2.06,
        4.53,
        0.731,
        1.77,
        -0.525,
        0,
        0.791,
        1.07,
        0,
        0.656,
        1.06,
        -2.24,
        -0.524,
        0,
        1.6,
        4.91,
        0.401,
    ],
    "CHOC760101": [
        115,
        225,
        160,
        150,
        135,
        180,
        190,
        75,
        195,
        175,
        170,
        200,
        185,
        210,
        145,
        115,
        140,
        255,
        230,
        155,
    ],
    "BIGC670101": [
        52.6,
        109.1,
        75.7,
        68.4,
        68.3,
        89.7,
        84.7,
        36.3,
        91.9,
        102,
        102,
        105.1,
        97.7,
        113.9,
        73.6,
        54.9,
        71.2,
        135.4,
        116.2,
        85.1,
    ],
    "CHAM810101": [
        0.52,
        0.68,
        0.76,
        0.76,
        0.62,
        0.68,
        0.68,
        0,
        0.7,
        1.02,
        0.98,
        0.68,
        0.78,
        0.7,
        0.36,
        0.53,
        0.5,
        0.7,
        0.7,
        0.76,
    ],
    "DAYM780201": [
        100,
        65,
        134,
        106,
        20,
        93,
        102,
        49,
        66,
        96,
        40,
        56,
        94,
        41,
        56,
        120,
        97,
        18,
        41,
        74,
    ],
}
CTD_GROUPS = {
    "hydrophobicity_PRAM900101": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "hydrophobicity_ARGP820101": ("QSTNGDE", "RAHCKMV", "LYPFIW"),
    "hydrophobicity_ZIMJ680101": ("QNGSWTDERA", "HMCKV", "LPFYI"),
    "hydrophobicity_PONP930101": ("KPDESNQT", "GRHA", "YMFWLCVI"),
    "hydrophobicity_CASG920101": ("KDEQPSRNTG", "AHYMLV", "FIWC"),
    "hydrophobicity_ENGD860101": ("RDKENQHYP", "SGTAW", "CVLIMF"),
    "hydrophobicity_FASG890101": ("KERSQD", "NTPG", "AYHWVMFLIC"),
    "normwaalsvolume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondarystruct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solventaccess": ("ALFCGIVW", "RKQEND", "MSPTHY"),
}


def _group_codes(groups):
    if "".join(sorted("".join(groups))) != AA:
        raise ValueError("氨基酸分组有重复或缺失。")
    return np.array(
        [next(i for i, group in enumerate(groups) if c in group) for c in AA],
        dtype=np.int32,
    )


def _standardize(rows):
    values = np.asarray(rows, dtype=np.float64)
    z = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
    return z[:, [PROP_ORDER.index(c) for c in AA]]


CODES = np.full(256, -1, dtype=np.int32)
CODES[np.frombuffer(AA.encode("ascii"), dtype=np.uint8)] = np.arange(20)
CTD_LOOKUP = [_group_codes(groups) for groups in CTD_GROUPS.values()]
PSE = _standardize(list(PROPS.values()))
DIFF = ((PSE[:, :, None] - PSE[:, None, :]) ** 2).mean(axis=0)
PROPERTIES = _standardize(list(AAINDEX.values()))


def _counts(aa, lengths, alphabet, order):
    """只计同一序列内的重叠窗口，字典序排列组合。"""
    width = alphabet**order
    rows = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths - order + 1)
    first = np.arange(len(rows), dtype=np.int32) + (order - 1) * rows
    codes = aa[first]
    for offset in range(1, order):
        codes = alphabet * codes + aa[first + offset]
    return np.bincount(width * rows + codes, minlength=len(lengths) * width).reshape(-1, width)


def _ctd(aa, lengths, boundaries):
    """13 种三分属性，依次为组成 39 列、转变 39 列、分布 195 列。"""
    starts = boundaries[:-1]
    result = np.empty((len(lengths), dims["CTD"]), dtype=np.float32)
    for p, lookup in enumerate(CTD_LOOKUP):
        groups = lookup[aa]
        # 不同组号之和 1、2、3 对应三种无向转换；序列间接缝置零。
        transitions = np.zeros_like(groups)
        transitions[:-1] = np.where(groups[:-1] != groups[1:], groups[:-1] + groups[1:], 0)
        transitions[boundaries[1:] - 1] = 0
        for j in range(3):
            changes = np.add.reduceat(transitions == j + 1, starts, dtype=np.int64)
            result[:, 39 + 3 * p + j] = changes / (lengths - 1)
            indices = np.flatnonzero(groups == j)
            offsets = np.searchsorted(indices, boundaries)
            counts = np.diff(offsets)
            result[:, 3 * p + j] = counts / lengths
            # 首次、25%、50%、75% 和末次出现位置，以全长为分母。空组位置均为零。
            ranks = np.maximum(1, counts[:, None] * np.arange(5) // 4)
            positions = np.r_[indices, 0][offsets[:-1, None] + ranks - 1] - starts[:, None] + 1
            positions[counts == 0] = 0
            col = 78 + 15 * p + 5 * j
            result[:, col : col + 5] = positions / lengths[:, None]
    return result


def _lag_blocks(aa, lengths, boundaries, freq, names):
    """对同一序列内间隔 1 至 30 的残基对求均值。间隔不小于长度时保留零值。"""
    n = len(lengths)
    rows = np.repeat(np.arange(n), lengths)
    theta = np.zeros((n, LAGS))
    corr = np.zeros((n, len(PROPERTIES), LAGS))
    windows = []
    # reduceat 按起止点交替求和。只取偶数段，舍弃每条序列末尾可能跨界的配对。
    buffer = np.empty(len(aa) + 1, dtype=np.float64)
    for lag in range(1, min(LAGS + 1, int(lengths.max()))):
        valid = lengths > lag
        breaks = np.column_stack((boundaries[:-1][valid], boundaries[1:][valid] - lag)).ravel()
        pairs = lengths[valid] - lag
        windows.append((valid, breaks, pairs))
        buffer[: -lag - 1] = DIFF[aa[:-lag], aa[lag:]]
        buffer[-lag - 1] = 0
        theta[valid, lag - 1] = np.add.reduceat(buffer[:-lag], breaks)[::2] / pairs

    for p, prop in enumerate(PROPERTIES):
        values = prop[aa]
        values -= (freq @ prop)[rows]
        variance = np.add.reduceat(values**2, boundaries[:-1]) / lengths
        if np.any(variance <= 1e-15):
            raise ValueError(
                f"{names[np.argmin(variance)]} 的理化属性方差为零，无法计算 Moran 自相关。"
            )
        for lag, (valid, breaks, pairs) in enumerate(windows, 1):
            np.multiply(values[:-lag], values[lag:], out=buffer[: -lag - 1])
            buffer[-lag - 1] = 0
            corr[valid, p, lag - 1] = np.add.reduceat(buffer[:-lag], breaks)[::2] / pairs
        corr[:, p] /= variance[:, None]

    pseudo = W * theta
    return (
        np.column_stack((freq, pseudo)) / (1 + pseudo.sum(axis=1, keepdims=True)),
        corr.reshape(n, -1),
    )


# 参考 Dhibar、Basak 和 Jana (2025)，DOI 10.1039/D5SC04513D。
# 只取作者 training/ec_number_train.py 脚本中的 6-mer 分支。该分支将滑窗
# 片段列表交给 Tokenizer(char_level=True)，pad_sequences(maxlen=500)。
# 仅读取训练集建词表，验证、内部测试、外部测试及新序列都只能查表。
# 频率降序，同频按首次出现先后编号，从 1 开始。0 补位，未知六肽跳过。
VOCAB_FILE = BASE / "train_only_solve6.npy"
# 本研究的四个划分与行序固定。词表及编号矩阵均为 int32，可逐字节校验。
EXPECTED_VOCAB = "09795d59de9be06e577078b810fa8af0b0348f9ce523c47d279d47494f0d93ba"
EXPECTED_6MER = "7984b107696ad656f3e5205bb43d54cd0da11e603b20e098f508654d6cde5d4d"
_vocabulary = None


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_token_cache():
    """训练、复算和新序列查询共用同一份仅在训练集拟合的词表。"""
    info = json.loads((BASE / "encoding.json").read_text(encoding="utf-8"))
    if not (
        info.get("fit_partition") == "train"
        and info.get("sequences") == N_TRAIN
        and info.get("train_hash") == TABLES["train"][2]
        and info.get("transform_only") == ["val", "internal", "external"]
        and info.get("width") == dims["6-mer"]
        and info.get("vocabulary_sha256") == EXPECTED_VOCAB
        and file_hash(VOCAB_FILE) == EXPECTED_VOCAB
        and file_hash(BASE / "6-mer.npy") == EXPECTED_6MER
    ):
        raise ValueError("训练词表来源或 6-mer 编号矩阵不符，请从指定四表重新构建。")
    return info


def _window_codes(seqs):
    lengths = np.fromiter(map(len, seqs), dtype=np.int32)
    aa = CODES[np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)]
    if (lengths < 6).any() or (aa < 0).any():
        raise ValueError("6-mer 编码要求至少 6 个标准氨基酸。")
    sizes = lengths - 5
    row = np.repeat(np.arange(len(seqs), dtype=np.int32), sizes)
    pos = np.arange(len(row), dtype=np.int32)
    first = pos + row * 5
    codes = aa[first]
    for j in range(1, 6):
        codes = 20 * codes + aa[first + j]
    # 到各自序列最后一段的相对距离，仅在本序列内取窗口。
    return codes, row, sizes.cumsum()[row] - pos


def _make_vocab(seqs, ksize=20**6):
    """等价于对六肽列表使用 Keras Tokenizer，避免把约两千万个字符串常驻内存。"""
    counts = np.zeros(ksize, np.int32)
    first = np.full(ksize, np.iinfo(np.int32).max, np.int32)
    offset = 0
    for j in range(0, len(seqs), BATCH):
        codes, _, _ = _window_codes(seqs[j : j + BATCH])
        np.add.at(counts, codes, 1)
        np.minimum.at(first, codes, np.arange(offset, offset + len(codes), dtype=np.int32))
        offset += len(codes)
    assert offset < np.iinfo(np.int32).max
    seen = np.flatnonzero(counts).astype(np.int32)
    frequencies = counts[seen]
    del counts
    appearance = first[seen]
    del first
    order = np.lexsort((appearance, -frequencies))
    assert np.all(frequencies[order][1:] <= frequencies[order][:-1])
    tokens = np.zeros(ksize, dtype=np.int32)
    tokens[seen[order]] = np.arange(1, len(seen) + 1, dtype=np.int32)
    return tokens, dict(windows=int(offset), distinct=int(seen.size), sequences=len(seqs))


def fit_vocabulary():
    """限定入口只读训练文件，核对固定行序与内容，不接收其他分区或标签作为拟合参数。"""
    global _vocabulary
    filename, n, reference = TABLES["train"]
    digest = hashlib.sha256()
    seqs = []
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            digest.update(("{id}\t{seq}\t{ec1}\n".format(**row)).encode("utf-8"))
            seqs.append(row["seq"])
    if len(seqs) != n or digest.hexdigest() != reference:
        raise ValueError("训练集内容或顺序变化。")
    tokens, info = _make_vocab(seqs)
    info.update(fit_partition="train", train_hash=reference)
    del seqs
    print("6-mer 词表", info, flush=True)
    _vocabulary = None
    np.save(BASE / "solve6.partial.npy", tokens)
    info["vocabulary_sha256"] = file_hash(BASE / "solve6.partial.npy")
    if info["vocabulary_sha256"] != EXPECTED_VOCAB:
        raise ValueError("词表校验与固定训练分区不符。")
    os.replace(BASE / "solve6.partial.npy", VOCAB_FILE)
    return info


def vocabulary():
    global _vocabulary
    if _vocabulary is None:
        if file_hash(VOCAB_FILE) != EXPECTED_VOCAB:
            raise ValueError("当前词表与训练集词表不符，拒绝使用。")
        _vocabulary = np.load(VOCAB_FILE, mmap_mode="r", allow_pickle=False)
    return _vocabulary


def tokens6(seqs, vocab=None):
    """跳过词表外的窗口，再按原次序从右端对齐。保留最后 500 个已知编号。"""
    if vocab is None:
        vocab = vocabulary()
    width = dims["6-mer"]
    codes, rows, _ = _window_codes(seqs)
    ids = vocab[codes]
    known = ids > 0
    ids, rows = ids[known], rows[known]
    dist = np.bincount(rows, minlength=len(seqs)).cumsum()[rows] - np.arange(len(rows))
    valid = dist <= width
    x = np.zeros((len(seqs), width), dtype=np.int32)
    x[rows[valid], width - dist[valid]] = ids[valid]
    return x


def column_names():
    names = {
        "AAC": list(AA),
        "PseAAC": list(AA) + [f"lag_{k:02d}" for k in range(1, 31)],
        "DPC": [a + b for a in AA for b in AA],
        "Moran": [f"{idx}_lag_{k:02d}" for idx in AAINDEX for k in range(1, 31)],
        "6-mer": [f"from_end_{i:03d}" for i in range(dims["6-mer"], 0, -1)],
    }
    names["CTD"] = (
        [f"{p}_C{j}" for p in CTD_GROUPS for j in range(1, 4)]
        + [f"{p}_T{j}" for p in CTD_GROUPS for j in ("12", "13", "23")]
        + [
            f"{p}_D{j}_{q}"
            for p in CTD_GROUPS
            for j in range(1, 4)
            for q in ("first", "25", "50", "75", "last")
        ]
    )
    assert all(len(names[k]) == dims[k] for k in main)
    return [(k, col) for k in main for col in names[k]]


def _encode_batch(names, seqs):
    lengths = np.fromiter(map(len, seqs), dtype=np.int64)
    for name, seq in zip(names, seqs, strict=True):
        if len(seq) < 6 or not seq.isascii() or set(seq).difference(AA):
            raise ValueError(f"{name} 至少需要 6 个残基，且只能使用 20 种标准氨基酸的大写代码。")
    aa = CODES[np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)]
    boundaries = np.r_[0, lengths.cumsum()]
    freq = _counts(aa, lengths, 20, 1) / lengths[:, None]
    blocks = {"AAC": freq}
    blocks["DPC"] = _counts(aa, lengths, 20, 2) / (lengths[:, None] - 1)
    blocks["CTD"] = _ctd(aa, lengths, boundaries)
    blocks["PseAAC"], blocks["Moran"] = _lag_blocks(aa, lengths, boundaries, freq, names)
    blocks["6-mer"] = tokens6(seqs)
    # 五种连续统计量沿用按组 L2 归一化，6-mer 原始编号不作逐行归一化。
    for key in main[:-1]:
        x = np.ascontiguousarray(blocks[key], dtype=np.float32)
        if not np.isfinite(x).all() or np.any((x == 0).all(axis=1)):
            raise ValueError(f"{key} 存在非有限值或零向量。")
        blocks[key] = normalize(x, norm="l2", axis=1, copy=False)
    return blocks


def dtype_for(name):
    return np.int32 if name == "6-mer" else np.float32


def encode(names, seqs):
    """独立查询与建模使用同一词表。每组单独返回，保留 6-mer 整数编号。"""
    if len(names) != len(seqs) or not len(seqs):
        raise ValueError("名称与序列须非空且等长。")
    if len(seqs) <= BATCH:
        return _encode_batch(names, seqs)
    out = {k: np.empty((len(seqs), dims[k]), dtype=dtype_for(k)) for k in main}
    for start in range(0, len(seqs), BATCH):
        sl = slice(start, start + BATCH)
        row = _encode_batch(names[sl], seqs[sl])
        for key in main:
            out[key][sl] = row[key]
    return out


def build():
    """每组写入单独文件。先在训练集固定词表，其余三个分区仅读取。"""
    info = fit_vocabulary()
    ids, y, lengths, seqs, parts = _read_tables()
    assert np.array_equal(parts["train"], np.arange(N_TRAIN))
    info.update(width=dims["6-mer"], transform_only=["val", "internal", "external"])
    files = {
        k: np.lib.format.open_memmap(
            BASE / (k + ".partial.npy"), mode="w+", shape=(len(ids), dims[k]), dtype=dtype_for(k)
        )
        for k in main
    }
    for start in range(0, len(ids), BATCH):
        stop = min(start + BATCH, len(ids))
        block = encode(ids[start:stop], seqs[start:stop])
        for k in main:
            files[k][start:stop] = block[k]
        if stop % 16384 == 0 or stop == len(ids):
            print(f"已编码 {stop:,} / {len(ids):,}", flush=True)
    for part, ix in parts.items():
        windows = lengths[ix] - 5
        if part != "train":
            num = []
            for a in range(0, len(ix), BATCH):
                order = ix[a : a + BATCH]
                codes, row, _ = _window_codes([seqs[i] for i in order])
                num.append(np.bincount(row[vocabulary()[codes] > 0], minlength=len(order)))
            known = np.concatenate(num)
        else:
            known = windows
        assert np.array_equal(
            np.count_nonzero(files["6-mer"][ix], axis=1), np.minimum(known, dims["6-mer"])
        )
        info[part] = dict(
            n=len(ix),
            windows=int(windows.sum()),
            unknown=int((windows - known).sum()),
            empty=int((known == 0).sum()),
            truncated=int((known > 500).sum()),
            padded=int((known < 500).sum()),
        )
    with VOCAB_FILE.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == info["vocabulary_sha256"]
    print(info, flush=True)
    for k in main:
        files[k].flush()
        del files[k]
        os.replace(BASE / (k + ".partial.npy"), BASE / (k + ".npy"))
    np.savez(BASE / "split.partial.npz", ids=ids, y=y, lengths=lengths, **parts)
    os.replace(BASE / "split.partial.npz", BASE / "split.npz")
    (BASE / "encoding.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    check_token_cache()
    print("独立矩阵维度", dims, flush=True)


def _check_source(file, expected):
    with file.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
            raise ValueError(f"{file.name} 的文件摘要与研究所用的原版不符，请检查下载版本。")


def _swiss_prot(archive):
    """只取 Swiss-Prot 2026_04 正式条目的登录号、DE 字段的 EC 和规范序列。"""
    from collections import defaultdict
    import gzip
    import re

    _check_source(archive, "efab9d9477a6f081e95d68683cbebaf97ce7149851ba02a7eebcc6b3ef3f9828")
    canonical, previous = {}, defaultdict(list)
    accessions = re.compile(rb"^AC   (.+)$", re.M)
    numbers = re.compile(rb"^DE +EC=([0-9n.-]+)", re.M)
    with gzip.open(archive, "rb") as stream:
        tail = b""
        while part := stream.read(4 * 1024 * 1024):
            records = (tail + part).split(b"\n//\n")
            tail = records.pop()
            for record in records:
                head = record[: record.index(b"\nOS   ")]
                if b"Reviewed;" not in head.split(b"\n", 1)[0]:
                    raise ValueError("数据记录不是 Swiss-Prot 审阅条目。")
                ac, *aliases = (
                    b"".join(accessions.findall(head))
                    .replace(b" ", b"")
                    .decode("ascii")
                    .rstrip(";")
                    .split(";")
                )
                seq = record[record.rindex(b"\nSQ   SEQUENCE") :].split(b"\n", 2)[2]
                seq = b"".join(seq.split()).decode("ascii")
                terms = frozenset(n.decode("ascii") for n in numbers.findall(head))
                if not ac or ac in canonical:
                    raise ValueError("官方数据库主登录号缺失或重复。")
                canonical[ac] = (seq, terms)
                for alt in aliases:
                    previous[alt].append(ac)
    if tail.strip() or len(canonical) != 576073:
        raise ValueError("Swiss-Prot 文件不完整。")
    return canonical, previous


def _read_ecbench(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != ["id", "seq", "ec_number"]:
            raise ValueError(f"{file.name} 表头不符。")
        yield from rows


def verify_release(folder, swiss_prot):
    """从原始 EC-Bench 表和固定数据库版本独立还原分区，只核对、不写回数据。"""
    from collections import Counter
    from sklearn.model_selection import train_test_split

    folder = Path(folder).expanduser().resolve()
    expected = {
        "train_100.csv": "744b82ba82d6898b346c1ec48d490a709ed4ca057a9c49db170765c9f977355f",
        "train_30.csv": "88a7b83071724e0966970fe892812cb7c589bff1d68e1e722e6681c3934e97e5",
        "test_ec.csv": "87a1420970075fa264913c8c8bd1cf714ab3a9dd2d3b3d4d926ba418586695b9",
    }
    for name, sha in expected.items():
        _check_source(folder / name, sha)
    catalog, previous = _swiss_prot(Path(swiss_prot).expanduser().resolve())
    print("已核验 UniProtKB/Swiss-Prot 2026_04 原始文件，共 576,073 个条目。", flush=True)
    in30 = {name for name, _, _ in _read_ecbench(folder / "train_30.csv")}

    def pool(filename, external):
        count = Counter()
        # 仅合并 EC-Bench 原表中同序列且在指定版本复核通过的记录。
        groups = {}
        for name, seq, old in _read_ecbench(folder / filename):
            count["输入"] += 1
            if name in catalog:
                primary = name
            else:
                ids = previous.get(name, [])
                if not ids:
                    count["无对应登录号"] += 1
                    continue
                matched = [ac for ac in ids if catalog[ac][0] == seq]
                if not matched:
                    count["序列不同"] += 1
                    continue
                if len(matched) != 1:
                    raise ValueError(f"{name} 的次级登录号映射不唯一。")
                primary = matched[0]
                count["唯一匹配次级号"] += 1
            canonical, codes = catalog[primary]
            if canonical != seq:
                count["序列不同"] += 1
                continue
            if not codes:
                count["无EC"] += 1
                continue
            # 原始 EC 仅用于统计新旧注释的差异，不用于填补缺失。
            old_labels = set(old.split(","))
            count["EC编号集合变化"] += int(old_labels != codes)
            count["一级集合变化"] += int(
                {k.split(".")[0] for k in old_labels} != {k.split(".")[0] for k in codes}
            )
            count["通过核注"] += 1
            members, terms, history = groups.setdefault(seq, ([], set(), set()))
            history.update(k.split(".")[0] for k in old_labels)
            members.append(name)
            terms.update(codes)
        count["不同序列"] = len(groups)
        kept = []
        for seq, (members, terms, history) in groups.items():
            top = {e.split(".")[0] for e in terms}
            if len(top) != 1:
                count["跨大类序列"] += 1
                continue
            if history != top:
                count["纳入序列一级集合变化"] += 1
                if top == {"7"}:
                    count["纳入序列改为EC7"] += 1
            complete = all(
                len(e.split(".")) == 4 and all(x.isdecimal() for x in e.split(".")) for e in terms
            )
            flag = "" if external else str(int(any(k in in30 for k in members)))
            kept.append(
                [
                    members[0],
                    seq,
                    next(iter(top)),
                    str(int(len(terms) == 1)),
                    str(int(complete)),
                    flag,
                    str(len(members)),
                ]
            )
        count["纳入序列"] = len(kept)
        print(filename, dict(count), flush=True)
        return kept

    pool_train = pool("train_100.csv", False)
    pool_test = pool("test_ec.csv", True)
    y = np.array([int(r[2]) for r in pool_train])
    index = np.arange(len(y))
    train, hold = train_test_split(index, test_size=0.2, stratify=y, random_state=seed)
    val, inside = train_test_split(hold, test_size=0.5, stratify=y[hold], random_state=seed)
    part = {
        "train": train,
        "val": val,
        "internal": inside,
        "external": np.arange(len(pool_test)),
    }
    for key, (file, n, _) in TABLES.items():
        source = pool_test if key == "external" else pool_train
        order = np.sort(part[key])
        if len(order) != n:
            raise ValueError(f"{file} 分区行数异常。")
        with (DATA / file).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            if tuple(next(rows)) != COLUMNS:
                raise ValueError(f"{file} 列名不一致。")
            for line, (i, row) in enumerate(zip(order, rows, strict=True), 2):
                if source[i] != row:
                    raise ValueError(f"{file} 第 {line} 行未能还原。")
        print(f"{file} 共 {n:,} 行全部匹配，七个字段和行序均一致。", flush=True)
    print("四个分区共 210,281 条序列的一级 EC 标签均通过 2026_04 版核验。")


def verify_features():
    """用单序列公式核对批量实现。两种实现共用属性数值和 CTD 分组表。

    每分区取七类各一条及最短、最长序列，另取两个训练示例。
    检验以分组归一化后的向量为准，既可单独运行，也可核对现有特征缓存。
    """
    from collections import Counter
    from itertools import product
    from math import fsum, sqrt
    from statistics import fmean, pstdev

    ABC = "ACDEFGHIKLMNPQRSTVWY"

    def require(ok, msg):
        if not ok:
            raise ValueError(msg)

    def assignment(s, groups):
        to_group = {aa: i for i, members in enumerate(groups) for aa in members}
        return [to_group[a] for a in s]

    def count_windows(x, alphabet_size, order):
        hist = Counter(tuple(x[i : i + order]) for i in range(len(x) - order + 1))
        counts = [hist[t] for t in product(range(alphabet_size), repeat=order)]
        require(sum(counts) == len(x) - order + 1, "窗口总数异常")
        return counts

    def ctd(s, group_rows):
        comp, trans, dist = [], [], []
        n = len(s)
        for groups in group_rows:
            x = assignment(s, groups)
            for g in range(3):
                pos = [i for i, t in enumerate(x, 1) if t == g]
                m = len(pos)
                comp.append(m / n)
                if not m:
                    dist.extend([0.0] * 5)
                    continue
                for rank in (1, m // 4, m // 2, 3 * m // 4, m):
                    dist.append(pos[max(rank, 1) - 1] / n)
            pairs = Counter(tuple(sorted(p)) for p in zip(x, x[1:]))
            trans.extend(pairs[t] / (n - 1) for t in ((0, 1), (0, 2), (1, 2)))
        return comp + trans + dist

    def pseudo(s, aac, zscore):
        n = len(s)
        scaled = [[prop[aa] for aa in s] for prop in zscore]
        theta = []
        for k in range(1, 31):
            if k >= n:
                theta.append(0.0)
                continue
            theta.append(
                fsum((z[i] - z[i + k]) ** 2 for z in scaled for i in range(n - k)) / (3 * (n - k))
            )

        def encode(values):
            weighted = [0.05 * v for v in values]
            denom = 1.0 + fsum(weighted)
            require(abs(denom) > 1e-10, "伪组成的权重分母过小")
            return [v / denom for v in aac + weighted]

        return encode(theta)

    def moran(s, indices):
        n = len(s)
        ans = []
        for prop in indices:
            v = [prop[aa] for aa in s]
            mu = fmean(v)
            centered = [a - mu for a in v]
            deviation = fsum(a * a for a in centered)
            require(deviation > 0, "Moran 属性方差为零")
            for k in range(1, 31):
                if k >= n:
                    ans.append(0.0)
                else:
                    cross = fsum(centered[i] * centered[i + k] for i in range(n - k))
                    ans.append((n * cross) / ((n - k) * deviation))
        return ans

    def manual(s, constants):
        groups, zscore, indices = constants
        n = len(s)
        require(n >= 3 and set(s).issubset(set(ABC)), "序列过短或含非标准字符")
        block = {"AAC": [s.count(a) / n for a in ABC]}
        block["DPC"] = [v / (n - 1) for v in count_windows([ABC.index(a) for a in s], 20, 2)]
        z = []
        for i in range(n - 5):
            code = sum(ABC.index(s[i + j]) * 20 ** (5 - j) for j in range(6))
            token = int(vocabulary()[code])
            if token:
                z.append(token)
        block["6-mer"] = ([0] * 500 + z)[-500:]
        block["PseAAC"] = pseudo(s, block["AAC"], zscore)
        block["CTD"] = ctd(s, groups)
        block["Moran"] = moran(s, indices)
        return block, 0

    scales = []
    for k in ("Hydrophobicity", "Hydrophilicity", "SideChainMass"):
        attr = PROPS[k]
        mu, sd = fmean(attr), pstdev(attr)
        scales.append({a: (x - mu) / sd for a, x in zip(PROP_ORDER, attr, strict=True)})
    # 仿射变换不改变 Moran 自相关，所以此处直接采用未经标准化的属性值。
    indices = [dict(zip(PROP_ORDER, p, strict=True)) for p in AAINDEX.values()]
    constants = (tuple(CTD_GROUPS.values()), scales, indices)
    ids, y, lengths, seqs, parts = _read_tables()
    if not VOCAB_FILE.exists():
        fit_vocabulary()
    selected = []
    for key, arr in parts.items():
        sub = [arr[lengths[arr].argmin()], arr[lengths[arr].argmax()]]
        if key == "train":
            sub += [i for i in arr if ids[i] in {"P00829", "P00395"}]
        for tag in range(1, 8):
            sub.append(next(i for i in arr if y[i] == tag and i not in sub))
        selected.extend(sub)
    require(len(selected) == len(set(selected)) == 38, "核验样本选择异常。")
    raw = encode(ids[selected].tolist(), [seqs[i] for i in selected])
    errors = dict.fromkeys(main, 0.0)
    for key in main:
        if (BASE / (key + ".npy")).exists():
            stored = np.load(BASE / (key + ".npy"), mmap_mode="r")
            require(stored.shape == (len(ids), dims[key]), "缓存尺寸不符")
            require(np.array_equal(stored[selected], raw[key]), "代表样本与缓存不符")
    for j, i in enumerate(selected):
        sample, _ = manual(seqs[i], constants)
        for key in main:
            v = sample[key]
            require(len(v) == dims[key], f"{key} 的列数有误")
            if key == "6-mer":
                require(np.array_equal(v, raw[key][j]), "6-mer 位置编号有误")
                continue
            ref = np.asarray(v) / sqrt(fsum(a * a for a in v))
            diff = float(np.max(np.abs(raw[key][j] - ref)))
            require(diff <= 1e-6, f"{key} 的核验误差达到 {diff:g}")
            errors[key] = max(errors[key], diff)
    print("38 条代表序列的逐项最大绝对误差", errors)
    print("复核分量数", sum(v.size for v in raw.values()))


def verify_tokenizer():
    """可选对照。使用 Keras-Preprocessing 1.1.2 的分词器和 pad_sequences。
    先在相同的 160 条训练序列上比较全部词号，再核对完整训练词表中的查询。
    不修改已建立的词表或特征矩阵。
    """
    from itertools import islice
    from unittest.mock import patch

    try:
        from keras_preprocessing.text import Tokenizer
        from keras_preprocessing.sequence import pad_sequences
    except ImportError as err:
        raise SystemExit("请先安装 Keras-Preprocessing==1.1.2。") from err
    check_token_cache()

    def take(part, n):
        with (DATA / TABLES[part][0]).open(encoding="utf-8-sig", newline="") as src:
            return [r["seq"] for r in islice(csv.DictReader(src), n)]

    def segments(s):
        return [s[i : i + 6].lower() for i in range(len(s) - 5)]

    def key(token):
        return sum(AA.index(c) * 20 ** (5 - j) for j, c in enumerate(token.upper()))

    def reference(t, seqs):
        # 旧版 Keras 使用了 NumPy 2 已移除的字符串类型别名。兼容处理只在核验期间生效。
        with patch.object(np, "unicode_", np.str_, create=True):
            return pad_sequences(t.texts_to_sequences([segments(s) for s in seqs]), maxlen=500)

    train = take("train", 160)
    cases = train + take("val", 32) + take("internal", 32) + take("external", 32)
    cases += ["WWWWWW", "WWWWWW" + train[0][:65], "AAAAAAGGGGGG", train[12][:6] * 150]
    tok = Tokenizer(char_level=True)
    tok.fit_on_texts([segments(s) for s in train])
    vocab, meta = _make_vocab(train)
    if len(tok.word_index) != meta["distinct"] or any(
        int(vocab[key(w)]) != i for w, i in tok.word_index.items()
    ):
        raise ValueError("与 Keras 的词表编号不符。")
    np.testing.assert_array_equal(tokens6(cases, vocab), reference(tok, cases))
    print("小样本词表及编码与 Keras 一致，词数", meta["distinct"])
    del vocab, tok
    # 不在验证或测试上调用 fit。只复制查询需要的原有编号，未知项不填入字典。
    fixed = vocabulary()
    required = {w for s in cases for w in segments(s)}
    oracle = Tokenizer(char_level=True)
    oracle.word_index = {w: int(fixed[key(w)]) for w in required if fixed[key(w)] > 0}
    result = reference(oracle, cases)
    np.testing.assert_array_equal(tokens6(cases), result)
    print("仅训练集建表。Keras 逐项复核", len(cases), "条序列，", result.size, "个位置，差异 0。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只校验四表，不生成特征。")
    mode.add_argument(
        "--verify-release",
        nargs=2,
        metavar=("原始表目录", "Swiss-Prot压缩文件"),
        help="根据原始 EC-Bench 表与 2026_04 版数据库重新核验四表",
    )
    mode.add_argument(
        "--verify-features",
        action="store_true",
        help="以逐序列公式复核六组特征的批量实现",
    )
    mode.add_argument(
        "--verify-keras", action="store_true", help="按 SOLVE 六肽分支用 Keras 复核 260 条样例。"
    )
    args = parser.parse_args()
    if args.verify_features:
        verify_features()
    elif args.verify_keras:
        verify_tokenizer()
    elif args.verify_release:
        verify_release(*args.verify_release)
    elif args.check:
        read_inputs()
    else:
        build()
