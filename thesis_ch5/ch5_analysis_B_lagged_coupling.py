# -*- coding: utf-8 -*-
"""
第五章 分析 B：脑-瞳耦合的时滞特征（时滞互相关 + 滞后 KSG 互信息）
====================================================================

在 mi_robustness_analysis.py 的同一套数据解析、时间对齐与等长窗口规则上扩展，
回答零滞后分析无法回答的问题：瞳孔变化领先还是滞后于皮层非周期参数变化。

滞后符号约定（全文统一）：
    r(lag) = corr( pupil(t), param(t + lag) )
    lag > 0 ：瞳孔先变、参数后变 —— 瞳孔（LC-NE 唤醒）领先，支持自上而下调制
    lag < 0 ：参数先变、瞳孔后变 —— 皮层参数领先
    lag = 0 ：零滞后，即小论文的分析口径

分析内容：
  1. 每名被试×条件×脑区×参数，计算 lag = -10..+10 s 的逐滞后 Pearson r
     （非循环截断配对，避免 np.roll 环形接缝）
  2. 循环移位替代数据（移位下限由 ACF 1/e 衰减与谱支持决定，与稳健性流水线
     同一规则），逐滞后给出双侧 p 值，并在每个单元格的 21 个滞后内做 BH-FDR
  3. 在 lag = -5, 0, +5 s 三点补算 KSG(k=3) 互信息（bit），同样配循环移位
     替代与 mi_excess
  4. 提取峰值滞后 lag_peak（按 |r| 最大），组水平做 Wilcoxon（对 0）、
     Friedman（三条件）+ 配对 Wilcoxon + BH-FDR

输入路径默认与 mi_robustness_analysis.py 一致，可用命令行参数覆盖。

用法：
  python ch5_analysis_B_lagged_coupling.py                 # 正式运行
  python ch5_analysis_B_lagged_coupling.py --selftest      # 合成数据自检
  python ch5_analysis_B_lagged_coupling.py --diagnose      # 通道级诊断（不跑耦合分析）
  python ch5_analysis_B_lagged_coupling.py --subjects S01 S02   # 只跑指定被试

脑区映射默认使用内置权威清单（与已发表小论文同一 119 电极六脑区方案）；
--region-source txt 可强制改用区域文件，auto 仅在文件与权威清单完全一致时采用。
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import digamma

# --------------------------------------------------------------------------------------
# 默认路径（与 mi_robustness_analysis.py 保持一致）
# --------------------------------------------------------------------------------------
EEG_LOG_DIR = Path(r"F:\eye_eeg_1\jiequ\jiequ_eeg_ave")
PUPIL_DIR = Path(r"F:\eye_eeg\tongkong")
REGION_TXT = Path(r"f:\eye_eeg\EGI_HydroCel_129_brain_regions.txt")
OUT_DIR = Path(r"f:\eye_eeg\ouhe\results_ch5")

CONDITIONS = ["negative", "neutral", "positive"]
COND_VIDEO = {"negative": 1, "neutral": 2, "positive": 3}
VIDEO_COND = {1: "negative", 2: "neutral", 3: "positive"}
REGION_ORDER = ["prefrontal", "frontal", "central", "parietal", "temporal", "occipital"]
MAX_LAG = 10                 # 秒，对应 ±10 个 1 s 网格点
MI_LAGS = (-5, 0, 5)         # 只在这三个滞后点补算 KSG MI，控制计算量
KSG_K = 3
N_SUR_R = 500                # 互相关曲线的替代次数
N_SUR_MI = 200               # 滞后 MI 的替代次数
SEED = 20261027
ALPHA = 0.05
MIN_COVERAGE = 0.80          # 通道覆盖率阈值：在 被试×三条件 日志中出现比例≥该值才保留
SENS_MIN_N = 30              # 敏感性分析：剔除等长窗 n_i 低于该值的被试后重算组水平结果
# 脑区映射来源：canonical=内置权威清单（与已发表流水线 pac_region_pairwise_stats_violin.py
# 完全一致，默认）；txt=强制使用区域文件（六区不全则报错）；auto=文件与权威清单一致才用，
# 否则告警并回退 canonical。三种模式下只要区域文件存在，都会输出对照审计表。
REGION_SOURCE = "canonical"

# --------------------------------------------------------------------------------------
# 日志解析（与 mi_robustness_analysis.py 相同的格式规则）
# --------------------------------------------------------------------------------------
_HEADER_FILE_RE = re.compile(r"^文件:\s*(.+?)\s*$", re.M)
_CHAN_BLOCK_RE = re.compile(r"=== 通道 (\d+) 参数提取开始 ===")
_TP_RE = re.compile(
    r"时间点\s*(\d+):\s*\n\s*-\s*偏移\(offset\):\s*([-+]?\d*\.?\d+)"
    r"\s*\n\s*-\s*指数\(exponent\):\s*([-+]?\d*\.?\d+)")
_PUPIL_NAME_RE = re.compile(r"pupil_size_data_([A-Za-z0-9]+)_Video(\d+)_SMP_(\d+)s", re.I)
_PUPIL_HDR_RE = re.compile(r"^#\s*([^:]+):\s*(.+?)\s*$", re.M)


def parse_sprint_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = _HEADER_FILE_RE.search(text)
    if not m:
        raise ValueError(f"日志缺少 文件 头：{path}")
    csv_name = m.group(1).strip()
    sid = csv_name.split("_")[0]
    videos = tuple(sorted({int(v) for v in re.findall(r"video(\d+)", csv_name.lower())}))
    offsets, exponents = {}, {}
    pos = [(int(mm.group(1)), mm.end()) for mm in _CHAN_BLOCK_RE.finditer(text)]
    for i, (ch, start) in enumerate(pos):
        end = pos[i + 1][1] if i + 1 < len(pos) else len(text)
        block = text[start:end]
        cut = block.find("峰值 k:")
        if cut > 0:
            block = block[:cut]
        trips = _TP_RE.findall(block)
        if not trips:
            continue
        idx = np.array([int(t[0]) for t in trips], dtype=int)
        n = int(idx.max()) + 1
        o = np.full(n, np.nan)
        e = np.full(n, np.nan)
        o[idx] = [float(t[1]) for t in trips]
        e[idx] = [float(t[2]) for t in trips]
        offsets[ch], exponents[ch] = o, e
    return {"path": path, "csv_name": csv_name, "subject": sid,
            "videos": videos, "offsets": offsets, "exponents": exponents}


def parse_pupil_log(path: Path) -> Optional[dict]:
    m = _PUPIL_NAME_RE.search(path.name)
    if not m:
        return None
    sid, vid, dur = m.group(1), int(m.group(2)), int(m.group(3))
    t, y = [], []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                t.append(float(parts[0]))
                y.append(float(parts[1]))
            except ValueError:
                continue
    return {"path": path, "subject": sid, "video": vid, "declared_dur": dur,
            "t": np.array(t), "y": np.array(y)}


# --------------------------------------------------------------------------------------
# 脑区映射
# 权威清单 CANONICAL_REGION_CHANNELS 与已发表小论文流水线
# pac_region_pairwise_stats_violin.py 中的电极清单逐项一致（EGI HydroCel-129，
# 共 119 个皮层电极、六个脑区；E73/E74 等不在清单内的电极按小论文口径不纳入分区）。
# 区域 txt 仅作为可选对照：旧解析器要求标题行不含字母 E，一旦枕叶标题与电极编号同行
# （或使用“枕区”等别名）就会漏识别，使枕叶电极被并入中央区——故默认不再让 txt 覆盖权威清单。
# --------------------------------------------------------------------------------------
CANONICAL_REGION_CHANNELS: Dict[str, List[int]] = {
    "prefrontal": [1, 8, 14, 15, 21, 25, 22, 26, 32, 33, 38, 39, 43, 44, 49,
                   2, 9, 113, 114, 115, 120, 121, 122],
    "frontal": [6, 11, 16, 18, 23, 27, 34, 40, 3, 10, 116, 123],
    "central": [7, 31, 55, 80, 106, 12, 13, 19, 20, 24, 28, 29, 30, 35, 36,
                37, 4, 5, 104, 105, 110, 111, 112, 117, 118, 124],
    "parietal": [62, 72, 41, 42, 46, 47, 51, 52, 53, 54, 59, 60, 61, 84, 85,
                 86, 87, 91, 92, 93, 97, 98, 102, 103],
    "temporal": [45, 50, 56, 57, 58, 63, 64, 65, 68, 69, 94, 95, 96, 99, 100,
                 101, 107, 108, 109],
    "occipital": [70, 71, 75, 76, 77, 78, 79, 81, 82, 83, 66, 67, 88, 89, 90],
}

# 标题别名（顺序敏感：前额叶/ prefrontal 必须排在 额叶/ frontal 之前）
_REGION_KEYWORDS = [
    ("prefrontal", ("prefrontal", "前额叶", "前额")),
    ("frontal", ("frontal", "额叶")),
    ("central", ("central", "中央区", "中央")),
    ("parietal", ("parietal", "顶叶", "顶区")),
    ("temporal", ("temporal", "颞叶", "颞区")),
    ("occipital", ("occipital", "枕叶", "枕区")),
]


def _canonical_mapping() -> Dict[int, str]:
    out: Dict[int, str] = {}
    for region, channels in CANONICAL_REGION_CHANNELS.items():
        for ch in channels:
            out[ch] = region
    return out


def _parse_region_txt(path: Path) -> Dict[int, str]:
    """容错解析区域 txt：标题允许与 E 编号同行、允许中英文别名，标题识别前先剔除电极编号。"""
    mapping, cur = {}, None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        e_nums = [int(x) for x in re.findall(r"E(\d+)", line, flags=re.IGNORECASE)]
        head = re.sub(r"E\d+", "", line, flags=re.IGNORECASE)
        for region, kws in _REGION_KEYWORDS:
            if any(kw.lower() in head.lower() for kw in kws):
                cur = region
                break
        if cur is None:
            continue
        for ch in e_nums:
            mapping.setdefault(ch, cur)
    return mapping


def compare_region_mappings(txt_map: Dict[int, str],
                            canon: Dict[int, str]) -> pd.DataFrame:
    """区域文件 vs 权威清单的逐通道对照表。"""
    rows = []
    for ch in sorted(set(txt_map) | set(canon)):
        t_region = txt_map.get(ch, "NOT_IN_TXT")
        c_region = canon.get(ch, "NOT_IN_CANONICAL")
        rows.append({"channel": ch, "canonical_region": c_region,
                     "txt_region": t_region, "agreement": t_region == c_region})
    return pd.DataFrame(rows)


def write_mapping_audit(out_dir: Path) -> Optional[Path]:
    """区域文件存在时输出 txt 与权威清单的对照审计表，返回审计表路径（无文件则 None）。"""
    if not REGION_TXT.exists():
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = compare_region_mappings(_parse_region_txt(REGION_TXT), _canonical_mapping())
    path = out_dir / "ch5_region_mapping_audit.csv"
    audit.to_csv(path, index=False, encoding="utf-8-sig")
    n_dis = int((~audit["agreement"]).sum())
    print(f"[map] 区域文件审计：共 {len(audit)} 通道，与权威清单不一致 {n_dis} 个"
          f" -> {path.name}")
    return path


def build_region_mapping() -> Dict[int, str]:
    """返回 通道->脑区 映射，来源由全局 REGION_SOURCE 控制。"""
    canon = _canonical_mapping()
    if REGION_SOURCE == "canonical" or not REGION_TXT.exists():
        if REGION_SOURCE != "canonical" and not REGION_TXT.exists():
            print(f"[map][warn] 未找到区域文件 {REGION_TXT}，回退内置权威清单 "
                  f"（{len(canon)} 通道、六脑区）")
        return dict(canon)
    txt_map = _parse_region_txt(REGION_TXT)
    present_regions = {r for r in REGION_ORDER if r in set(txt_map.values())}
    missing_regions = [r for r in REGION_ORDER if r not in present_regions]
    if REGION_SOURCE == "txt":
        if missing_regions or not txt_map:
            raise RuntimeError(
                f"区域文件 {REGION_TXT} 解析后缺少脑区 {missing_regions} 或为空，"
                "无法使用 --region-source txt；请修正文件标题，或改用默认 canonical。")
        return txt_map
    # auto：与权威清单完全一致才采用文件映射，否则告警并回退 canonical
    if txt_map == canon:
        print(f"[map] 区域文件与权威清单完全一致（{len(txt_map)} 通道），采用文件映射。")
        return dict(txt_map)
    print(f"[map][warn] 区域文件与权威清单不一致（文件 {len(txt_map)} 通道、"
          f"缺脑区 {missing_regions or '无'}；权威清单 {len(canon)} 通道、六脑区齐全），"
          "自动回退 canonical，逐通道差异见 ch5_region_mapping_audit.csv")
    return dict(canon)


# --------------------------------------------------------------------------------------
# 时间对齐 / 连续段 / 等长窗口（与稳健性流水线同一规则）
# --------------------------------------------------------------------------------------
def pair_pupil_to_params(pl: dict, n_tp: int, tol_direct: float = 0.5,
                         max_gap: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """瞳孔样本放到 SPRiNT 原生 1 s 网格（窗口中心 k+1 s）。返回 (values, valid)。"""
    centers = np.arange(n_tp, dtype=float) + 1.0
    ok = np.isfinite(pl["t"]) & np.isfinite(pl["y"])
    t, y = pl["t"][ok], pl["y"][ok]
    vals = np.full(n_tp, np.nan)
    valid = np.zeros(n_tp, dtype=bool)
    if t.size == 0:
        return vals, valid
    right = np.searchsorted(t, centers, side="left")
    left = np.clip(right - 1, 0, t.size - 1)
    right = np.clip(right, 0, t.size - 1)
    d_left = np.abs(centers - t[left])
    d_right = np.abs(centers - t[right])
    use_left = d_left <= d_right
    d_near = np.where(use_left, d_left, d_right)
    v_near = np.where(use_left, y[left], y[right])
    direct = d_near <= tol_direct
    vals[direct], valid[direct] = v_near[direct], True
    need = ~direct
    if np.any(need):
        gap = t[right] - t[left]
        brack = need & (right != left) & (gap <= max_gap)
        if np.any(brack):
            w = (centers[brack] - t[left[brack]]) / (t[right[brack]] - t[left[brack]])
            vals[brack] = y[left[brack]] + w * (y[right[brack]] - y[left[brack]])
            valid[brack] = True
    outside = (centers < t[0] - tol_direct) | (centers > t[-1] + tol_direct)
    valid[outside] = False
    return vals, valid


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def earliest_start(mask: np.ndarray, n: int) -> Optional[int]:
    """最早的长度≥n 的连续有效段起点（native_equal 的 earliest_ni 规则）。"""
    cur = 0
    for i, v in enumerate(mask):
        cur = cur + 1 if v else 0
        if cur >= n:
            return i - n + 1
    return None


def acf_decay_lag(x: np.ndarray, thr: float = 1.0 / math.e) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 5:
        return np.nan
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return np.nan
    for lag in range(1, min(60, x.size - 2) + 1):
        if float(np.dot(x[:-lag], x[lag:]) / denom) < thr:
            return float(lag)
    return np.nan


def min_shift_of(y: np.ndarray, spectral_support_s: float = 2.0, step_s: float = 1.0) -> int:
    n = y.size
    base = int(math.ceil(spectral_support_s / step_s))
    lag = acf_decay_lag(y)
    if not np.isfinite(lag):
        return max(base, min(n // 2 - 1, max(2, math.ceil(n / 4))))
    return max(base, int(math.ceil(lag)))


# --------------------------------------------------------------------------------------
# 统计工具
# --------------------------------------------------------------------------------------
def bh_fdr(pvals: Sequence[float], alpha: float = ALPHA) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    tmp = np.empty(m)
    tmp[order] = adj
    out[ok] = tmp
    return out


def ksg_mi_1d(x: np.ndarray, y: np.ndarray, k: int = KSG_K) -> float:
    """KSG 估计器 1（max 范数联合半径），单位 bit；样本不足返回 NaN。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    if n < max(k + 1, 11) or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    kk = min(k, n - 1)
    Dx = np.abs(x[:, None] - x[None, :])
    Dy = np.abs(y[:, None] - y[None, :])
    D = np.maximum(Dx, Dy)
    np.fill_diagonal(D, np.inf)
    eps = np.partition(D, kk - 1, axis=1)[:, kk - 1]
    nx = (Dx < eps[:, None]).sum(1) - 1
    ny = (Dy < eps[:, None]).sum(1) - 1
    mi_nats = digamma(kk) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1))
    return float(mi_nats / math.log(2))


# --------------------------------------------------------------------------------------
# 时滞分析
# --------------------------------------------------------------------------------------
def lagged_corr_curve(y: np.ndarray, x: np.ndarray, max_lag: int) -> Tuple[np.ndarray, np.ndarray]:
    """r(lag)=corr(pupil(t), param(t+lag))，非循环截断配对。返回 (lags, r)。"""
    n = y.size
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.full(lags.size, np.nan)
    for j, lag in enumerate(lags):
        if lag >= 0:
            a, b = y[:n - lag], x[lag:]
        else:
            a, b = y[-lag:], x[:n + lag]
        if a.size >= 10 and np.ptp(a) > 0 and np.ptp(b) > 0:
            r[j] = float(np.corrcoef(a, b)[0, 1])
    return lags, r


def surrogate_r_curves(y: np.ndarray, x: np.ndarray, max_lag: int, shifts: Sequence[int]
                       ) -> np.ndarray:
    """对每个循环移位算完整 r 曲线，返回 (n_shifts, 2*max_lag+1)。"""
    out = np.full((len(shifts), 2 * max_lag + 1), np.nan)
    for j, s in enumerate(shifts):
        _, out[j] = lagged_corr_curve(np.roll(y, int(s)), x, max_lag)
    return out


def analyze_subject(sid: str, blocks: Dict[str, dict], chans: List[int],
                    region_masks: Dict[str, np.ndarray], rng: np.random.Generator
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (时滞曲线长表, 峰值表, 滞后 MI 表)。"""
    # 三条件等长：native_equal 的 earliest_ni 规则
    n_i = min(longest_run(blocks[c]["valid"]) for c in CONDITIONS)
    if n_i < max(KSG_K + 1, 11):
        raise ValueError(f"{sid} 等长窗仅 {n_i} 点，低于 MI 最低要求")

    curve_rows, peak_rows, mi_rows = [], [], []
    for cond in CONDITIONS:
        blk = blocks[cond]
        st = earliest_start(blk["valid"], n_i)
        sl = slice(st, st + n_i)
        pupil = blk["pupil"][sl]
        off = blk["off"][:, sl]
        exp = blk["exp"][:, sl]
        m = min_shift_of(pupil)
        all_shifts = [s for s in range(1, n_i) if min(s, n_i - s) >= m]
        if not all_shifts:
            raise ValueError(f"{sid}/{cond} 移位集合为空（m={m}, n={n_i}）")
        sur_r_shifts = rng.choice(all_shifts, size=min(N_SUR_R, len(all_shifts)),
                                  replace=False)
        sur_mi_shifts = rng.choice(all_shifts, size=min(N_SUR_MI, len(all_shifts)),
                                   replace=False)

        for param_name, Xall in (("offset", off), ("exponent", exp)):
            for region in REGION_ORDER:
                mask = region_masks[region]
                if not mask.any():
                    continue
                x = np.nanmean(Xall[mask], axis=0)      # 区域内通道先平均（与 reg_mean 一致）
                if not np.isfinite(x).all() or np.ptp(x) == 0:
                    continue

                # ---- 1. 观测 r 曲线 + 替代零分布 ----
                lags, r_obs = lagged_corr_curve(pupil, x, MAX_LAG)
                r_sur = surrogate_r_curves(pupil, x, MAX_LAG, sur_r_shifts)
                with np.errstate(invalid="ignore"):
                    p_sur = (1.0 + (np.abs(r_sur) >= np.abs(r_obs)[None, :]).sum(0)) \
                        / (r_sur.shape[0] + 1)
                p_fdr = bh_fdr(p_sur)
                for j, lag in enumerate(lags):
                    curve_rows.append({"subject_id": sid, "condition": cond,
                                       "region": region, "parameter": param_name,
                                       "lag": int(lag), "r": r_obs[j],
                                       "sur_p": p_sur[j], "sur_p_fdr": p_fdr[j],
                                       "n_points": n_i, "n_surrogates": r_sur.shape[0]})

                # ---- 2. 峰值滞后 ----
                j_peak = int(np.nanargmax(np.abs(r_obs)))
                peak_rows.append({"subject_id": sid, "condition": cond, "region": region,
                                  "parameter": param_name, "lag_peak": int(lags[j_peak]),
                                  "r_peak": r_obs[j_peak],
                                  "r_zero_lag": r_obs[MAX_LAG], "n_points": n_i,
                                  "min_shift": m})

                # ---- 3. 三个代表滞后点的 KSG MI ----
                Dx_cache = {}
                for lag in MI_LAGS:
                    if lag >= 0:
                        x_lag = np.roll(x, lag)        # param(t+lag) 的循环实现
                    else:
                        x_lag = np.roll(x, lag)
                    mi_obs = ksg_mi_1d(pupil, x_lag, KSG_K)
                    mi_sur = np.array([ksg_mi_1d(pupil, np.roll(x_lag, int(s)), KSG_K)
                                       for s in sur_mi_shifts], float)
                    mi_sur = mi_sur[np.isfinite(mi_sur)]
                    p_mi = np.nan
                    if mi_sur.size and np.isfinite(mi_obs):
                        p_mi = (1.0 + (mi_sur >= mi_obs).sum()) / (mi_sur.size + 1)
                    mi_rows.append({"subject_id": sid, "condition": cond, "region": region,
                                    "parameter": param_name, "lag": lag,
                                    "mi_ksg_bit": mi_obs,
                                    "mi_excess_bit": (mi_obs - np.nanmean(mi_sur))
                                    if np.isfinite(mi_obs) and mi_sur.size else np.nan,
                                    "sur_p": p_mi, "n_points": n_i,
                                    "n_surrogates": int(mi_sur.size), "k_neighbors": KSG_K})
    return pd.DataFrame(curve_rows), pd.DataFrame(peak_rows), pd.DataFrame(mi_rows)


# --------------------------------------------------------------------------------------
# 组水平推断
# --------------------------------------------------------------------------------------
def group_tests(peaks: pd.DataFrame, mi_tab: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(family, test, region, parameter, contrast, stat, p, note=""):
        rows.append({"family": family, "test": test, "region": region,
                     "parameter": parameter, "contrast": contrast,
                     "statistic": stat, "p_raw": p, "note": note})

    for param in ("offset", "exponent"):
        for region in REGION_ORDER:
            d = peaks[(peaks["parameter"] == param) & (peaks["region"] == region)]
            if d.empty:
                continue
            # 峰值滞后对 0 的单样本 Wilcoxon（每条件）
            for cond in CONDITIONS:
                v = d[d["condition"] == cond]["lag_peak"].dropna().to_numpy()
                if np.unique(v).size < 2 or v.size < 5:
                    add("lag_peak_vs0", "wilcoxon", region, param, cond, np.nan, np.nan,
                        f"n={v.size}，不可评估")
                    continue
                try:
                    w, p = stats.wilcoxon(v, zero_method="wilcox", alternative="two-sided")
                    add("lag_peak_vs0", "wilcoxon", region, param, cond, float(w), float(p))
                except ValueError as exc:
                    add("lag_peak_vs0", "wilcoxon", region, param, cond, np.nan, np.nan, str(exc))
            # 三条件 Friedman（被试内配对）
            wide = d.pivot_table(index="subject_id", columns="condition",
                                 values="lag_peak", aggfunc="first").dropna()
            if len(wide) >= 5 and set(CONDITIONS).issubset(wide.columns):
                try:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        chi, p = stats.friedmanchisquare(
                            *[wide[c].to_numpy() for c in CONDITIONS])
                    if not np.isfinite(chi):
                        raise ValueError("三条件取值完全并列，Friedman 统计量不可定义")
                    w_kendall = float(chi) / (len(wide) * (3 - 1))
                    add("lag_peak_friedman", "friedman", region, param,
                        "negative/neutral/positive", float(chi), float(p),
                        f"Kendall W={w_kendall:.4f}, n={len(wide)}")
                except ValueError as exc:
                    add("lag_peak_friedman", "friedman", region, param,
                        "negative/neutral/positive", np.nan, np.nan, str(exc))
                for a, b in (("negative", "neutral"), ("negative", "positive"),
                             ("neutral", "positive")):
                    diff = (wide[a] - wide[b]).to_numpy()
                    if np.unique(diff).size < 2:
                        continue
                    w, pp = stats.wilcoxon(diff, zero_method="wilcox",
                                           alternative="two-sided")
                    add("lag_peak_paired", "wilcoxon", region, param, f"{a}-{b}",
                        float(w), float(pp), f"n={len(wide)}")

    # BH-FDR：按检验家族分别校正
    out = pd.DataFrame(rows)
    out["p_adjusted"] = np.nan
    for fam, idx in out.groupby("family", dropna=False).groups.items():
        idx = list(idx)
        out.loc[idx, "p_adjusted"] = bh_fdr(out.loc[idx, "p_raw"].to_numpy())
    return out


# --------------------------------------------------------------------------------------
# 绘图
# --------------------------------------------------------------------------------------
def setup_font() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            matplotlib.rcParams["font.sans-serif"] = [name]
            break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 150


def make_figures(curves: pd.DataFrame, peaks: pd.DataFrame, mi_tab: pd.DataFrame,
                 out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    setup_font()
    colors = {"negative": "#C00000", "neutral": "#7F7F7F", "positive": "#2E75B6"}

    # 图 B1：平均时滞曲线（行=参数，列=脑区），阴影=被试间 95% CI
    fig, axes = plt.subplots(2, 6, figsize=(17, 6.2), sharex=True, sharey="row")
    for ri, param in enumerate(("offset", "exponent")):
        for ci, region in enumerate(REGION_ORDER):
            ax = axes[ri, ci]
            d = curves[(curves["parameter"] == param) & (curves["region"] == region)]
            for cond in CONDITIONS:
                dd = d[d["condition"] == cond].groupby("lag")["r"]
                m = dd.mean()
                se = dd.std() / np.sqrt(dd.count())
                ax.plot(m.index, m.values, color=colors[cond], lw=1.6, label=cond)
                ax.fill_between(m.index, (m - 1.96 * se).values, (m + 1.96 * se).values,
                                color=colors[cond], alpha=0.15)
            ax.axvline(0, color="black", lw=0.8, ls="--")
            ax.axhline(0, color="black", lw=0.8)
            ax.grid(alpha=0.3)
            if ri == 0:
                ax.set_title(region, fontsize=10)
            if ci == 0:
                ax.set_ylabel(f"{param}\nr(lag)")
            if ri == 1:
                ax.set_xlabel("lag（秒，>0 瞳孔领先）")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("图 B1：瞳孔—非周期参数时滞互相关曲线（均值±95%CI）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_B1_lagged_corr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 图 B2：峰值滞后分布（exponent，六脑区小提琴+散点；空组自动跳过）
    d = peaks[peaks["parameter"] == "exponent"]
    cond_zh = {"negative": "负", "neutral": "中", "positive": "正"}
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.8), sharey=True)
    for ax, region in zip(axes, REGION_ORDER):
        dd = d[d["region"] == region]
        data, labels, cols = [], [], []
        for c in CONDITIONS:
            vals = dd[dd["condition"] == c]["lag_peak"].dropna().to_numpy()
            if vals.size:
                data.append(vals); labels.append(cond_zh[c]); cols.append(colors[c])
        if not data:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="#888")
            ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["负", "中", "正"], fontsize=9)
        else:
            positions = np.arange(1, len(data) + 1, dtype=float)
            parts = ax.violinplot(data, positions=positions,
                                  showmeans=True, showmedians=False)
            for body, col in zip(parts["bodies"], cols):
                body.set_facecolor(col); body.set_alpha(0.35)
            for vals, col, pos in zip(data, cols, positions):
                ax.scatter(np.full(vals.size, pos, dtype=float) +
                           rng_uniform(vals.size, 0.08), vals, s=14,
                           color=col, alpha=0.8)
            ax.set_xticks(positions); ax.set_xticklabels(labels, fontsize=9)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title(region, fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("峰值滞后 lag_peak（秒，>0 瞳孔领先）")
    fig.suptitle("图 B2：Exponent 耦合峰值滞后的被试分布", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig_B2_peak_lag_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 图 B3：三个滞后点的 KSG MI（exponent 组均值±SE，替代显著标注 *）
    d = mi_tab[mi_tab["parameter"] == "exponent"]
    agg = (d.groupby(["region", "condition", "lag"])
           .agg(mi=("mi_ksg_bit", "mean"),
                se=("mi_ksg_bit", lambda s: s.std() / np.sqrt(s.count())),
                p=("sur_p", "median")).reset_index())
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.25
    x = np.arange(6)
    for i, cond in enumerate(CONDITIONS):
        vals, errs, sig = [], [], []
        for region in REGION_ORDER:
            dd = agg[(agg["region"] == region) & (agg["condition"] == cond)]
            vals.append(dd["mi"].mean()); errs.append(dd["se"].mean())
            sig.append((dd["p"] < ALPHA).sum())
        ax.bar(x + (i - 1) * width, vals, width, yerr=errs, capsize=3,
               color=colors[cond], label=cond, alpha=0.88)
        for xi, v, ns in zip(x + (i - 1) * width, vals, sig):
            if ns:
                ax.text(xi, v + 0.0006, "*", ha="center", fontsize=13, color="black")
    ax.set_xticks(x); ax.set_xticklabels(REGION_ORDER, rotation=15)
    ax.set_ylabel("KSG 互信息（bit，三滞后点均值）")
    ax.set_title("图 B3：Exponent–瞳孔滞后 KSG MI（* 表示该脑区至少一个滞后点替代检验 p<0.05）")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_B3_lagged_ksg_mi.png", bbox_inches="tight")
    plt.close(fig)
    print("[out] 已生成 fig_B1 / fig_B2 / fig_B3 三张图")


def rng_uniform(n: int, spread: float) -> np.ndarray:
    return np.random.default_rng(SEED).uniform(-spread, spread, n)


# --------------------------------------------------------------------------------------
# 队列装配
# --------------------------------------------------------------------------------------
def load_all(eeg_dir: Path, pupil_dir: Path, only_subjects: Optional[Sequence[str]]
             ) -> Tuple[Dict[str, dict], Dict[Tuple[str, int], dict], List[str],
                        List[int], pd.DataFrame]:
    logs: Dict[Tuple[str, int], dict] = {}
    for p in sorted(eeg_dir.glob("SPRiNT_parameters_*.log")):
        sl = parse_sprint_log(p)
        if len(sl["videos"]) == 1:
            logs[(sl["subject"], sl["videos"][0])] = sl
    pupils: Dict[Tuple[str, int], dict] = {}
    for p in sorted(pupil_dir.glob("*.log")):
        pl = parse_pupil_log(p)
        if pl is not None:
            pupils[(pl["subject"], pl["video"])] = pl
    sids = sorted({s for s, _ in logs})
    cohort = [s for s in sids
              if all((s, v) in logs and (s, v) in pupils for v in (1, 2, 3))]
    if only_subjects:
        cohort = [s for s in cohort if s in set(only_subjects)]
    if not cohort:
        raise RuntimeError("没有双模态三视频齐备的被试，检查输入路径")
    # 通道选择：覆盖率规则（替代旧的严格交集）。
    # 每个通道在 被试×三条件 共 n_cells 个日志中的出现比例 ≥ MIN_COVERAGE 才保留；
    # 个别被试缺失该通道时，build_blocks 以 NaN 填充并在区域平均时自动忽略。
    region_map = build_region_mapping()
    n_cells = len(cohort) * 3
    cov_rows = []
    for ch, region in region_map.items():
        present = sum(1 for s in cohort for v in (1, 2, 3)
                      if ch in logs[(s, v)]["offsets"])
        cov_rows.append({"channel": ch, "region": region,
                         "present_cells": present, "n_cells": n_cells,
                         "coverage": present / n_cells})
    coverage = pd.DataFrame(cov_rows).sort_values(["region", "channel"]).reset_index(drop=True)
    chans = sorted(coverage.loc[coverage["coverage"] >= MIN_COVERAGE, "channel"].tolist())
    if not chans:
        raise RuntimeError(f"覆盖率阈值 {MIN_COVERAGE} 下没有任何通道保留，请降低 --min-coverage")
    return logs, pupils, cohort, chans, coverage


def diagnose(eeg_dir: Path, pupil_dir: Path, out_dir: Path) -> None:
    """通道级诊断：日志实际通道 vs 脑区映射，定位 occipital 缺失是'通道不存在'还是'编号不匹配'。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = {}
    for p in sorted(eeg_dir.glob("SPRiNT_parameters_*.log")):
        sl = parse_sprint_log(p)
        if len(sl["videos"]) == 1:
            logs[(sl["subject"], sl["videos"][0])] = sl
    pupils = {}
    for p in sorted(pupil_dir.glob("*.log")):
        pl = parse_pupil_log(p)
        if pl is not None:
            pupils[(pl["subject"], pl["video"])] = pl
    cohort = sorted(s for s in {s for s, _ in logs}
                    if all((s, v) in logs and (s, v) in pupils for v in (1, 2, 3)))
    if not cohort:
        raise RuntimeError("没有双模态三视频齐备的被试，检查输入路径")

    region_map = build_region_mapping()
    audit_path = write_mapping_audit(out_dir)
    src = (f"{REGION_SOURCE} 模式（内置权威清单 {len(_canonical_mapping())} 通道、六脑区）"
           if REGION_SOURCE == "canonical" or not REGION_TXT.exists()
           else f"{REGION_SOURCE} 模式（区域文件 {REGION_TXT}）")
    n_cells = len(cohort) * 3
    log_channels = set()
    for s in cohort:
        for v in (1, 2, 3):
            log_channels.update(logs[(s, v)]["offsets"])
    mapped_channels = set(region_map)

    rows = []
    for ch in sorted(log_channels | mapped_channels):
        present = sum(1 for s in cohort for v in (1, 2, 3)
                      if ch in logs[(s, v)]["offsets"])
        rows.append({"channel": ch,
                     "region": region_map.get(ch, "UNMAPPED"),
                     "in_logs": ch in log_channels,
                     "in_mapping": ch in mapped_channels,
                     "present_cells": present, "n_cells": n_cells,
                     "coverage": present / n_cells})
    diag = pd.DataFrame(rows)
    diag_path = out_dir / "ch5_diagnose_channels.csv"
    diag.to_csv(diag_path, index=False, encoding="utf-8-sig")

    print(f"[diag] 映射来源：{src}")
    print(f"[diag] 队列 {len(cohort)} 人 × 3 条件 = {n_cells} 个日志单元格")
    print(f"[diag] 日志中出现的通道总数：{len(log_channels)}；映射表通道总数：{len(mapped_channels)}")
    unmapped = sorted(log_channels - mapped_channels)
    print(f"[diag] 日志有但映射表没有的通道（UNMAPPED）：{unmapped}")
    if unmapped:
        print("[diag]   说明：这些电极不在小论文六脑区电极清单内（如 E73/E74），"
              "按已发表分析口径不纳入任何脑区，属预期排除而非数据缺失。")
    print(f"[diag] 映射表有但日志中完全缺失的通道：{sorted(mapped_channels - log_channels)}")
    print("\n[diag] 分脑区统计（含 0 覆盖率通道）：")
    for region in REGION_ORDER + ["UNMAPPED"]:
        d = diag[diag["region"] == region]
        if not len(d):
            print(f"    {region:11s} 映射表中无此区通道")
            continue
        in_log = int(d["in_logs"].sum())
        kept = int((d["coverage"] >= MIN_COVERAGE).sum())
        covs = d["coverage"]
        print(f"    {region:11s} 映射 {len(d):3d} 个，日志存在 {in_log:3d} 个，"
              f"覆盖率≥{MIN_COVERAGE:.0%} {kept:3d} 个，"
              f"覆盖率范围 {covs.min():.2f}–{covs.max():.2f}")
    print(f"\n[diag] 完整诊断表：{diag_path}")
    if audit_path is not None:
        print(f"[diag] 区域文件 vs 权威清单审计表：{audit_path}")
    occ = diag[diag["region"] == "occipital"]
    if len(occ) and int(occ["in_logs"].sum()) > 0:
        print("[diag] 判读：occipital 电极在日志中真实存在，六脑区分析可直接进行；"
              "正式重跑后若某区仍为 0 通道，才是预处理剔除导致的结构性缺失。")
    else:
        print("[diag] 判读：occipital 全部 in_logs=False，说明预处理阶段已剔除，"
              "无法在本分析中恢复，只能按五脑区成文并在局限中说明。")


def build_blocks(sid: str, logs, pupils, chans: List[int]) -> Dict[str, dict]:
    blocks = {}
    for cond in CONDITIONS:
        v = COND_VIDEO[cond]
        sl, pl = logs[(sid, v)], pupils[(sid, v)]
        n_tp = len(next(iter(sl["offsets"].values())))
        vals, valid = pair_pupil_to_params(pl, n_tp)
        # 覆盖率规则下，个别被试可能缺少队列保留通道中的若干个：
        # 缺失通道整行填 NaN，区域平均时由 np.nanmean 自动忽略。
        off_rows, exp_rows, missing = [], [], []
        for c in chans:
            if c in sl["offsets"]:
                off_rows.append(np.asarray(sl["offsets"][c], dtype=float))
                exp_rows.append(np.asarray(sl["exponents"][c], dtype=float))
            else:
                off_rows.append(np.full(n_tp, np.nan))
                exp_rows.append(np.full(n_tp, np.nan))
                missing.append(c)
        off = np.vstack(off_rows)
        exp = np.vstack(exp_rows)
        # 任一通道在该秒有效即视为有效（缺失通道为 NaN，不再拖垮整列）
        finite = np.isfinite(off).any(0) & np.isfinite(exp).any(0)
        blocks[cond] = {"pupil": vals, "valid": valid & finite,
                        "off": off, "exp": exp, "missing_channels": missing}
    return blocks


# --------------------------------------------------------------------------------------
# 合成数据自检
# --------------------------------------------------------------------------------------
def _write_synthetic_logs(root: Path, n_subj: int = 6, n_tp: int = 60, seed: int = SEED,
                          short_subject: Optional[str] = None,
                          short_n_tp: int = 25,
                          drop_cells: Optional[Dict[Tuple[str, int], List[int]]] = None):
    """生成与真实日志同格式的合成 SPRiNT/瞳孔日志，植入 exponent/frontal 的 3 秒瞳孔领先。

    short_subject：该被试三条件仅生成 short_n_tp 个时间点（触发短窗敏感性）。
    drop_cells：{(被试, 视频): [通道...]}，这些日志不写指定通道（验证覆盖率规则与 NaN 填充）。
    """
    rng = np.random.default_rng(seed)
    drop_cells = drop_cells or {}
    eeg_dir, pupil_dir = root / "eeg", root / "tongkong"
    eeg_dir.mkdir(parents=True); pupil_dir.mkdir(parents=True)
    region_map = build_region_mapping()
    # 每个脑区取 4 个通道，保证六脑区都有数据
    chans = sorted({c for r in REGION_ORDER
                    for c in [k for k, v in region_map.items() if v == r][:4]})

    for i in range(1, n_subj + 1):
        sid = f"S{i:02d}"
        cur_n_tp = short_n_tp if sid == short_subject else n_tp
        pupil_by_cond = {}
        for v, cond in VIDEO_COND.items():
            # AR(1) 瞳孔序列
            pupil = np.zeros(cur_n_tp)
            for t in range(1, cur_n_tp):
                pupil[t] = 0.6 * pupil[t - 1] + rng.normal(0, 1)
            pupil_by_cond[cond] = pupil

            # 瞳孔日志：120 Hz，时间戳 1/120 递增；参数网格中心为 1..n_tp 秒
            pt = np.arange(cur_n_tp * 120) / 120.0
            py = np.repeat(pupil, 120) + rng.normal(0, 0.02, cur_n_tp * 120)
            with (pupil_dir / f"pupil_size_data_{sid}_Video{v}_SMP_{cur_n_tp}s.log").open(
                    "w", encoding="utf-8") as fh:
                fh.write(f"# subject: {sid}\n# video: {v}\n# fs: 120\n")
                for tt, yy in zip(pt, py):
                    fh.write(f"{tt:.6f}\t{yy:.6f}\n")

            # SPRiNT 日志（drop_cells 指定的通道在该日志中整段缺失）
            omitted = set(drop_cells.get((sid, v), []))
            with (eeg_dir / f"SPRiNT_parameters_{sid}_video{v}_syn.log").open(
                    "w", encoding="utf-8") as fh:
                fh.write(f"文件: {sid}_video{v}_syn.csv\n被试ID: {sid}\n")
                fh.write(f"数据加载成功，形状: ({cur_n_tp}, 10)\n")
                for ch in chans:
                    if ch in omitted:
                        continue
                    fh.write(f"=== 通道 {ch} 参数提取开始 ===\n")
                    for k in range(cur_n_tp):
                        if region_map[ch] == "frontal":
                            # 瞳孔领先 3 秒：param(t) 含 pupil(t-3)
                            src = pupil[max(0, k - 3)]
                            exp_v = 1.5 + 0.7 * src + rng.normal(0, 0.2)
                        else:
                            exp_v = 1.5 + rng.normal(0, 0.3)
                        off_v = 0.5 + rng.normal(0, 0.1)
                        fh.write(f"时间点 {k}:\n  - 偏移(offset): {off_v:.6f}\n"
                                 f"  - 指数(exponent): {exp_v:.6f}\n")
                    fh.write("峰值 k: 无\n")
    return eeg_dir, pupil_dir, chans


def selftest() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ch5B_"))

    # ---- 映射模块单元测试（不依赖合成日志）----
    global EEG_LOG_DIR, PUPIL_DIR, REGION_TXT, N_SUR_R, N_SUR_MI, SENS_MIN_N, REGION_SOURCE
    saved_txt, saved_src = REGION_TXT, REGION_SOURCE
    canon = _canonical_mapping()
    # 1) 权威清单完整性：119 通道、六区齐全、枕叶 15 个且与小论文清单一致
    expect_occ = {66, 67, 70, 71, 75, 76, 77, 78, 79, 81, 82, 83, 88, 89, 90}
    got_occ = {c for c, r in canon.items() if r == "occipital"}
    ok_canon = (len(canon) == 119
                and set(CANONICAL_REGION_CHANNELS) == set(REGION_ORDER)
                and got_occ == expect_occ)
    print(f"[selftest] 权威清单：{len(canon)} 通道、六区、枕叶 {len(got_occ)} 个 "
          f"-> {'PASS' if ok_canon else 'FAIL'}")
    # 2) 容错解析：标题与 E 编号同行 + “枕区”别名 + 英文标题，均应正确归区
    bad_txt = tmp / "regions_bad.txt"
    bad_txt.write_text(
        "前额叶 Prefrontal E1 E2 E113\n"
        "额叶 Frontal E3 E6\n"
        "中央区 Central E4 E5 E7\n"
        "顶区 E41 E62\n"
        "颞区 Temporal E45 E94\n"
        "枕区 Occipital E70 E75 E66\nE90 E83\n",
        encoding="utf-8")
    parsed = _parse_region_txt(bad_txt)
    ok_parse = (parsed.get(113) == "prefrontal" and parsed.get(3) == "frontal"
                and parsed.get(41) == "parietal" and parsed.get(94) == "temporal"
                and {parsed.get(c) for c in (70, 75, 66, 90, 83)} == {"occipital"})
    print(f"[selftest] 容错 txt 解析（同行标题/别名/续行） -> {'PASS' if ok_parse else 'FAIL'}")
    # 3) source 开关：txt 缺区报错；auto 不一致回退 canonical、一致时采用文件
    no_occ_txt = tmp / "regions_no_occipital.txt"
    no_occ_txt.write_text(
        "前额叶 E1 E2\n额叶 E3 E6\n中央区 E4 E7\n顶叶 E41 E62\n颞叶 E45 E94\n",
        encoding="utf-8")
    REGION_TXT = no_occ_txt
    REGION_SOURCE = "txt"
    try:
        build_region_mapping()
        ok_txt_guard = False
    except RuntimeError:
        ok_txt_guard = True
    REGION_SOURCE = "auto"
    ok_auto = build_region_mapping() == canon       # 缺区文件 -> 回退 canonical
    good_txt = tmp / "regions_good.txt"
    lines = []
    for region, chs in CANONICAL_REGION_CHANNELS.items():
        lines.append(region + " " + " ".join(f"E{c}" for c in chs))
    good_txt.write_text("\n".join(lines), encoding="utf-8")
    REGION_TXT = good_txt
    ok_auto = ok_auto and build_region_mapping() == canon  # 完全一致 -> 采用文件
    print(f"[selftest] region-source 守卫与 auto 回退/采纳 "
          f"-> {'PASS' if (ok_txt_guard and ok_auto) else 'FAIL'}")
    # 4) 审计表：故意制造分歧，确认 disagreement 被标出且落盘
    audit = compare_region_mappings(parsed, canon)
    ok_audit = (len(audit) == len(set(parsed) | set(canon))
                and (~audit["agreement"]).sum() > 0)
    ap_path = write_mapping_audit(tmp / "audit_dir")
    ok_audit = ok_audit and ap_path is not None and ap_path.exists()
    print(f"[selftest] 映射审计表生成与分歧标记 -> {'PASS' if ok_audit else 'FAIL'}")
    REGION_TXT, REGION_SOURCE = saved_txt, saved_src

    # 故障注入：S06 短窗（25 点，触发敏感性）；3 个日志缺全部枕叶通道
    # （枕叶通道覆盖率 = 15/18 = 0.833 ≥ 0.80，应保留并在对应被试处 NaN 填充）
    region_map = build_region_mapping()
    occ_ch = [k for k, v in region_map.items() if v == "occipital"][:4]
    drop_cells = {("S01", 1): occ_ch, ("S02", 2): occ_ch, ("S03", 1): occ_ch}
    eeg_dir, pupil_dir, _ = _write_synthetic_logs(
        tmp, short_subject="S06", short_n_tp=25, drop_cells=drop_cells)
    out_dir = tmp / "results_ch5"
    EEG_LOG_DIR, PUPIL_DIR = eeg_dir, pupil_dir
    REGION_TXT = tmp / "no_region_file.txt"
    N_SUR_R, N_SUR_MI = 200, 100       # 自检减少替代次数加速
    SENS_MIN_N = 30
    curves, peaks, mi_tab, tests = run_pipeline(out_dir, None)

    d = peaks[(peaks["parameter"] == "exponent") & (peaks["region"] == "frontal")]
    med_lag = d["lag_peak"].median()
    # 合成时 param(k)=pupil(k-3)，但瞳孔经 1 s 网格中心对齐后带 +1 s 偏移，
    # 故网格口径下真实峰值 = 4；允许 [3,4] 容忍插值实现差异
    ok_lead = 3 <= med_lag <= 4
    print(f"[selftest] exponent/frontal 峰值滞后中位数={med_lag}"
          f"（网格口径预期 +4，对应 3 秒瞳孔领先）-> {'PASS' if ok_lead else 'FAIL'}")

    null_d = peaks[(peaks["parameter"] == "exponent") & (peaks["region"] == "occipital")]
    med_abs = null_d["lag_peak"].abs().median()
    print(f"[selftest] 无信号对照 occipital |lag_peak| 中位数={med_abs}（预期分散、不锁定）")
    sig_frac = float((curves[(curves["parameter"] == "exponent")
                              & (curves["region"] == "occipital")]["sur_p_fdr"] < 0.05).mean())
    ok_null = sig_frac < 0.2
    print(f"[selftest] 无信号对照 FDR 显著比例={sig_frac:.3f}（预期<0.2）-> "
          f"{'PASS' if ok_null else 'FAIL'}")

    # 覆盖率规则：枕叶通道覆盖率 0.833 应被保留，3 个全 NaN 单元格被安全跳过
    # （理论 18 个 被试×条件 单元格 - 3 = 15，每单元格 2 参数 -> 30 行 peak）
    cov = pd.read_csv(out_dir / "ch5_channel_coverage.csv", encoding="utf-8-sig")
    occ_kept = cov[(cov["region"] == "occipital")
                   & (cov["coverage"] >= MIN_COVERAGE)].shape[0]
    ok_cov = (occ_kept == 4) and ("occipital" in set(peaks["region"]))
    print(f"[selftest] 覆盖率规则：4 个枕叶通道保留（覆盖率 0.833）-> "
          f"{'PASS' if ok_cov else 'FAIL'}")
    n_occ_peak = peaks[peaks["region"] == "occipital"].shape[0]
    ok_skip = (n_occ_peak == 30) and peaks["lag_peak"].notna().all()
    print(f"[selftest] NaN 填充+全 NaN 单元格跳过：occipital peak {n_occ_peak} 行"
          f"（预期 30）且无 NaN -> {'PASS' if ok_skip else 'FAIL'}")

    # 直接单元测试 build_blocks：chans 含日志中不存在的通道时应整行 NaN、不报错
    sid0 = "S04"
    mini_logs = {(sid0, v): parse_sprint_log(
        next(eeg_dir.glob(f"SPRiNT_parameters_{sid0}_video{v}_*.log")))
        for v in (1, 2, 3)}
    mini_pupil = {(sid0, v): parse_pupil_log(
        next(pupil_dir.glob(f"pupil_size_data_{sid0}_Video{v}_*.log")))
        for v in (1, 2, 3)}
    real_ch = sorted(mini_logs[(sid0, 1)]["offsets"])
    blocks = build_blocks(sid0, mini_logs, mini_pupil, real_ch + [99999])
    ok_nan = (np.isnan(blocks["negative"]["off"][-1]).all()
              and np.isfinite(blocks["negative"]["off"][:-1]).all()
              and blocks["negative"]["missing_channels"] == [99999])
    print(f"[selftest] build_blocks 缺失通道 NaN 填充 -> {'PASS' if ok_nan else 'FAIL'}")

    # 敏感性：S06（n_i=25）应被剔除，独立子目录 + 对照表
    sens_dir = out_dir / f"sensitivity_min_n{SENS_MIN_N}"
    cmp_path = sens_dir / "ch5_sensitivity_comparison.csv"
    ok_sens = cmp_path.exists()
    if ok_sens:
        cmp = pd.read_csv(cmp_path, encoding="utf-8-sig")
        n_main = int(cmp[cmp["set"] == "main"]["n_subjects"].iloc[0])
        n_sens = int(cmp[cmp["set"] == "sensitivity"]["n_subjects"].iloc[0])
        ok_sens = (n_main == 6) and (n_sens == 5)
        print(f"[selftest] 短窗敏感性：主分析 {n_main} 人 -> 剔除后 {n_sens} 人 -> "
              f"{'PASS' if ok_sens else 'FAIL'}")
    else:
        print("[selftest] 短窗敏感性：未生成对照表 -> FAIL")
    print(f"[selftest] 产物目录：{out_dir}")
    if not all([ok_canon, ok_parse, ok_txt_guard, ok_auto, ok_audit,
                ok_lead, ok_null, ok_cov, ok_skip, ok_nan, ok_sens]):
        sys.exit(1)
    print("[selftest] 全部 10 项检查 PASS")


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def _subject_level_summary(peaks: pd.DataFrame) -> pd.DataFrame:
    """被试级摘要：每人的等长窗 n_i、各参数平均峰值滞后与正偏比例。"""
    rows = []
    for sid, d0 in peaks.groupby("subject_id"):
        row = {"subject_id": sid,
               "n_points": int(d0["n_points"].min())}
        for param in ("exponent", "offset"):
            d = d0[d0["parameter"] == param]
            if len(d):
                row[f"{param}_mean_lag_peak"] = d["lag_peak"].mean()
                row[f"{param}_median_lag_peak"] = d["lag_peak"].median()
                row[f"{param}_frac_positive"] = (d["lag_peak"] > 0).mean()
                row[f"{param}_median_abs_r_peak"] = d["r_peak"].abs().median()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)


def _write_one_bundle(out_dir: Path, curves: pd.DataFrame, peaks: pd.DataFrame,
                      mi_tab: pd.DataFrame, tag: str) -> pd.DataFrame:
    """写出一组完整产物（4 CSV + 3 图），返回组级检验表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tests = group_tests(peaks, mi_tab)
    curves.to_csv(out_dir / "ch5_lag_curves.csv", index=False, encoding="utf-8-sig")
    peaks.to_csv(out_dir / "ch5_lag_peaks.csv", index=False, encoding="utf-8-sig")
    mi_tab.to_csv(out_dir / "ch5_lag_mi.csv", index=False, encoding="utf-8-sig")
    tests.to_csv(out_dir / "ch5_lag_group_tests.csv", index=False, encoding="utf-8-sig")
    try:
        make_figures(curves, peaks, mi_tab, out_dir)
    except Exception as exc:
        print(f"[warn]（{tag}）绘图阶段出错（CSV 已正常保存）：{exc}")
    return tests


def run_pipeline(out_dir: Path, only_subjects: Optional[Sequence[str]]):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    logs, pupils, cohort, chans, coverage = load_all(
        EEG_LOG_DIR, PUPIL_DIR, only_subjects)
    region_map = build_region_mapping()
    coverage.to_csv(out_dir / "ch5_channel_coverage.csv", index=False, encoding="utf-8-sig")
    write_mapping_audit(out_dir)
    print(f"[run] 队列 {len(cohort)} 人，覆盖率阈值 {MIN_COVERAGE:.0%}，"
          f"保留通道 {len(chans)} 个（覆盖率表：ch5_channel_coverage.csv）")
    # 各脑区保留通道数 + 最低覆盖率诊断
    for region in REGION_ORDER:
        sub = coverage[coverage["region"] == region]
        kept = sub[sub["channel"].isin(chans)]
        if len(kept):
            print(f"    {region:11s} 保留 {len(kept):2d} 通道，"
                  f"覆盖率 {kept['coverage'].min():.2f}–{kept['coverage'].max():.2f}")
        else:
            print(f"    {region:11s} 保留 0 通道（该脑区将无数据）")

    curve_all, peak_all, mi_all = [], [], []
    subj_n: Dict[str, int] = {}
    subj_missing: Dict[str, set] = {}
    for sid in cohort:
        try:
            blocks = build_blocks(sid, logs, pupils, chans)
            masks = {r: np.array([region_map[c] == r for c in chans]) for r in REGION_ORDER}
            c, pk, mi = analyze_subject(sid, blocks, chans, masks, rng)
            curve_all.append(c); peak_all.append(pk); mi_all.append(mi)
            n_i = min(longest_run(blocks[cd]["valid"]) for cd in CONDITIONS)
            subj_n[sid] = n_i
            miss = set().union(*[set(blocks[cd]["missing_channels"]) for cd in CONDITIONS])
            subj_missing[sid] = miss
            extra = f"，缺失通道 {len(miss)} 个" if miss else ""
            print(f"  [ok] {sid}（n_i={n_i}{extra}）", flush=True)
        except Exception as exc:
            print(f"  [skip] {sid}: {exc}", flush=True)

    if not curve_all:
        raise RuntimeError(
            f"队列 {len(cohort)} 名被试全部在分析中被跳过，无任何成功结果。"
            "请向上滚动查看每条 [skip] 原因（常见：等长窗不足、移位集合为空、"
            "日志解析失败），或先用 --subjects 指定单个被试定位问题。")
    curves = pd.concat(curve_all, ignore_index=True)
    peaks = pd.concat(peak_all, ignore_index=True)
    mi_tab = pd.concat(mi_all, ignore_index=True)
    if len(curve_all) < len(cohort):
        print(f"[warn] {len(cohort) - len(curve_all)} 名被试被跳过，"
              f"仅 {len(curve_all)} 名进入组水平分析。")

    # ---- 主分析产物（全队列）----
    tests = _write_one_bundle(out_dir, curves, peaks, mi_tab, "主分析")
    subj_summary = _subject_level_summary(peaks)
    subj_summary["missing_channel_count"] = subj_summary["subject_id"].map(
        lambda s: len(subj_missing.get(s, set())))
    subj_summary.to_csv(out_dir / "ch5_lag_subject_summary.csv",
                        index=False, encoding="utf-8-sig")
    print(f"[out] 主分析 4 CSV + 3 图 + 覆盖率表 + 被试摘要已写入 {out_dir}")

    # ---- 敏感性分析：剔除短窗被试（n_i < SENS_MIN_N）后重算组水平 ----
    short = sorted(s for s, n in subj_n.items() if n < SENS_MIN_N)
    if short:
        sens_dir = out_dir / f"sensitivity_min_n{SENS_MIN_N}"
        keep = [s for s in peaks["subject_id"].unique() if s not in short]
        c2 = curves[curves["subject_id"].isin(keep)]
        p2 = peaks[peaks["subject_id"].isin(keep)]
        m2 = mi_tab[mi_tab["subject_id"].isin(keep)]
        print(f"[sens] 短窗被试（n_i<{SENS_MIN_N}）{len(short)} 名：{short}；"
              f"剩余 {len(keep)} 名重算组水平结果 -> {sens_dir.name}/")
        tests_sens = _write_one_bundle(sens_dir, c2, p2, m2, "敏感性")
        # 主分析 vs 敏感性 的被试级对照
        cmp_rows = []
        for param in ("exponent", "offset"):
            for tag, d0 in (("main", peaks), ("sensitivity", p2)):
                d = d0[d0["parameter"] == param].groupby("subject_id")["lag_peak"].mean()
                if len(d) == 0:
                    continue
                try:
                    _, pval = stats.wilcoxon(d)
                except ValueError:
                    pval = np.nan
                cmp_rows.append({"parameter": param, "set": tag,
                                 "n_subjects": len(d),
                                 "subject_mean_lag_median": d.median(),
                                 "frac_subjects_positive": (d > 0).mean(),
                                 "wilcoxon_p": pval})
        pd.DataFrame(cmp_rows).to_csv(
            sens_dir / "ch5_sensitivity_comparison.csv", index=False, encoding="utf-8-sig")
        print(f"[sens] 对照表：{sens_dir / 'ch5_sensitivity_comparison.csv'}")
    else:
        print(f"[sens] 所有被试 n_i ≥ {SENS_MIN_N}，无需短窗剔除敏感性分析。")

    print(f"[out] 全部完成，耗时 {time.time()-t0:.1f}s")
    return curves, peaks, mi_tab, tests


def main() -> None:
    global MAX_LAG, N_SUR_R, N_SUR_MI, REGION_TXT, EEG_LOG_DIR, PUPIL_DIR
    global MIN_COVERAGE, SENS_MIN_N, REGION_SOURCE
    ap = argparse.ArgumentParser(description="第五章 分析 B：脑-瞳时滞耦合")
    ap.add_argument("--eeg-log-dir", type=Path, default=EEG_LOG_DIR)
    ap.add_argument("--pupil-dir", type=Path, default=PUPIL_DIR)
    ap.add_argument("--region-txt", type=Path, default=REGION_TXT)
    ap.add_argument("--region-source", choices=["canonical", "txt", "auto"],
                    default=REGION_SOURCE,
                    help="脑区映射来源：canonical=内置权威清单（默认，与小论文一致）；"
                         "txt=强制区域文件（六区不全报错）；auto=文件与权威清单一致才用否则回退")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--subjects", nargs="*", default=None, help="只跑指定被试编号")
    ap.add_argument("--max-lag", type=int, default=MAX_LAG)
    ap.add_argument("--n-sur-r", type=int, default=N_SUR_R)
    ap.add_argument("--n-sur-mi", type=int, default=N_SUR_MI)
    ap.add_argument("--min-coverage", type=float, default=MIN_COVERAGE,
                    help="通道覆盖率阈值（默认 0.80）；设为 1.0 等价于旧的严格交集")
    ap.add_argument("--sens-min-n", type=int, default=SENS_MIN_N,
                    help="敏感性分析的等长窗下限，n_i 小于该值的被试在 sensitivity 子目录中剔除")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--diagnose", action="store_true",
                    help="只做通道级诊断（不跑耦合分析），输出 ch5_diagnose_channels.csv")
    ap.add_argument("--figures-only", action="store_true",
                    help="不重算，直接从 --out 目录已有的三张 ch5_lag_*.csv 重新生成 B1/B2/B3 图")
    args = ap.parse_args()

    MAX_LAG = args.max_lag
    N_SUR_R = args.n_sur_r
    N_SUR_MI = args.n_sur_mi
    REGION_TXT = args.region_txt
    EEG_LOG_DIR = args.eeg_log_dir
    PUPIL_DIR = args.pupil_dir
    MIN_COVERAGE = args.min_coverage
    SENS_MIN_N = args.sens_min_n
    REGION_SOURCE = args.region_source

    if args.selftest:
        selftest()
    elif args.diagnose:
        diagnose(EEG_LOG_DIR, PUPIL_DIR, args.out)
    elif args.figures_only:
        args.out.mkdir(parents=True, exist_ok=True)
        curves = pd.read_csv(args.out / "ch5_lag_curves.csv", encoding="utf-8-sig")
        peaks = pd.read_csv(args.out / "ch5_lag_peaks.csv", encoding="utf-8-sig")
        mi_tab = pd.read_csv(args.out / "ch5_lag_mi.csv", encoding="utf-8-sig")
        print(f"[figures-only] 读取已有 CSV：curves {len(curves)} 行、"
              f"peaks {len(peaks)} 行、mi {len(mi_tab)} 行")
        make_figures(curves, peaks, mi_tab, args.out)
        print(f"[out] B1/B2/B3 三张图已重新生成于 {args.out}")
    else:
        run_pipeline(args.out, args.subjects)


if __name__ == "__main__":
    main()
