import os
import sys
import itertools
import math
import logging
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, ttest_rel


# 路径设置
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_CSV = os.path.join(PROJECT_ROOT, 'fooof', 'fooof_batch_results_cleaned.csv')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'region_violin_4')
STATS_CSV = os.path.join(PROJECT_ROOT, 'results', 'region_video_param_stats.csv')
LOG_FILE = os.path.join(PROJECT_ROOT, 'eeg_tongjijianyan', 'fooof_statistical_analysis_3.log')


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(STATS_CSV), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, 'eeg_tongjijianyan'), exist_ok=True)


def benjamini_hochberg(pvals: List[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Benjamini-Hochberg FDR校正，返回调整后p值和显著标记。"""
    m = len(pvals)
    if m == 0:
        return [], []
    # 排序
    sorted_idx = np.argsort(pvals)
    sorted_p = np.array(pvals)[sorted_idx]
    # 计算q值 (p * m / rank)
    ranks = np.arange(1, m + 1)
    q = sorted_p * m / ranks
    # 保证单调非降
    q_monotonic = np.minimum.accumulate(q[::-1])[::-1]
    # 还原顺序
    p_adj = np.empty_like(sorted_p)
    p_adj[sorted_idx] = q_monotonic
    p_adj = p_adj.tolist()
    # 显著性判断：p_i <= alpha * (rank_i / m)
    thresholds = alpha * ranks / m
    significant_sorted = sorted_p <= thresholds
    significant = np.empty_like(significant_sorted)
    significant[sorted_idx] = significant_sorted
    return p_adj, significant.tolist()


def load_mapping():
    """加载脑区电极映射（使用用户提供的固定脑区电极列表）。
    返回一个函数 get_region_electrodes(region, side='all')，用于根据脑区名获取电极编号列表。
    """
    # 用户提供的六大脑区电极列表（合并子区域），按GSN HydroCel 129布局编号（1-128有效）
    mapping: Dict[str, List[int]] = {
        # 前额叶: 中央 + 左 + 右
        'prefrontal': [
            1, 8, 14, 15, 21, 25,
            22, 26, 32, 33, 38, 39, 43, 44, 49,
            2, 9, 113, 114, 115, 120, 121, 122
        ],
        # 额叶: 中央 + 左 + 右
        'frontal': [
            6, 11, 16,
            18, 23, 27, 34, 40,
            3, 10, 116, 123
        ],
        # 中央区: 中线 + 左 + 右
        'central': [
            7, 31, 55, 80, 106,
            12, 13, 19, 20, 24, 28, 29, 30, 35, 36, 37,
            4, 5, 104, 105, 110, 111, 112, 117, 118, 124
        ],
        # 顶叶: 中央 + 左 + 右
        'parietal': [
            62, 72,
            41, 42, 46, 47, 51, 52, 53, 54, 59, 60, 61,
            84, 85, 86, 87, 91, 92, 93, 97, 98, 102, 103
        ],
        # 颞叶: 左 + 右
        'temporal': [
            45, 50, 56, 57, 58, 63, 64, 65, 68, 69,
            94, 95, 96, 99, 100, 101, 107, 108, 109
        ],
        # 枕叶: 中央 + 左 + 右
        'occipital': [
            70, 71, 75, 76, 77, 78, 79, 81, 82, 83,
            66, 67, 88, 89,
            90
        ],
    }

    # 与外部模块一致的函数签名；side参数保留但不区分侧别，统一返回合并列表
    def get_region_electrodes(region: str, side: str = 'all') -> List[int]:
        key = region.lower().strip()
        if key not in mapping:
            raise KeyError(f'未知脑区: {region}')
        # 去重、排序，并确保编号范围有效
        return sorted({n for n in mapping[key] if 1 <= n <= 128})

    return get_region_electrodes


def region_channel_columns(region_electrodes: List[int], param: str) -> List[str]:
    """根据电极编号和参数名称构造列名列表，兼容大小写。"""
    p_low = param.lower()
    p_up = param.upper()
    cols: List[str] = []
    for num in region_electrodes:
        if 1 <= num <= 128:
            cols.append(f'ch{num}_{p_low}')
            cols.append(f'ch{num}_{p_up}')
    return cols


def aggregate_row_region_value(row: pd.Series, cols: List[str]) -> float:
    """对单行指定列聚合为中位数（稳健），忽略缺失和非数值。"""
    vals = []
    for c in cols:
        if c in row.index:
            v = row[c]
            try:
                if pd.notna(v):
                    vals.append(float(v))
            except Exception:
                continue
    if len(vals) == 0:
        return np.nan
    return float(np.median(vals))


def build_region_aggregates(df: pd.DataFrame, regions: List[str], params: List[str], get_electrodes_fn) -> pd.DataFrame:
    """为每行构建各脑区各参数的聚合值（中位数）。"""
    out = df.copy()
    for region in regions:
        electrodes = get_electrodes_fn(region, 'all')
        for param in params:
            cols = region_channel_columns(electrodes, param)
            agg_col = f'{region}_{param}'
            out[agg_col] = df.apply(lambda r: aggregate_row_region_value(r, cols), axis=1)
    return out


def paired_stat(a: np.ndarray, b: np.ndarray) -> Tuple[str, float, float, int]:
    """做配对统计检验：优先Wilcoxon，失败时退回配对t检验。返回(test_name, stat, p, n)。"""
    # 保留有效配对
    mask = np.isfinite(a) & np.isfinite(b)
    a_valid = a[mask]
    b_valid = b[mask]
    n = int(len(a_valid))
    if n < 5:
        return ('insufficient', np.nan, np.nan, n)
    # 差分
    diffs = a_valid - b_valid
    # 如果全为零，无法检验
    if np.allclose(diffs, 0):
        return ('all_zero', 0.0, 1.0, n)
    # 尝试Wilcoxon
    try:
        stat, p = wilcoxon(a_valid, b_valid, zero_method='wilcox', correction=False, alternative='two-sided', mode='auto')
        return ('wilcoxon', float(stat), float(p), n)
    except Exception:
        # 退回配对t检验
        stat, p = ttest_rel(a_valid, b_valid, nan_policy='omit')
        return ('ttest_rel', float(stat), float(p), n)


def _subject_video_column_names(df: pd.DataFrame) -> Tuple[str, str]:
    """智能检测subject和video列名（兼容subject/subject_id、video/Video）。"""
    subj_candidates = ['subject_id', 'subject', 'Subj', 'subj']
    video_candidates = ['video', 'Video', 'stimulus', 'condition']
    subj_col = None
    video_col = None
    for c in subj_candidates:
        if c in df.columns:
            subj_col = c
            break
    for c in video_candidates:
        if c in df.columns:
            video_col = c
            break
    if subj_col is None or video_col is None:
        raise RuntimeError('数据中缺少subject或video字段，请检查CSV列名。')
    return subj_col, video_col


def build_video_subject_values(df_agg: pd.DataFrame, value_col: str, subj_col: str, video_col: str) -> Dict[str, pd.Series]:
    """按视频汇总为每被试一个值（对同一subject同一视频多行取中位数）。"""
    sub_df = df_agg[[subj_col, video_col, value_col]].dropna(subset=[value_col])
    vid_map: Dict[str, pd.Series] = {}
    for v, g in sub_df.groupby(video_col):
        # 每个(subject, video)取中位数，得到一个值
        s = g.groupby(subj_col)[value_col].median()
        vid_map[str(v)] = s
    return vid_map


def get_paired_arrays(df_agg: pd.DataFrame, value_col: str, v1: str, v2: str, subj_col: str, video_col: str) -> Tuple[np.ndarray, np.ndarray, int]:
    """返回按被试配对的两组数组及配对数量。"""
    vid_map = build_video_subject_values(df_agg, value_col, subj_col, video_col)
    s1 = vid_map.get(str(v1), pd.Series(dtype=float))
    s2 = vid_map.get(str(v2), pd.Series(dtype=float))
    common = s1.index.intersection(s2.index)
    a = s1.loc[common].values.astype(float)
    b = s2.loc[common].values.astype(float)
    return a, b, int(len(common))


def run_video_tests_for_region(df_agg: pd.DataFrame, regions: List[str], params: List[str]) -> pd.DataFrame:
    """固定脑区，比较同一脑区内不同视频的参数差异；全局FDR校正。"""
    subj_col, video_col = _subject_video_column_names(df_agg)
    videos = list(pd.unique(df_agg[video_col].dropna()))
    records = []
    for region in regions:
        for param in params:
            col = f'{region}_{param}'
            for v1, v2 in itertools.combinations(videos, 2):
                a, b, n_subjects = get_paired_arrays(df_agg, col, v1, v2, subj_col, video_col)
                test_name, stat, p, n = paired_stat(a, b)
                # n返回的是有效配对数，与n_subjects一致
                records.append({
                    'region': region,
                    'param': param,
                    'video_a': str(v1),
                    'video_b': str(v2),
                    'test': test_name,
                    'stat': stat,
                    'p_raw': p,
                    'n_pairs': n
                })

    res_df = pd.DataFrame.from_records(records)
    if len(res_df) == 0:
        return res_df
    # FDR校正（对所有检验一并校正）
    pvals = res_df['p_raw'].fillna(1.0).tolist()
    p_adj, sig = benjamini_hochberg(pvals, alpha=0.05)
    res_df['p_fdr'] = p_adj
    res_df['significant'] = sig
    # 原始p值显著性（未校正），用于判断是否绘制小提琴图
    res_df['significant_raw'] = res_df['p_raw'] < 0.05
    return res_df


def plot_scatter_three_groups(group_values: List[np.ndarray], group_labels: List[str], title: str, outfile: str):
    plt.figure(figsize=(6, 4))
    ax = plt.gca()
    colors = ['#4C78A8', '#F58518', '#54A24B']

    x_centers = np.linspace(1.0, 1.0 + 0.35 * (len(group_labels) - 1), len(group_labels))
    for i, vals in enumerate(group_values):
        x_center = x_centers[i]
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        jitter = np.random.uniform(-0.04, 0.04, size=len(vals))
        xs = x_center + jitter
        ax.scatter(xs, vals, s=28, alpha=0.85, color=colors[i], edgecolors='none')
        mean_val = float(np.mean(vals)) if len(vals) > 0 else float('nan')
        if math.isfinite(mean_val):
            ax.hlines(mean_val, x_center - 0.15, x_center + 0.15, colors=colors[i], linewidth=2)

    ax.set_xticks(x_centers)
    ax.set_xticklabels(group_labels, fontsize=16)
    ax.set_xlabel('Video', fontsize=18)
    ax.set_ylabel('Value', fontsize=18)

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.grid(True, axis='y', alpha=0.15)
    ax.tick_params(axis='both', labelsize=16)

    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close()


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """计算配对Cohen's d（differences的均值/标准差）。"""
    mask = np.isfinite(a) & np.isfinite(b)
    diffs = (a[mask] - b[mask]).astype(float)
    if len(diffs) < 2:
        return float('nan')
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        return 0.0
    return float(np.mean(diffs) / sd)


def write_video_report(stats_df: pd.DataFrame, df_agg: pd.DataFrame, regions: List[str], params: List[str]):
    """将固定脑区、跨视频的统计结果写入日志，显著性用***标记。"""
    logger = logging.getLogger('region_video_stats')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8')
    formatter = logging.Formatter('%(asctime)s - INFO - %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    subj_col, video_col = _subject_video_column_names(df_agg)

    def mean_sd(arr: np.ndarray) -> Tuple[float, float, int]:
        if len(arr) == 0:
            return float('nan'), float('nan'), 0
        return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0), int(len(arr))

    for param in params:
        header = f'=== {param.upper()}参数统计检验（固定脑区、视频对比） ==='
        logger.info(header)
        for region in regions:
            sub = stats_df[(stats_df['param'] == param) & (stats_df['region'] == region)]
            if len(sub) == 0:
                continue
            logger.info(f'-- 脑区：{region} --')
            for _, row in sub.iterrows():
                v1 = str(row['video_a'])
                v2 = str(row['video_b'])
                col = f'{region}_{param}'
                a, b, n_subjects = get_paired_arrays(df_agg, col, v1, v2, subj_col, video_col)

                logger.info(f'视频 {v1} vs {v2}:')
                m1, s1, n1 = mean_sd(a)
                m2, s2, n2 = mean_sd(b)
                logger.info(f'{v1}: Mean={m1:.4f}, SD={s1:.4f}, n={n1}')
                logger.info(f'{v2}: Mean={m2:.4f}, SD={s2:.4f}, n={n2}')

                test_name = str(row['test'])
                if test_name == 'wilcoxon':
                    logger.info('Wilcoxon signed-rank test results:')
                elif test_name == 'ttest_rel':
                    logger.info('Paired t-test results:')
                elif test_name == 'insufficient':
                    logger.info('Insufficient pairs for test:')
                elif test_name == 'all_zero':
                    logger.info('All-zero differences; test not applicable:')
                else:
                    logger.info(f'{test_name} results:')

                stat = row['stat']
                if isinstance(stat, (int, float)) and math.isfinite(stat):
                    logger.info(f'Test statistic: {stat:.4f}')
                else:
                    logger.info('Test statistic: NA')

                p_fdr = row['p_fdr']
                if not (isinstance(p_fdr, (int, float)) and math.isfinite(p_fdr)):
                    p_fdr = 1.0
                stars = '***' if p_fdr < 0.05 else ''
                logger.info(f'p-value: {p_fdr:.6f} {stars}')

                d = cohens_d_paired(a, b)
                if isinstance(d, float) and math.isfinite(d):
                    logger.info(f"Effect size (Cohen's d): {d:.4f}")
                else:
                    logger.info(f"Effect size (Cohen's d): NA")


def main():
    ensure_dirs()
    get_electrodes_fn = load_mapping()
    regions = ['prefrontal', 'frontal', 'central', 'parietal', 'temporal', 'occipital']
    params = ['offset', 'exponent', 'bw', 'pw', 'cf']

    # 读取数据
    df = pd.read_csv(DATA_CSV)
    # 构建聚合数据（中位数聚合每脑区的通道）
    df_agg = build_region_aggregates(df, regions, params, get_electrodes_fn)

    # 固定脑区、跨视频统计检验并FDR校正
    stats_df = run_video_tests_for_region(df_agg, regions, params)
    # 保存统计结果CSV
    stats_df.to_csv(STATS_CSV, index=False)
    # 写入结构化日志报告
    write_video_report(stats_df, df_agg, regions, params)

    # 小提琴图：仅对offset/exponent，且任意视频对显著则绘制该脑区三个视频的分布
    if len(stats_df) > 0:
        subj_col, video_col = _subject_video_column_names(df_agg)
        videos = list(pd.unique(df_agg[video_col].dropna()))
        for region in regions:
            for param in ['offset', 'exponent']:
                sub = stats_df[(stats_df['region'] == region) & (stats_df['param'] == param)]
                if len(sub) == 0:
                    continue
                if not any(sub['significant_raw']):
                    continue  # 仅当raw p<0.05存在显著时绘图
                # 构造三个视频的值
                col = f'{region}_{param}'
                vid_map = build_video_subject_values(df_agg, col, subj_col, video_col)
                group_values = []
                group_labels = []
                for v in videos:
                    s = vid_map.get(str(v), pd.Series(dtype=float))
                    group_values.append(s.values.astype(float))
                    group_labels.append(str(v))
                title = f'{param.upper()} - {region} (any pair significant: raw p<0.05)'
                outfile = os.path.join(RESULTS_DIR, f'{param}_{region}_videos_violin.png')
                plot_scatter_three_groups(group_values, group_labels, title, outfile)

    print(f'统计结果CSV已保存: {STATS_CSV}')
    print(f'统计日志已保存: {LOG_FILE}')
    print(f'小提琴图已保存目录: {RESULTS_DIR}')
    print('完成。')


if __name__ == '__main__':
    main()
