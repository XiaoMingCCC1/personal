# -*- coding: utf-8 -*-
"""
第五章 分析 A：脑-瞳耦合的年龄发育轨迹（线性混合效应模型）
================================================================

对接 mi_robustness_analysis.py 的 native_equal 结果，不重复计算 MI。

输入（默认路径与稳健性流水线一致，可用命令行参数覆盖）：
  1. results_dir/coupling_values.csv
       列：analysis_id, subject_id, condition, region, parameter,
           metric(mutual_information / mi_excess), value, ..., status(ok)
  2. 人口学数据，按以下优先级查找：
       a. --metadata 指定的 subject_metadata_ch5.csv（列：subject_id,age,sex）
          （不存在时可用 --make-template 从 cohort_manifest 生成模板）
       b. results_dir/cohort_manifest.csv 中已有的 age/sex（来自 MIPDB_PublicFile.csv）
       c. --public-file 指定的 MIPDB_PublicFile.csv（列：ID,Age,Sex）
  3. results_dir/paired_inputs.npz（模型 1 的非周期参数均值，键 off|sid|cond 等）
       若缺失则退回直接解析 SPRiNT 日志（--eeg-log-dir）。

三个模型（年龄均先中心化，sex/condition/region 为分类变量，被试为随机截距）：
  模型 1（验证性）：exponent / offset ~ age_c + age_c^2 + sex + condition
                    —— 自动按 被试×条件 去重，消除脑区/指标行造成的伪重复
  模型 2（主分析）：mi_excess（及 mutual_information）~ age_c + age_c^2
                    + sex + condition + region
  模型 3（交互）  ：mi_excess ~ age_c*condition + age_c*region + sex
                    —— 交互项自动做 BH-FDR 多重比较校正并单独出表

sex 列兼容写法（自动归一为 male/female，无法识别则该被试记 unknown）：
  男/男性/男生、女/女性/女生、M/F、male/female、man/woman、boy/girl、
  1（男）/0 或 2（女），全角数字/字母、首尾空格、浮点 1.0/2.0 均可；
  若有效性别水平不足 2 个，模型自动省略 C(sex) 并在摘要中注明。

输出（out 目录）：
  ch5_age_model_data.csv            建模长表
  ch5_mixed_models_summary.txt      全部模型摘要（含去重/省略说明、FDR、敏感性）
  ch5_mixed_model_coefficients.csv  全部固定效应系数（含 95% CI）
  ch5_interaction_fdr.csv           模型 3 交互项 BH-FDR 校正表
  ch5_sensitivity_outlier.csv       模型 1 离群被试（|z|>2.5）剔除敏感性检验
  ch5_sex_audit.csv                 sex 原始值→归一值审计表
  fig_A1/A2/A3 *.png                三张图

用法：
  python ch5_analysis_A_age_trajectory.py --make-template     # 生成元数据模板
  python ch5_analysis_A_age_trajectory.py                     # 正式运行
  python ch5_analysis_A_age_trajectory.py --selftest          # 合成数据自检
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# 默认路径（与 mi_robustness_analysis.py 保持一致）
# --------------------------------------------------------------------------------------
DEFAULT_RESULTS_DIR = Path(r"f:\eye_eeg\ouhe\results_mi")
DEFAULT_METADATA = Path(r"f:\eye_eeg\subject_metadata_ch5.csv")
DEFAULT_PUBLIC_FILE = Path(r"f:\eye_eeg\MIPDB_PublicFile.csv")
DEFAULT_EEG_LOG_DIR = Path(r"F:\eye_eeg_1\jiequ\jiequ_eeg_ave")
DEFAULT_OUT_DIR = Path(r"f:\eye_eeg\ouhe\results_ch5")

CONDITIONS = ["negative", "neutral", "positive"]
REGION_ORDER = ["prefrontal", "frontal", "central", "parietal", "temporal", "occipital"]
MAIN_SETTING = "native_equal"
RNG_SEED = 20261027


# --------------------------------------------------------------------------------------
# 中文字体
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


# --------------------------------------------------------------------------------------
# 数据读取
# --------------------------------------------------------------------------------------
def load_coupling_table(results_dir: Path) -> pd.DataFrame:
    """native_equal 设置下的被试×条件×脑区×参数×指标长表。"""
    path = results_dir / "coupling_values.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到耦合结果表：{path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    need = {"analysis_id", "subject_id", "condition", "region", "parameter", "metric", "value"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"coupling_values.csv 缺少列：{missing}")
    # 诊断：打印原始表的指标×状态分布，便于发现某指标被整体过滤的情况
    try:
        print("[diag] 原始 coupling_values.csv 指标计数：")
        print(df.groupby(["metric", "status"], observed=False).size()
              .to_string().replace("\n", "\n       "))
    except Exception:
        pass
    df = df[(df["analysis_id"] == MAIN_SETTING)
            & (df["metric"].isin(["mutual_information", "mi_excess"]))
            & (df["status"].astype(str).str.lower() == "ok")
            & np.isfinite(df["value"])].copy()
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["condition"] = pd.Categorical(df["condition"], categories=CONDITIONS, ordered=True)
    df["region"] = pd.Categorical(df["region"], categories=REGION_ORDER, ordered=True)
    df["parameter"] = df["parameter"].astype(str)
    return df


def _norm_sex(series: pd.Series) -> pd.Series:
    """把多种性别写法统一为 male/female；无法识别置 NaN。

    兼容：男/男性/男生、女/女性/女生、M/F、male/female/man/woman/boy/girl、
    1=男 / 0 或 2=女、全角数字与字母、大小写与首尾空格、浮点 1.0/2.0。
    """
    import unicodedata

    male_tokens = {"1", "m", "male", "man", "boy", "masc", "masculine",
                   "男", "男性", "男生", "先生"}
    female_tokens = {"0", "2", "f", "female", "woman", "girl", "fem",
                     "feminine", "女", "女性", "女生", "女士"}

    def one(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            # 数值型（含 1.0 / 2.0）：先折成整数字符串
            try:
                s = str(int(v))
            except (ValueError, OverflowError):
                s = str(v).strip().lower()
        else:
            # NFKD 把全角数字/字母折成半角，再去首尾空格、转小写
            s = unicodedata.normalize("NFKD", str(v)).strip().lower()
            if s.endswith(".0") and s[:-2].isdigit():
                s = s[:-2]
        if s in male_tokens:
            return "male"
        if s in female_tokens:
            return "female"
        return np.nan

    return series.map(one)


def load_demographics(results_dir: Path, metadata: Path, public_file: Path
                      ) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    """返回 (demographics[subject_id,age,sex], 来源说明, sex审计表)。

    审计表列：subject_id, sex_raw（原始填写值）, sex_parsed（归一 male/female/NaN）。
    """
    # 优先级 a：显式元数据表
    if metadata.exists():
        d = pd.read_csv(metadata, encoding="utf-8-sig")
        col = {c.lower(): c for c in d.columns}
        if "subject_id" not in col or "age" not in col:
            raise ValueError(f"{metadata} 必须至少包含 subject_id, age 列（sex 可选）")
        raw_sex = d[col["sex"]] if "sex" in col else pd.Series([np.nan] * len(d))
        parsed_sex = (_norm_sex(raw_sex) if "sex" in col
                      else pd.Series([np.nan] * len(d)))
        audit = pd.DataFrame({
            "subject_id": d[col["subject_id"]].astype(str).str.strip(),
            "sex_raw": raw_sex.astype(str).values,
            "sex_parsed": parsed_sex.astype(object).values,
        })
        out = pd.DataFrame({
            "subject_id": d[col["subject_id"]].astype(str).str.strip(),
            "age": pd.to_numeric(d[col["age"]], errors="coerce"),
            "sex": parsed_sex,
        })
        return out.dropna(subset=["age"]), f"外部元数据表 {metadata.name}", audit

    # 优先级 b：cohort_manifest（取任一设置行即可，age/sex 是被试级属性）
    man_path = results_dir / "cohort_manifest.csv"
    if man_path.exists():
        m = pd.read_csv(man_path, encoding="utf-8-sig")
        if {"subject_id", "age"}.issubset(m.columns):
            raw_sex = m["sex"] if "sex" in m.columns else pd.Series([np.nan] * len(m))
            parsed_sex = _norm_sex(raw_sex)
            audit = pd.DataFrame({
                "subject_id": m["subject_id"].astype(str).str.strip(),
                "sex_raw": raw_sex.astype(str).values,
                "sex_parsed": parsed_sex.astype(object).values,
            }).drop_duplicates("subject_id")
            out = pd.DataFrame({
                "subject_id": m["subject_id"].astype(str).str.strip(),
                "age": pd.to_numeric(m["age"], errors="coerce"),
                "sex": parsed_sex,
            }).dropna(subset=["age"]).drop_duplicates("subject_id")
            if len(out):
                return out, "cohort_manifest.csv（age/sex 源自 MIPDB_PublicFile）", audit

    # 优先级 c：MIPDB 公开人口学文件
    if public_file.exists():
        d = pd.read_csv(public_file, encoding="utf-8-sig")
        if "ID" in d.columns and "Age" in d.columns:
            raw_sex = d["Sex"] if "Sex" in d.columns else pd.Series([np.nan] * len(d))
            parsed_sex = _norm_sex(raw_sex)
            audit = pd.DataFrame({
                "subject_id": d["ID"].astype(str).str.strip(),
                "sex_raw": raw_sex.astype(str).values,
                "sex_parsed": parsed_sex.astype(object).values,
            })
            out = pd.DataFrame({
                "subject_id": d["ID"].astype(str).str.strip(),
                "age": pd.to_numeric(d["Age"], errors="coerce"),
                "sex": parsed_sex,
            })
            return out.dropna(subset=["age"]), f"MIPDB 公开文件 {public_file.name}", audit

    raise FileNotFoundError(
        "未找到任何人口学数据。请先运行 --make-template 生成 subject_metadata_ch5.csv，"
        "填写 age（必填）与 sex（兼容 男/女、male/female、M/F、1/2，可留空）后再运行。")


def make_metadata_template(results_dir: Path, metadata: Path, force: bool = False) -> None:
    # 防误覆盖：模板已存在且已填入 age 时，默认拒绝重写，避免冲掉手工录入
    if metadata.exists() and not force:
        try:
            old = pd.read_csv(metadata, encoding="utf-8-sig")
            if "age" in old.columns and pd.to_numeric(old["age"], errors="coerce").notna().any():
                n_filled = int(pd.to_numeric(old["age"], errors="coerce").notna().sum())
                raise SystemExit(
                    f"[template] {metadata} 已存在且有 {n_filled} 名被试填了 age，"
                    "为避免覆盖你的录入，本次不重写。\n"
                    "           填好后请直接运行（不带 --make-template）：\n"
                    "           python thesis_ch5/ch5_analysis_A_age_trajectory.py\n"
                    "           若确实要重新生成空白模板，请加 --force。")
        except SystemExit:
            raise
        except Exception:
            pass
    coupling = load_coupling_table(results_dir)
    sids = sorted(coupling["subject_id"].unique())
    # 若 manifest 已带 age/sex 则预填，节省手工录入
    pre = {}
    man_path = results_dir / "cohort_manifest.csv"
    if man_path.exists():
        m = pd.read_csv(man_path, encoding="utf-8-sig")
        if {"subject_id", "age"}.issubset(m.columns):
            for _, r in m.drop_duplicates("subject_id").iterrows():
                pre[str(r["subject_id"]).strip()] = (
                    r.get("age", np.nan),
                    r.get("sex", np.nan))
    rows = []
    for sid in sids:
        age, sex = pre.get(sid, (np.nan, np.nan))
        rows.append({"subject_id": sid, "age": "" if pd.isna(age) else age,
                     "sex": "" if pd.isna(sex) else sex})
    pd.DataFrame(rows, columns=["subject_id", "age", "sex"]).to_csv(
        metadata, index=False, encoding="utf-8-sig")
    print(f"[template] 已写出 {len(rows)} 名被试的元数据模板：{metadata}")
    print("[template] 请填写 age（岁，数值）与 sex 后重新运行（不带 --make-template）。")
    print("[template] sex 兼容：男/女、男性/女性、男生/女生、male/female、M/F、1=男/2=女，可留空。")


# --------------------------------------------------------------------------------------
# 模型 1 数据：非周期参数自身的被试×条件均值
# --------------------------------------------------------------------------------------
def load_parameter_means(results_dir: Path, eeg_log_dir: Path) -> pd.DataFrame:
    """优先从 paired_inputs.npz 取 native_equal 等长窗内的参数均值。"""
    npz_path = results_dir / "paired_inputs.npz"
    rows = []
    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        tags = sorted({k.split("|", 1)[1] for k in z.files if k.startswith("off|")})
        for tag in tags:
            sid, cond = tag.split("|", 1)
            off = np.asarray(z[f"off|{tag}"], dtype=float)
            exp = np.asarray(z[f"exp|{tag}"], dtype=float)
            rows.append({"subject_id": sid, "condition": cond,
                         "offset": float(np.nanmean(off)),
                         "exponent": float(np.nanmean(exp))})
        return pd.DataFrame(rows)

    # 退回：直接解析 SPRiNT 日志（全有效时间点均值，与等长窗口径略有差异，会打印提示）
    print("[warn] 未找到 paired_inputs.npz，改用 SPRiNT 日志全时段参数均值"
          "（与 native_equal 等长窗口径不同，结果仅供参考）")
    import re
    block_re = re.compile(r"=== 通道 (\d+) 参数提取开始 ===")
    tp_re = re.compile(
        r"时间点\s*(\d+):\s*\n\s*-\s*偏移\(offset\):\s*([-+]?\d*\.?\d+)"
        r"\s*\n\s*-\s*指数\(exponent\):\s*([-+]?\d*\.?\d+)")
    name_re = re.compile(r"video(\d+)", re.I)
    cond_of = {1: "negative", 2: "neutral", 3: "positive"}
    for p in sorted(eeg_log_dir.glob("SPRiNT_parameters_*.log")):
        text = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^文件:\s*(.+?)\s*$", text, re.M)
        if not m:
            continue
        sid = m.group(1).split("_")[0].strip()
        vids = {int(v) for v in name_re.findall(m.group(1).lower())}
        if len(vids) != 1:
            continue
        cond = cond_of[next(iter(vids))]
        offs, exps = [], []
        positions = [(int(mm.group(1)), mm.end()) for mm in block_re.finditer(text)]
        for i, (_, start) in enumerate(positions):
            end = positions[i + 1][1] if i + 1 < len(positions) else len(text)
            block = text[start:end]
            cut = block.find("峰值 k:")
            if cut > 0:
                block = block[:cut]
            trips = tp_re.findall(block)
            if trips:
                offs += [float(t[1]) for t in trips]
                exps += [float(t[2]) for t in trips]
        if offs:
            rows.append({"subject_id": sid, "condition": cond,
                         "offset": float(np.mean(offs)),
                         "exponent": float(np.mean(exps))})
    if not rows:
        raise FileNotFoundError(f"无法从 {eeg_log_dir} 解析 SPRiNT 日志")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 混合效应建模
# --------------------------------------------------------------------------------------
def fit_mixedlm(df: pd.DataFrame, formula: str, label: str, sink) -> dict | None:
    import statsmodels.formula.api as smf
    sink.write(f"\n{'=' * 78}\n{label}\n公式：{formula}\n样本量：{len(df)} 行，"
               f"{df['subject_id'].nunique()} 名被试\n{'=' * 78}\n")
    try:
        md = smf.mixedlm(formula, data=df, groups=df["subject_id"])
        try:
            fit = md.fit(reml=True, method="lbfgs", maxiter=2000, disp=False)
        except Exception:
            fit = md.fit(reml=True, method="nm", maxiter=4000, disp=False)
        sink.write(str(fit.summary()))
        sink.write("\n\n固定效应系数表（含 95% CI）\n")
        ci = fit.conf_int(alpha=0.05)
        tbl = pd.DataFrame({
            "coef": fit.params, "se": fit.bse, "z": fit.params / fit.bse,
            "p": fit.pvalues, "ci_low": ci[0], "ci_high": ci[1]})
        sink.write(tbl.round(6).to_string() + "\n")
        return {"fit": fit, "table": tbl}
    except Exception as exc:
        sink.write(f"[ERROR] 模型拟合失败：{exc}\n")
        print(f"[warn] {label} 拟合失败：{exc}")
        return None


def _sex_term(df: pd.DataFrame) -> str:
    """有效性别水平≥2 时返回 ' + C(sex)'，否则返回空串（模型自动省略性别项）。"""
    valid = set(df["sex"].dropna().unique()) - {"unknown", ""}
    return " + C(sex)" if len(valid) >= 2 else ""


def run_models(model_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "ch5_mixed_models_summary.txt"
    coef_rows = []
    with summary_path.open("w", encoding="utf-8") as sink:
        sink.write("第五章 分析 A：混合效应模型结果汇总\n"
                   "注：年龄已中心化（age_c = age - 样本均值），年龄效应为探索性结论，\n"
                   "请结合效应量与 95% CI 解读，不以单一 p 值作为判断依据。\n")

        # ---- 模型 1：非周期参数自身的年龄效应（验证性，复现文献）----
        # 参数均值是“被试×条件”级属性，不含脑区/指标维度；长表中被脑区×参数行重复，
        # 必须先按 被试×条件 去重，否则 1368 行会构成伪重复（虚高自由度、过小 SE）。
        d1_raw = model_df[["subject_id", "condition", "exponent", "offset",
                           "age_c", "sex"]].dropna(subset=["age_c"])
        d1 = d1_raw.drop_duplicates(subset=["subject_id", "condition"]).copy()
        sex_term_1 = _sex_term(d1)
        sink.write(f"\n[note] 模型 1 已按 被试×条件 去重：{len(d1_raw)} → {len(d1)} 行"
                   f"（{d1['subject_id'].nunique()} 人 × {d1['condition'].nunique()} 个条件）\n")
        if not sex_term_1:
            sink.write("[note] 有效性别水平不足 2 个，模型 1 自动省略 C(sex) 项\n")
        for param in ("exponent", "offset"):
            f1 = f"{param} ~ age_c + I(age_c**2){sex_term_1} + C(condition)"
            r = fit_mixedlm(d1.dropna(subset=[param]), f1,
                            f"模型 1：非周期参数 {param} 的年龄效应（验证性）", sink)
            if r:
                t = r["table"].reset_index().rename(columns={"index": "term"})
                t.insert(0, "model", f"model1_{param}")
                coef_rows.append(t)

        # ---- 模型 2：耦合的年龄轨迹（主分析）----
        d2 = model_df.dropna(subset=["age_c", "value"]).copy()
        sex_term_2 = _sex_term(d2)
        if not sex_term_2:
            sink.write("[note] 有效性别水平不足 2 个，模型 2/3 自动省略 C(sex) 项\n")
        for metric in ("mi_excess", "mutual_information"):
            for param in ("exponent", "offset"):
                dd = d2[(d2["metric_label"] == metric) & (d2["parameter"] == param)]
                if dd.empty:
                    continue
                f2 = f"value ~ age_c + I(age_c**2){sex_term_2} + C(condition) + C(region)"
                tag = "主分析" if metric == "mi_excess" else "辅证"
                r = fit_mixedlm(dd, f2,
                                f"模型 2（{tag}）：{param} 的 {metric} 年龄轨迹", sink)
                if r:
                    t = r["table"].reset_index().rename(columns={"index": "term"})
                    t.insert(0, "model", f"model2_{metric}_{param}")
                    coef_rows.append(t)

        # ---- 模型 3：年龄交互（优先 mi_excess，缺失时退回 mutual_information）----
        m3_metric = next((m for m in ("mi_excess", "mutual_information")
                          if m in set(d2["metric_label"])), None)
        if m3_metric is None:
            sink.write("\n[skip] 无可用耦合指标，模型 3 未运行。\n")
        else:
            d3 = d2[d2["metric_label"] == m3_metric].copy()
            for param in ("exponent", "offset"):
                dd = d3[d3["parameter"] == param]
                if dd.empty:
                    continue
                f3 = f"value ~ age_c * C(condition) + age_c * C(region){sex_term_2}"
                r = fit_mixedlm(dd, f3,
                                f"模型 3：{param} {m3_metric} 的年龄×条件/脑区交互", sink)
                if r:
                    t = r["table"].reset_index().rename(columns={"index": "term"})
                    t.insert(0, "model", f"model3_{m3_metric}_{param}")
                    coef_rows.append(t)

    fdr_path = None
    if coef_rows:
        allcoef = pd.concat(coef_rows, ignore_index=True)
        allcoef.to_csv(out_dir / "ch5_mixed_model_coefficients.csv",
                       index=False, encoding="utf-8-sig")

        # ---- 模型 3 交互项统一 BH-FDR 校正（跨 exponent/offset 全部交互项一起校正）----
        from statsmodels.stats.multitest import multipletests
        inter = allcoef[allcoef["term"].str.contains(":", regex=False)].copy()
        if len(inter):
            pvals = inter["p"].fillna(1.0).to_numpy()
            inter["fdr_bh"] = multipletests(pvals, method="fdr_bh")[1]
            fdr_path = out_dir / "ch5_interaction_fdr.csv"
            inter.to_csv(fdr_path, index=False, encoding="utf-8-sig")
            n_sig = int((inter["fdr_bh"] < 0.05).sum())
            with summary_path.open("a", encoding="utf-8") as s2:
                s2.write("\n\n" + "=" * 78 + "\n")
                s2.write("模型 3 交互项 BH-FDR 多重比较校正"
                         "（跨全部模型 3 交互项统一校正，阈值 q<0.05）\n")
                s2.write("=" * 78 + "\n")
                s2.write(inter[["model", "term", "coef", "p", "fdr_bh"]]
                         .round(6).to_string(index=False) + "\n")
                s2.write(f"\n校正后 FDR<0.05 的交互项数量：{n_sig} / {len(inter)}\n")
            print(f"[out] 交互项 FDR 校正表：{fdr_path}（FDR<0.05 共 {n_sig}/{len(inter)} 项）")
    print(f"[out] 模型摘要：{summary_path}")


# --------------------------------------------------------------------------------------
# 模型 1 离群被试敏感性检验
# --------------------------------------------------------------------------------------
def run_outlier_sensitivity(model_df: pd.DataFrame, out_dir: Path,
                            summary_path: Path, z_thresh: float = 2.5) -> None:
    """对模型 1 的 exponent/offset：标记被试级均值 |z|>z_thresh 的离群者，

    逐个剔除后重拟合，比较 age_c / age_c² 系数与 p 值、被试级 Pearson r 的变化，
    输出 ch5_sensitivity_outlier.csv 并把结论追加进摘要。
    """
    import statsmodels.formula.api as smf

    d1 = (model_df[["subject_id", "condition", "exponent", "offset", "age_c", "age"]]
          .dropna(subset=["age_c"])
          .drop_duplicates(subset=["subject_id", "condition"])
          .copy())
    subj = d1.drop_duplicates("subject_id").set_index("subject_id")
    rows = []

    def _fit(param: str, data: pd.DataFrame) -> dict | None:
        try:
            fit = smf.mixedlm(
                f"{param} ~ age_c + I(age_c**2) + C(condition)",
                data=data.dropna(subset=[param]), groups=data["subject_id"]
            ).fit(reml=True, method="nm", maxiter=4000, disp=False)
            return {"age_c_coef": float(fit.params["age_c"]),
                    "age_c_p": float(fit.pvalues["age_c"]),
                    "age_c2_coef": float(fit.params["I(age_c ** 2)"]),
                    "age_c2_p": float(fit.pvalues["I(age_c ** 2)"])}
        except Exception as exc:
            print(f"[warn] 敏感性拟合失败（{param}）：{exc}")
            return None

    for param in ("exponent", "offset"):
        pv = subj[param].dropna()
        z = (pv - pv.mean()) / pv.std(ddof=1)
        flagged = z[z.abs() > z_thresh].index.tolist()
        r_full = float(np.corrcoef(subj.loc[pv.index, "age"], pv)[0, 1])
        base = _fit(param, d1)
        if base is None:
            continue
        rows.append({"parameter": param, "analysis": "full", "excluded_subject": "",
                     "n_subjects": d1["subject_id"].nunique(), "n_rows": len(d1),
                     "subject_level_r": r_full, **base})
        for sid in flagged:
            loo = d1[d1["subject_id"] != sid]
            loo_subj = loo.drop_duplicates("subject_id")
            r_loo = float(np.corrcoef(loo_subj["age"],
                                      loo_subj[param].dropna())[0, 1]) \
                if loo_subj[param].notna().sum() >= 3 else np.nan
            fit_loo = _fit(param, loo)
            if fit_loo is None:
                continue
            rows.append({"parameter": param, "analysis": f"leave_one_out(|z|>{z_thresh})",
                         "excluded_subject": sid,
                         "n_subjects": loo["subject_id"].nunique(), "n_rows": len(loo),
                         "subject_level_r": r_loo, **fit_loo})

    out = pd.DataFrame(rows)
    sens_path = out_dir / "ch5_sensitivity_outlier.csv"
    out.to_csv(sens_path, index=False, encoding="utf-8-sig")

    with summary_path.open("a", encoding="utf-8") as s2:
        s2.write("\n\n" + "=" * 78 + "\n")
        s2.write(f"模型 1 离群被试敏感性检验（被试级参数均值 |z|>{z_thresh} 者逐个剔除）\n")
        s2.write("=" * 78 + "\n")
        s2.write(out.round(6).to_string(index=False) + "\n")
        for param in ("exponent", "offset"):
            sub = out[out["parameter"] == param]
            full = sub[sub["analysis"] == "full"]
            loo = sub[sub["analysis"] != "full"]
            if full.empty:
                continue
            f = full.iloc[0]
            if loo.empty:
                s2.write(f"\n{param}：未发现 |z|>{z_thresh} 的离群被试，无需剔除检验。\n")
                continue
            signs = np.sign(loo["age_c_coef"]) == np.sign(f["age_c_coef"])
            sigs = (loo["age_c_p"] < 0.05).sum()
            s2.write(f"\n{param}：剔除 {len(loo)} 个离群被试后，age_c 系数方向"
                     f"{'全部保持一致' if signs.all() else '出现反转'}，"
                     f"p<0.05 的重拟合 {sigs}/{len(loo)} 个；"
                     f"被试级 r 由 {f['subject_level_r']:.3f} 变为 "
                     f"{loo['subject_level_r'].min():.3f}~{loo['subject_level_r'].max():.3f}。\n")
    print(f"[out] 离群敏感性检验表：{sens_path}")


# --------------------------------------------------------------------------------------
# 绘图（3 张）
# --------------------------------------------------------------------------------------
def make_figures(model_df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    setup_font()

    # 图 A1：非周期参数自身的年龄轨迹（被试×条件均值，二次 OLS 拟合）
    d1 = (model_df[["subject_id", "age", "exponent", "offset"]]
          .dropna().drop_duplicates("subject_id"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = np.linspace(d1["age"].min(), d1["age"].max(), 100)
    for ax, param, title in zip(axes, ("exponent", "offset"),
                                ("非周期指数 Exponent", "非周期偏移 Offset")):
        ax.scatter(d1["age"], d1[param], s=28, alpha=0.75, color="#4472C4", edgecolor="white")
        coef = np.polyfit(d1["age"], d1[param], 2)
        ax.plot(grid, np.polyval(coef, grid), color="#C00000", lw=2, label="二次拟合")
        ax.set_xlabel("年龄（岁）"); ax.set_ylabel(title)
        ax.set_title(f"图 A1-{param}：{title}的年龄轨迹")
        ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_A1_parameter_age.png", bbox_inches="tight")
    plt.close(fig)

    # 动态选择实际可用的耦合指标（优先 mi_excess，缺失时退回 mutual_information）
    avail_metrics = [m for m in ("mi_excess", "mutual_information")
                     if m in set(model_df["metric_label"])]
    if not avail_metrics:
        print("[warn] 建模表中没有任何耦合指标，跳过 fig_A2 / fig_A3")
        return
    plot_metric = avail_metrics[0]
    # 该指标下优先 exponent，缺失则退回 offset
    m_avail = model_df[model_df["metric_label"] == plot_metric]
    plot_param = "exponent" if "exponent" in set(m_avail["parameter"]) else \
        sorted(set(m_avail["parameter"]))[0]
    if plot_metric != "mi_excess" or plot_param != "exponent":
        print(f"[info] fig_A2/A3 使用 {plot_metric} × {plot_param}"
              f"（mi_excess/exponent 不可用时自动回退）")

    # 图 A2：耦合随年龄变化，按脑区分面、条件着色
    d2 = model_df[(model_df["metric_label"] == plot_metric)
                  & (model_df["parameter"] == plot_param)].dropna(subset=["age", "value"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
    colors = {"negative": "#C00000", "neutral": "#7F7F7F", "positive": "#2E75B6"}
    for ax, region in zip(axes.ravel(), REGION_ORDER):
        dd = d2[d2["region"] == region]
        for cond in CONDITIONS:
            dc = dd[dd["condition"] == cond]
            if dc.empty:
                continue
            ax.scatter(dc["age"], dc["value"], s=18, alpha=0.6, color=colors[cond])
            if len(dc) >= 3:
                a, b = np.polyfit(dc["age"], dc["value"], 1)
                ax.plot(grid, a * grid + b, color=colors[cond], lw=1.6, label=cond)
        ax.set_title(region, fontsize=10); ax.grid(alpha=0.3)
        ax.axhline(0, color="black", lw=0.8, ls="--")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(f"图 A2：{plot_param.capitalize()}–瞳孔 {plot_metric} 的年龄轨迹"
                 "（列：脑区；色：视频条件）", fontsize=12)
    fig.supxlabel("年龄（岁）"); fig.supylabel(f"{plot_metric}（bit）")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_A2_coupling_age_by_region.png", bbox_inches="tight")
    plt.close(fig)

    # 图 A3：年龄×条件交互的边际呈现（分组均值±SE），重建完整 3×3 网格，空组留空不崩
    bin_labels = ["6-9 岁", "10-13 岁", "14-17 岁"]
    d2 = d2.copy()
    d2["age_bin"] = pd.cut(d2["age"], bins=[0, 9, 13, 18], labels=bin_labels)
    agg = (d2.groupby(["age_bin", "condition"], observed=False)["value"]
           .agg(["mean", "std", "count"]).reset_index())
    full_grid = pd.MultiIndex.from_product(
        [bin_labels, CONDITIONS], names=["age_bin", "condition"]).to_frame(index=False)
    agg = full_grid.merge(agg, on=["age_bin", "condition"], how="left")
    agg["se"] = agg["std"] / np.sqrt(agg["count"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(3); width = 0.25
    for i, cond in enumerate(CONDITIONS):
        dd = agg[agg["condition"] == cond].set_index("age_bin").reindex(bin_labels)
        labeled = False
        for j, bl in enumerate(bin_labels):
            m = dd.loc[bl, "mean"]
            if not np.isfinite(m):
                continue  # 空年龄组：该槽位留空，绝不左移其他柱
            se = dd.loc[bl, "se"]
            ax.bar(j + (i - 1) * width, m, width,
                   yerr=se if np.isfinite(se) else None,
                   capsize=3, color=colors[cond], alpha=0.88,
                   label=cond if not labeled else None)
            labeled = True
    ax.set_xticks(x); ax.set_xticklabels(bin_labels)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel(f"{plot_metric}（bit，{plot_param}，六脑区均值）")
    ax.set_title("图 A3：耦合强度的年龄组×视频条件分布（均值±SE）")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_A3_age_condition_interaction.png", bbox_inches="tight")
    plt.close(fig)
    print("[out] 已生成 fig_A1 / fig_A2 / fig_A3 三张图")


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def build_model_data(results_dir: Path, metadata: Path, public_file: Path,
                     eeg_log_dir: Path, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    coupling = load_coupling_table(results_dir)
    demo, src, sex_audit = load_demographics(results_dir, metadata, public_file)
    print(f"[data] 耦合表 {len(coupling)} 行；人口学来源：{src}，{len(demo)} 人")
    audit_path = out_dir / "ch5_sex_audit.csv"
    sex_audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    params = load_parameter_means(results_dir, eeg_log_dir)
    params["condition"] = pd.Categorical(params["condition"],
                                         categories=CONDITIONS, ordered=True)

    df = coupling.merge(demo, on="subject_id", how="inner")
    n_lost = coupling["subject_id"].nunique() - df["subject_id"].nunique()
    if n_lost > 0:
        print(f"[warn] {n_lost} 名被试因缺年龄数据未进入模型")
    age_mean = float(df["age"].mean())
    df["age_c"] = df["age"] - age_mean
    df["sex"] = df["sex"].fillna("unknown")

    # sex 解析诊断（被试级），全部失败时明确提示并由模型自动省略 C(sex)
    subj_sex = df.drop_duplicates("subject_id")["sex"]
    print(f"[data] sex 解析分布（被试级）：{subj_sex.value_counts().to_dict()}")
    print(f"[data] sex 原始值→归一值审计表：{audit_path}")
    if not subj_sex.isin(["male", "female"]).any():
        print("[warn] 没有任何被试的 sex 被成功识别，所有模型将自动省略 C(sex) 项；"
              "请打开 ch5_sex_audit.csv 对照 sex_raw 列检查填写格式。")
    raw_norm = sex_audit["sex_raw"].astype(str).str.strip().str.lower()
    is_blank = sex_audit["sex_raw"].isna() | raw_norm.isin(
        ["", "nan", "none", "nat", "<na>"])
    bad = sex_audit[sex_audit["sex_parsed"].isna() & ~is_blank]
    if len(bad):
        print("[warn] 无法识别的性别原始取值：", bad["sex_raw"].unique().tolist())

    df = df.merge(params[["subject_id", "condition", "exponent", "offset"]],
                  on=["subject_id", "condition"], how="left")
    df["metric_label"] = df["metric"]
    df.to_csv(out_dir / "ch5_age_model_data.csv", index=False, encoding="utf-8-sig")
    print(f"[out] 建模长表：{out_dir / 'ch5_age_model_data.csv'}（年龄均值={age_mean:.2f} 岁）")
    return df


def selftest() -> None:
    """合成数据自检：植入已知年龄效应，验证流水线能恢复方向与显著性。"""
    rng = np.random.default_rng(RNG_SEED)
    tmp = Path(tempfile.mkdtemp(prefix="ch5A_"))
    res = tmp / "results_mi"; res.mkdir()
    n = 38
    sids = [f"S{i:02d}" for i in range(1, n + 1)]
    ages = rng.uniform(6, 17, n)
    age_c = ages - ages.mean()
    sex = rng.choice(["male", "female"], n)

    # 1. 合成 coupling_values.csv（植入 exponent/mi_excess 的正年龄效应）
    rows = []
    for i, sid in enumerate(sids):
        for cond in CONDITIONS:
            for region in REGION_ORDER:
                for param in ("exponent", "offset"):
                    base = 0.01 if param == "exponent" else 0.0
                    age_eff = 0.0035 * age_c[i] if param == "exponent" else 0.0
                    cond_eff = {"negative": 0.004, "neutral": 0.0, "positive": 0.002}[cond]
                    for metric in ("mi_excess", "mutual_information"):
                        val = base + age_eff + cond_eff + rng.normal(0, 0.004)
                        rows.append({"analysis_id": MAIN_SETTING, "subject_id": sid,
                                     "condition": cond, "region": region, "parameter": param,
                                     "metric": metric, "value": val, "n_points": 58,
                                     "n_channels": 119, "channel_set_id": f"{sid}_119ch",
                                     "k_neighbors": 3, "status": "ok", "reason": ""})
    pd.DataFrame(rows).to_csv(res / "coupling_values.csv", index=False, encoding="utf-8-sig")

    # 2. 合成 paired_inputs.npz（植入 exponent 随年龄下降的二次趋势）
    npz = {}
    for i, sid in enumerate(sids):
        for cond in CONDITIONS:
            tag = f"{sid}|{cond}"
            t = np.arange(58) + 1.0
            exp_mean = 2.0 - 0.03 * ages[i] + rng.normal(0, 0.05)
            npz[f"off|{tag}"] = rng.normal(0.5, 0.1, (20, 58))
            npz[f"exp|{tag}"] = rng.normal(exp_mean, 0.08, (20, 58))
            npz[f"y|{tag}"] = rng.normal(0, 1, 58)
            npz[f"t|{tag}"] = t
    np.savez(res / "paired_inputs.npz", **npz)

    # 3. 合成元数据（故意混用 中文/全角数字/英文 三种写法，检验 sex 多格式归一）
    sex_raw = []
    for i, s in enumerate(sex):
        if i % 3 == 0:
            sex_raw.append("男" if s == "male" else "女")
        elif i % 3 == 1:
            sex_raw.append("１" if s == "male" else "２")  # 全角数字
        else:
            sex_raw.append(s)
    meta = tmp / "subject_metadata_ch5.csv"
    pd.DataFrame({"subject_id": sids, "age": ages.round(1),
                  "sex": sex_raw}).to_csv(meta, index=False, encoding="utf-8-sig")

    out = tmp / "results_ch5"
    df = build_model_data(res, meta, DEFAULT_PUBLIC_FILE, DEFAULT_EEG_LOG_DIR, out)
    run_models(df, out)
    run_outlier_sensitivity(df, out, out / "ch5_mixed_models_summary.txt")
    make_figures(df, out)

    coef = pd.read_csv(out / "ch5_mixed_model_coefficients.csv", encoding="utf-8-sig")
    check = coef[(coef["model"] == "model2_mi_excess_exponent")
                 & (coef["term"] == "age_c")].iloc[0]
    ok = check["coef"] > 0 and check["p"] < 0.05
    print(f"\n[selftest] exponent mi_excess 的 age_c 系数={check['coef']:.5f}, "
          f"p={check['p']:.3g} -> {'PASS' if ok else 'FAIL'}")
    m1 = coef[(coef["model"] == "model1_exponent") & (coef["term"] == "age_c")].iloc[0]
    ok1 = m1["coef"] < 0
    print(f"[selftest] exponent 自身 age_c 系数={m1['coef']:.5f}（预期为负）-> "
          f"{'PASS' if ok1 else 'FAIL'}")

    # sex 多格式归一校验
    audit = pd.read_csv(out / "ch5_sex_audit.csv", encoding="utf-8-sig")
    ok_sex = (audit["sex_parsed"].notna().all()
              and set(audit["sex_parsed"].unique()) == {"male", "female"})
    print(f"[selftest] sex 中文/全角/英文混写全部正确归一 -> {'PASS' if ok_sex else 'FAIL'}")

    # 模型 1 去重、FDR 表、敏感性表校验
    summ = (out / "ch5_mixed_models_summary.txt").read_text(encoding="utf-8")
    ok_dedup = "→ 114 行" in summ and "C(sex)" in summ
    fdr = pd.read_csv(out / "ch5_interaction_fdr.csv", encoding="utf-8-sig")
    sens = pd.read_csv(out / "ch5_sensitivity_outlier.csv", encoding="utf-8-sig")
    ok_new = ok_dedup and {"fdr_bh"}.issubset(fdr.columns) and \
        {"age_c_coef", "excluded_subject", "subject_level_r"}.issubset(sens.columns)
    print(f"[selftest] 模型1去重(114行)+FDR表+敏感性表 -> {'PASS' if ok_new else 'FAIL'}")
    print(f"[selftest] 全部产物位于：{out}")
    if not (ok and ok1 and ok_sex and ok_new):
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="第五章 分析 A：年龄发育轨迹混合效应模型")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    ap.add_argument("--public-file", type=Path, default=DEFAULT_PUBLIC_FILE)
    ap.add_argument("--eeg-log-dir", type=Path, default=DEFAULT_EEG_LOG_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--make-template", action="store_true", help="生成人口学元数据模板后退出")
    ap.add_argument("--force", action="store_true",
                    help="与 --make-template 联用：强制重写已存在的元数据模板")
    ap.add_argument("--selftest", action="store_true", help="合成数据自检")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.make_template:
        make_metadata_template(args.results_dir, args.metadata, force=args.force)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    df = build_model_data(args.results_dir, args.metadata, args.public_file,
                          args.eeg_log_dir, args.out)
    run_models(df, args.out)
    run_outlier_sensitivity(df, args.out, args.out / "ch5_mixed_models_summary.txt")
    make_figures(df, args.out)
    print("\n[done] 分析 A 全部完成。")


if __name__ == "__main__":
    main()
