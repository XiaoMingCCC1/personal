# -*- coding: utf-8 -*-
"""
第五章结果匿名化工具（带校验，绝不清空被试编号）

设计要点：
1. 全局映射：扫描目录下全部 .csv/.txt 中出现的 A000xxxx 编号，按字典序统一映射
   为 S01、S02……，因此 A、B 两部分文件里的同一被试得到相同编号，可跨表联动。
2. 正则原地替换：兼容 subject_id、excluded_subject、channel_set_id（如
   A00053375_119ch -> S01_119ch）以及 txt 摘要中的任意出现位置；不做表连接，
   从机制上杜绝“替换后编号列变空”的问题。
3. 只写新目录：默认输出到 <输入目录>/anon/，原始文件永不覆盖。
4. 三重校验：① 替换后 A000 残留为 0；② subject_id 非空数量与替换前一致；
   ③ 每个被试编号都符合 S+数字 格式。任一不过则退出码 1 并在报告中标红。

用法（在 F:\\eye_eeg 下）：
    python thesis_ch5/anonymize_ch5_outputs.py
    python thesis_ch5/anonymize_ch5_outputs.py --in-dir ouhe/results_ch5 --dry-run
    python thesis_ch5/anonymize_ch5_outputs.py --in-dir ouhe/results_ch5 --verify-only
注意：--verify-only 可对任意目录（含已克隆的仓库目录）做体检，
      subject_id 整列为空的损坏文件会直接判 FAIL，不会被“A000 残留为 0”掩盖。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

DEFAULT_IN = Path(r"f:\eye_eeg\ouhe\results_ch5")
ID_RE = re.compile(r"A000\d+")          # 原始被试编号，如 A00053375
SID_RE = re.compile(r"^S\d+$")
# 精确 ID 列名；其余列仅在“列名命中提示词且取值确实长得像编号”时才视为 ID 列，
# 避免 n_subjects / subject_level_r 等数值列被误判
ID_COL_EXACT = {"subject_id", "excluded_subject", "channel_set_id"}
ID_COL_HINTS = ("subject", "subject_id", "excluded_subject", "channel_set_id")
ID_LIKE_RE = re.compile(r"^(A000\d+|S\d+)(_|$)")
TEXT_SUFFIXES = {".csv", ".txt"}


def collect_ids(in_dir: Path) -> dict:
    """扫描所有文本文件，建立 原始ID -> S编号 的全局有序映射。"""
    found: set[str] = set()
    for p in sorted(in_dir.rglob("*")):
        if p.suffix.lower() not in TEXT_SUFFIXES or not p.is_file():
            continue
        if "anon" in p.parts:            # 防止重复扫描历史输出
            continue
        found.update(ID_RE.findall(p.read_text(encoding="utf-8-sig", errors="ignore")))
    return {raw: f"S{i:02d}" for i, raw in enumerate(sorted(found), start=1)}


def anonymize_text(text: str, mapping: dict) -> str:
    """正则替换全部 A000 编号；未登记编号保留原样（理论上不会出现）。"""
    return ID_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def _id_columns(df: pd.DataFrame) -> list:
    """识别被试编号列：已知精确列名无条件认定（含全 NaN 的损坏列，以便体检报错）；
    其他列仅当列名命中提示词且取值确实像 A000/S 编号时才纳入，
    避免 analysis_id=native_equal、n_subjects=38 这类列被误判。"""
    out = []
    for c in df.columns:
        name = str(c)
        if name in ID_COL_EXACT:
            out.append(c)
            continue
        if any(h in name.lower() for h in ID_COL_HINTS) or name.endswith("_id"):
            vals = df[c].dropna().astype(str)
            if len(vals) and vals.str.match(ID_LIKE_RE).any():
                out.append(c)
    return out


def verify_csv(path: Path) -> dict:
    """对一份（声称）已匿名化的 CSV 做体检：ID 列非空、S 格式、无 A000 残留。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    problems = []
    id_cols = _id_columns(df)
    residue = int(df.astype(str).apply(lambda s: s.str.contains(ID_RE)).sum().sum())
    if residue:
        problems.append(f"A000 残留 {residue} 处")
    if not id_cols:
        return {"file": str(path), "rows": len(df), "id_columns": "-",
                "status": "OK" if not residue else "FAIL",
                "problems": " | ".join(problems)}
    for c in id_cols:
        n_nonnull = int(df[c].notna().sum())
        if n_nonnull == 0:
            problems.append(f"列 {c} 整列为空（编号被清空，属损坏文件，禁止上传）")
            continue
        bad = [v for v in df[c].dropna().astype(str).unique()
               if not SID_RE.match(v) and not re.match(r"^S\d+_", v)]
        if bad:
            problems.append(f"列 {c} 存在非 S 编号值: {bad[:3]}")
    return {"file": str(path), "rows": len(df),
            "id_columns": ";".join(id_cols),
            "status": "OK" if not problems else "FAIL",
            "problems": " | ".join(problems)}


def process_csv(src: Path, dst: Path, mapping: dict) -> dict:
    """处理单个 CSV，返回校验信息。"""
    df = pd.read_csv(src, encoding="utf-8-sig")
    before_nonnull = {}
    id_cols = _id_columns(df)
    for c in id_cols:
        before_nonnull[c] = int(df[c].notna().sum())

    # 前置守卫：输入文件的 ID 列若已整列为空，直接判失败，杜绝“把损坏文件洗白成 OK”
    pre_problems = [f"列 {c} 在输入中已整列为空，拒绝处理（请回到含 A000 编号的原始结果重跑）"
                    for c, n in before_nonnull.items() if n == 0]
    if pre_problems:
        return {"file": str(src.relative_to(src.anchor)), "rows": len(df),
                "id_columns": ";".join(id_cols) or "-", "status": "FAIL",
                "problems": " | ".join(pre_problems)}

    df_out = df.copy()
    for c in df_out.columns:
        # 兼容传统 object 列与新版 pandas 的 StringDtype 列
        if pd.api.types.is_string_dtype(df_out[c]):
            df_out[c] = df_out[c].map(
                lambda v: anonymize_text(str(v), mapping) if pd.notna(v) else v)

    dst.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(dst, index=False, encoding="utf-8-sig")

    # ---- 校验 ----
    problems = []
    residue = int(df_out.astype(str).apply(lambda s: s.str.contains(ID_RE)).sum().sum())
    if residue:
        problems.append(f"A000 残留 {residue} 处")
    for c, n_before in before_nonnull.items():
        n_after = int(df_out[c].notna().sum())
        if n_after != n_before:
            problems.append(f"列 {c} 非空数变化 {n_before}->{n_after}")
        if n_after == 0:
            problems.append(f"列 {c} 处理后整列为空（替换静默失效，禁止上传）")
            continue
        bad = [v for v in df_out[c].dropna().astype(str).unique()
               if not SID_RE.match(v) and not re.match(r"^S\d+_", v)]
        if bad:
            problems.append(f"列 {c} 存在非 S 编号值: {bad[:3]}")
    return {"file": str(src.relative_to(src.anchor)), "rows": len(df),
            "id_columns": ";".join(id_cols) or "-",
            "status": "OK" if not problems else "FAIL",
            "problems": " | ".join(problems)}


def process_txt(src: Path, dst: Path, mapping: dict) -> dict:
    text = src.read_text(encoding="utf-8-sig", errors="ignore")
    out = anonymize_text(text, mapping)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(out, encoding="utf-8")
    residue = len(ID_RE.findall(out))
    return {"file": str(src.relative_to(src.anchor)), "rows": "-",
            "id_columns": "-", "status": "OK" if residue == 0 else "FAIL",
            "problems": "" if residue == 0 else f"A000 残留 {residue} 处"}


def main() -> None:
    ap = argparse.ArgumentParser(description="第五章结果匿名化（带校验，输出到独立目录）")
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_IN,
                    help="待匿名化目录（递归处理子目录，如 sensitivity_min_n30）")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="输出目录，默认 <in-dir>/anon")
    ap.add_argument("--dry-run", action="store_true",
                    help="只扫描并打印映射与计划，不写任何文件")
    ap.add_argument("--verify-only", action="store_true",
                    help="只体检目录内 CSV/TXT（ID 列是否非空且为 S 编号、有无 A000 残留），不写文件")
    ap.add_argument("--mapping", type=Path, default=None,
                    help="复用已有 id_mapping_table.csv（含 original_id/anonymized_id 两列），"
                         "保证 B 的被试编号与分析 A 完全一致；新发现的编号自动续号")
    args = ap.parse_args()

    in_dir: Path = args.in_dir
    out_dir: Path = args.out_dir or (in_dir / "anon")
    if not in_dir.exists():
        sys.exit(f"[错误] 输入目录不存在：{in_dir}")

    if args.verify_only:
        files = [p for p in sorted(in_dir.rglob("*"))
                 if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES
                 and "id_mapping_table" not in p.name]
        reports = []
        for p in files:
            if p.suffix.lower() == ".csv":
                r = verify_csv(p)
                r["file"] = str(p.relative_to(in_dir))
                reports.append(r)
            else:
                txt = p.read_text(encoding="utf-8-sig", errors="ignore")
                n_res = len(ID_RE.findall(txt))
                reports.append({"file": str(p.relative_to(in_dir)), "rows": "-",
                                "id_columns": "-",
                                "status": "OK" if n_res == 0 else "FAIL",
                                "problems": "" if n_res == 0 else f"A000 残留 {n_res} 处"})
        rep = pd.DataFrame(reports)
        print(rep.to_string(index=False))
        n_fail = int((rep["status"] == "FAIL").sum())
        print(f"\n[verify] 体检 {len(reports)} 个文件，FAIL {n_fail} 个。")
        sys.exit(1 if n_fail else 0)

    found = collect_ids(in_dir)
    if not found:
        sys.exit("[错误] 未扫描到任何 A000 开头的编号，确认 --in-dir 是否正确（"
                 "若文件已被清空成 NaN，请先重跑分析脚本重建含 A000 的原始结果）。")

    if args.mapping:
        if not args.mapping.exists():
            sys.exit(f"[错误] 映射表不存在：{args.mapping}")
        mdf = pd.read_csv(args.mapping, encoding="utf-8-sig")
        if not {"original_id", "anonymized_id"}.issubset(mdf.columns):
            sys.exit("[错误] 映射表需包含 original_id / anonymized_id 两列")
        base = dict(zip(mdf["original_id"].astype(str), mdf["anonymized_id"].astype(str)))
        if len(set(base.values())) != len(base):
            sys.exit("[错误] 映射表中存在一个 S 编号对应多个原始编号，拒绝使用")
        # 旧表编号无条件优先（found 自带的临时编号忽略）；表外新编号按最大 S 号续号
        max_n = max(int(re.search(r"\d+", v).group()) for v in base.values())
        extra = sorted(set(found) - set(base))
        mapping = dict(base)
        for i, raw in enumerate(extra, start=max_n + 1):
            mapping[raw] = f"S{i:02d}"
        print(f"[scan] 复用映射表 {len(base)} 个编号，新增续号 {len(extra)} 个：{extra}")
    else:
        mapping = found
        print("[scan][warn] 未提供 --mapping：若分析 A 已单独匿名化，本次编号可能与 A 不一致，"
              "请优先使用 A 阶段私下保存的 id_mapping_table.csv")
    print(f"[scan] 本次共 {len(mapping)} 个被试编号，映射规则（前 5 个）：")
    for raw, sid in list(mapping.items())[:5]:
        print(f"        {raw} -> {sid}")
    if len(mapping) > 5:
        print(f"        ... 完整映射见输出目录 id_mapping_table.csv")

    files = [p for p in sorted(in_dir.rglob("*"))
             if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES and "anon" not in p.parts]
    print(f"[scan] 待处理文本文件 {len(files)} 个（png 等二进制自动跳过）")
    if args.dry_run:
        print("[dry-run] 未写出任何文件。去掉 --dry-run 后正式执行。")
        return

    reports = []
    for src in files:
        dst = out_dir / src.relative_to(in_dir)
        if src.suffix.lower() == ".csv":
            reports.append(process_csv(src, dst, mapping))
        else:
            reports.append(process_txt(src, dst, mapping))

    rep = pd.DataFrame(reports)
    rep.to_csv(out_dir / "anonymization_report.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"original_id": k, "anonymized_id": v}
                  for k, v in mapping.items()]).to_csv(
        out_dir / "id_mapping_table.csv", index=False, encoding="utf-8-sig")

    n_fail = int((rep["status"] == "FAIL").sum())
    print(rep.to_string(index=False))
    print(f"\n[out] 匿名化文件目录：{out_dir}")
    print(f"[out] 校验报告：{out_dir / 'anonymization_report.csv'}")
    print(f"[out] 映射表（请自行妥善保管，勿上传公开仓库）："
          f"{out_dir / 'id_mapping_table.csv'}")
    if n_fail:
        sys.exit(f"[失败] {n_fail} 个文件校验未通过，请勿上传，按报告 problems 列排查。")
    print("[done] 全部文件校验通过：A000 残留 0、编号列非空数一致、格式均为 S+数字。")


if __name__ == "__main__":
    main()
