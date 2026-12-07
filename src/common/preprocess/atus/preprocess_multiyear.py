"""
preprocess_multiyear.py
=======================
ATUS 2003〜2024 の複数年ファイル → 96 スロットの系列（共通 12 分類）＋条件＋年の列

データ量の実験（2026-12-07、arm = years）の学習データを作る。系列の作り方は ATUS 2024 と同じ
（preprocess.build_schedules → crosswalk_atus_stula.atus_to_common）。

データ入手（手動ダウンロード。BLS は自動の取得を 403 で拒否する）:
    https://www.bls.gov/tus/data/datafiles-0324.htm から以下の zip を取得し、展開した .dat を
    data/raw/opened/ATUS0324/ に展開する（zip ごとのフォルダのまま。.dat はカンマ区切り CSV）:
        atusact-0324.zip  -> atusact_0324.dat   (Activity file)
        atusresp-0324.zip -> atusresp_0324.dat  (Respondent file)
        atusrost-0324.zip -> atusrost_0324.dat  (Roster file)

列名は単年のファイルと違う（2003〜24 の Lexicon にそろえた版）:
    活動の第 1 層は TRTIER1P（単年は TUTIER1CODE）、重みは TUFNWGTP（複数年の最終の重み。単年は TUFINLWGT）。
    出力では単年と同じ列名 TUTIER1CODE・TUFINLWGT に読み替える（学習は重みなしなので重みは記録のため）。
    2020 年の行も出力に残す（学習から除くのは data_arms.load_multiyear_train の責務）

出力:
    data/processed/atus0324/atus0324_stula_common12_dataset.csv
        (TUCASEID, TUFINLWGT, age, gender, day_of_week, telfs, year, s0..s95)。全曜日・全年を保持

```mermaid
flowchart LR
    ACT["atusact_0324.dat"] --> BS["pp.build_schedules(act)<br/>S (N, 96) 17 分類・case_ids"]
    RESP["atusresp_0324.dat"] --> AC["attach_conditions(case_ids)<br/>age・gender・day_of_week・telfs・TUFINLWGT・year"]
    ROST["atusrost_0324.dat"] --> AC
    BS --> MG["merged"]
    AC --> MG
    MG --> CW["cw.atus_to_common(merged)<br/>12 分類"]
    CW --> OUT["atus0324_stula_common12_dataset.csv"]
```

使い方:
    .venv/bin/python src/common/preprocess/atus/preprocess_multiyear.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]   # src/common/preprocess/atus -> repo root
HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる"""
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", None) == str(path):
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# crosswalk は `from preprocess import ...` で ATUS の分類を読むので、同じ名前 preprocess で載せる
pp: Any = _load("preprocess", HERE / "preprocess.py")
cw: Any = _load("crosswalk_atus_stula", REPO_ROOT / "src" / "common" / "preprocess" / "stula" / "crosswalk_atus_stula.py")

RAW_DIR = REPO_ROOT / "data" / "raw" / "opened" / "ATUS0324"
ACT_PATH = RAW_DIR / "atusact-0324" / "atusact_0324.dat"
RESP_PATH = RAW_DIR / "atusresp-0324" / "atusresp_0324.dat"
ROST_PATH = RAW_DIR / "atusrost-0324" / "atusrost_0324.dat"
OUT_DIR = REPO_ROOT / "data" / "processed" / "atus0324"
OUT_DATASET = OUT_DIR / "atus0324_stula_common12_dataset.csv"
REF_2024 = REPO_ROOT / "data" / "processed" / "atus2024" / "atus2024_stula_common12_dataset.csv"

TIER1_COL = "TRTIER1P"     # 複数年の Activity file の第 1 層の列
WEIGHT_COL = "TUFNWGTP"    # 複数年の Respondent file の最終の重み
COND_COLS = ["TUCASEID", "TUFINLWGT", "age", "gender", "day_of_week", "telfs", "year"]


def year_of(case_ids: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """TUCASEID（YYYYMM で始まる 14 桁）から調査年を取る

    Args:
        case_ids: TUCASEID, (N,)

    Returns:
        調査年, dtype=int64, (N,)
    """
    return (np.asarray(case_ids, dtype=np.int64) // 10**10).astype(np.int64)


def load_activity(path: Path = ACT_PATH) -> pd.DataFrame:
    """Activity file を (TUCASEID, TUACTIVITY_N) 順で読む（build_schedules に要る列だけ）"""
    act = pd.read_csv(path, usecols=["TUCASEID", "TUACTIVITY_N", "TUACTDUR24", TIER1_COL])
    act = act.rename(columns={TIER1_COL: "TUTIER1CODE"})     # build_schedules は単年の列名で読む
    return act.sort_values(["TUCASEID", "TUACTIVITY_N"])


def attach_conditions(case_ids: npt.NDArray[np.int64], resp_path: Path = RESP_PATH,
                      rost_path: Path = ROST_PATH) -> pd.DataFrame:
    """採用した diary に、回答者本人の年齢・性・曜日・就業状態・重み・調査年を結合する

    Note:
        1. 重みは TUFNWGTP（列名は単年と同じ TUFINLWGT にそろえる）
        2. 符号化は preprocess.attach_conditions と同じ（gender: 1=男→0・2=女→1、telfs は生コード）

    Args:
        case_ids: 採用した diary の TUCASEID, (N,)
        resp_path: Respondent file
        rost_path: Roster file

    Returns:
        COND_COLS の列を持つ表（行は case_ids の順）
    """
    resp = pd.read_csv(resp_path, usecols=["TUCASEID", WEIGHT_COL, "TUDIARYDAY", "TELFS"])
    resp = resp.rename(columns={WEIGHT_COL: "TUFINLWGT"})
    rost = pd.read_csv(rost_path, usecols=["TUCASEID", "TULINENO", "TEAGE", "TESEX"])
    respondent = rost[rost["TULINENO"] == 1]
    cond = pd.DataFrame({"TUCASEID": case_ids}).merge(respondent, on="TUCASEID", how="left")
    cond = cond.merge(resp, on="TUCASEID", how="left")
    assert (cond["TUCASEID"].to_numpy() == case_ids).all()
    assert not cond[["TEAGE", "TESEX", "TUDIARYDAY", "TELFS"]].isna().any().any(), "roster/resp の結合に欠損"

    cond["year"] = year_of(cond["TUCASEID"].to_numpy())
    cond["age"] = cond["TEAGE"].astype(int)
    cond["gender"] = (cond["TESEX"] == 2).astype(int)
    cond["day_of_week"] = cond["TUDIARYDAY"].astype(int)
    cond["telfs"] = cond["TELFS"].astype(int)
    return cond[COND_COLS]


def check_against_2024(out: pd.DataFrame, ref_path: Path = REF_2024) -> None:
    """複数年から作った 2024 年の行が、既存の 2024 のデータセットと TUCASEID・系列で一致するかを印字する

    Args:
        out: 複数年の 12 分類のデータセット
        ref_path: 既存の atus2024_stula_common12_dataset.csv
    """
    ref = pd.read_csv(ref_path)
    mine = out.loc[out["year"] == 2024]
    both = ref.merge(mine, on="TUCASEID", suffixes=("_ref", "_new"))
    slots = [f"s{i}" for i in range(pp.N_SLOTS)]
    same = (both[[f"{c}_ref" for c in slots]].to_numpy() == both[[f"{c}_new" for c in slots]].to_numpy()).all(axis=1)
    print(f"[check] 2024: 既存 {len(ref)} 人・複数年 {len(mine)} 人・共通 {len(both)} 人・系列が一致 {int(same.sum())} 人")


def main() -> None:
    """CLI"""
    for path in (ACT_PATH, RESP_PATH, ROST_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path} が無い（docstring の手順で BLS から取得する）")
    act = load_activity()
    print(f"diaries: {act['TUCASEID'].nunique()}  episodes: {len(act)}", flush=True)
    S, case_ids, reasons, _ = pp.build_schedules(act)
    print(f"  採用: {len(case_ids)}  除外: {reasons}", flush=True)

    cond = attach_conditions(case_ids)
    slot_cols = [f"s{k}" for k in range(pp.N_SLOTS)]
    merged = pd.concat([cond.reset_index(drop=True), pd.DataFrame(S, columns=slot_cols)], axis=1)
    out = cw.atus_to_common(merged)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DATASET, index=False)
    print(f"書いた: {OUT_DATASET} {out.shape}")

    weekday = out["day_of_week"].between(2, 6)
    table = out.assign(weekday=weekday).groupby("year").agg(n=("TUCASEID", "size"), weekday=("weekday", "sum"))
    print(table.to_string())
    check_against_2024(out)


if __name__ == "__main__":
    main()
