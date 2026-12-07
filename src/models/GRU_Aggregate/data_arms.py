"""
data_arms.py
============
事前学習（Stage 1）と Stage 2 のリハーサルに使う ATUS の学習データを、arm ごとに切り替える

データ量の実験（2026-12-07 承認、計画書 ~/.claude/plans/luminous-foraging-lantern-of-*.md）で、
「少ない活動の適合は ATUS の量で直るか」を確かめるために作った。val は全 arm で共通にする。

arm:
    base    ATUS 2024 平日の学習分割（3,363 人）。gm.load_split() の今の中身と同じ
    frac25  base から 25% を重複なしで一様に引く（841 人）。量だけの効果を見る
    frac50  base から 50%（1,681 人）。frac25 ⊂ frac50
    years   ATUS 2003〜2024 の平日（2020 を除く）から、共通の val の TUCASEID を除いた全員。
            年は条件にせず混ぜる（ユーザーの決定）

★val（評価分割）は arm によらず ATUS 2024 平日の 373 人（sm.split_indices の val）。ckpt の選択と
  Stage 1 の比較を同じ人で行うため。

```mermaid
flowchart LR
    A24["sm.load_data()<br/>ATUS 2024 平日"] --> SPL["sm.split_indices(n)<br/>train_idx / val_idx"]
    SPL --> BASE["arm = base<br/>train_idx の全員"]
    SPL --> FRAC["arm = frac25 / frac50<br/>frac_rows(n_train, frac)"]
    SPL --> VID["val_case_ids()<br/>val の TUCASEID"]
    MY["MULTIYEAR_PATH<br/>atus0324_stula_common12_dataset.csv"] --> YRS["arm = years<br/>load_multiyear_train(val_case_ids)"]
    VID --> YRS
```
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/models/GRU_Aggregate -> repo root


def _load(name: str, path: Path) -> Any:
    """sys.modules に一意名で載せる（GRU_Aggregate/model.py の _load と同じ名前で、同じモジュールを共有する）"""
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", None) == str(path):
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sm: Any = _load("gru_ddpm_simple_model", REPO_ROOT / "src" / "models" / "DDPM_Aggregate_Simple" / "model.py")

IntArr = npt.NDArray[np.int64]
FloatArr = npt.NDArray[np.float64]

DATA_ARMS: dict[str, str] = {
    "base": "ATUS 2024 平日の学習分割",
    "frac25": "base の 25%（一様に間引く）",
    "frac50": "base の 50%（一様に間引く）",
    "years": "ATUS 2003〜2024 平日（2020 を除く）− 共通の val",
}
FRACTIONS: dict[str, float] = {"frac25": 0.25, "frac50": 0.50}
DATA_SEED = 0                        # 間引きの並べ替えの種（モデルの種とは別。全 arm・全種で同じ人を使う）
MULTIYEAR_PATH = REPO_ROOT / "data" / "processed" / "atus0324" / "atus0324_stula_common12_dataset.csv"
EXCLUDED_YEARS: tuple[int, ...] = (2020,)   # 3〜5 月に調査が止まり、重みの作り方も違う


def check_arm(arm: str) -> None:
    """arm 名を確かめる

    Raises:
        ValueError: DATA_ARMS に無い名前のとき
    """
    if arm not in DATA_ARMS:
        raise ValueError(f"data arm は {tuple(DATA_ARMS)} のどれか: {arm}")


def arm_tag(arm: str) -> str:
    """保存名に足す印。base は空文字（今の保存名を変えない）、ほかは _data{arm}

    Raises:
        ValueError: DATA_ARMS に無い名前のとき
    """
    check_arm(arm)
    return "" if arm == "base" else f"_data{arm}"


def frac_rows(n_train: int, frac: float) -> IntArr:
    """学習分割の行番号から、割合 frac の行を重複なしで一様に選ぶ

    Note:
        1. DATA_SEED で 1 回だけ並べ替え、先頭から round(n_train · frac) 行を取る。
           したがって frac が小さい arm は大きい arm の部分集合になる（frac25 ⊂ frac50）
        2. 返す行番号は昇順（元の並び順を保つ）

    Args:
        n_train: 学習分割の人数
        frac: 残す割合, 0 < frac ≤ 1

    Returns:
        学習分割の中の行番号, dtype=int64, (round(n_train · frac),)

    Raises:
        ValueError: frac が (0, 1] の外のとき
    """
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac は (0, 1]: {frac}")
    perm = np.random.default_rng(DATA_SEED).permutation(n_train)
    return np.sort(perm[: int(round(n_train * frac))]).astype(np.int64)


def val_case_ids() -> IntArr:
    """共通の val（ATUS 2024 平日の評価分割 373 人）の TUCASEID

    Note:
        sm.load_data と同じ規則（day_of_week が 2〜6、元の並び順）で平日を取り出し、
        sm.split_indices の val の行を引く

    Returns:
        TUCASEID, dtype=int64, (373,)
    """
    df = pd.read_csv(sm.DATA_PATH, usecols=["TUCASEID", "day_of_week"])
    weekday = df.loc[df["day_of_week"].between(2, 6)].reset_index(drop=True)
    _, val_idx = sm.split_indices(len(weekday))
    return weekday["TUCASEID"].to_numpy(dtype=np.int64)[val_idx]


def encode_frame(df: pd.DataFrame) -> tuple[IntArr, IntArr, FloatArr]:
    """ATUS の 12 活動のデータセット（atus2024_stula_common12_dataset.csv と同じ列）を配列にする

    Args:
        df: 列 gender・age・telfs・TUFINLWGT・s0〜s95 を持つ表

    Returns:
        (条件インデックス (N, 3), 活動スケジュール (N, 96), 調査ウェイト (N,))。列は sm.COND_SPEC の順
    """
    cond_idx = np.stack([fn(df[name].to_numpy()) for name, _, _, fn in sm.COND_SPEC], axis=1).astype(np.int64)
    sched = df[[f"s{i}" for i in range(sm.NUM_SLOTS)]].to_numpy().astype(np.int64)
    weight = df[sm.WEIGHT_COL].to_numpy().astype(np.float64)
    return cond_idx, sched, weight


def load_multiyear_train(exclude_case_ids: IntArr, path: Path = MULTIYEAR_PATH) -> tuple[IntArr, IntArr, FloatArr]:
    """ATUS 2003〜2024 の平日から、2020 と exclude_case_ids を除いた学習データ

    Args:
        exclude_case_ids: 学習から除く TUCASEID（共通の val）
        path: 複数年の 12 活動のデータセット, default=MULTIYEAR_PATH

    Returns:
        (条件インデックス (N, 3), 活動スケジュール (N, 96), 調査ウェイト (N,))

    Raises:
        FileNotFoundError: path が無いとき（preprocess_multiyear.py を先に回す）
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} が無い。BLS の atusresp-0324.zip・atusrost-0324.zip・atusact-0324.zip を "
            "data/raw/opened/ATUS0324/ に置き、src/common/preprocess/atus/preprocess_multiyear.py を回す")
    df = pd.read_csv(path)
    keep = (df["day_of_week"].between(2, 6)
            & ~df["year"].isin(EXCLUDED_YEARS)
            & ~df["TUCASEID"].isin(exclude_case_ids))
    return encode_frame(df.loc[keep].reset_index(drop=True))


def train_arrays(arm: str, base_cond: IntArr, base_sched: IntArr,
                 base_weight: FloatArr) -> tuple[IntArr, IntArr, FloatArr]:
    """arm の学習データ（条件・系列・重み）を返す

    Args:
        arm: DATA_ARMS のキー
        base_cond: base の学習分割の条件インデックス, (3363, 3)
        base_sched: base の学習分割の活動スケジュール, (3363, 96)
        base_weight: base の学習分割の調査ウェイト, (3363,)

    Returns:
        (条件インデックス (N, 3), 活動スケジュール (N, 96), 調査ウェイト (N,))

    Raises:
        ValueError: DATA_ARMS に無い名前のとき
        FileNotFoundError: arm = years で複数年のデータセットが無いとき
    """
    check_arm(arm)
    if arm == "base":
        return base_cond, base_sched, base_weight
    if arm in FRACTIONS:
        rows = frac_rows(len(base_sched), FRACTIONS[arm])
        return base_cond[rows], base_sched[rows], base_weight[rows]
    return load_multiyear_train(val_case_ids())
