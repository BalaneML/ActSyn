"""
data_amount_eval.py
===================
データ量の実験（2026-12-07）の評価：少ない活動の適合は、ATUS の量を増やすと良くなるか（LSTM）

arm（GRU_Aggregate/data_arms.py）ごと・種ごとに、Pre-trained（E0）と Fine-tuned（E1）の評価のプールの
時刻別行動者率（stage2_common が書いた *_rates.npz、群あたり EVAL_N 本）から、次の指標を出す（計画書 §3、結果を見る前に固定）。

    M1  全国曲線の wMAPE（us_jp_gap.curve_errors_from_rates。群を日本の推定人口で畳む）
    M2  群ごとの誤差の「形」: e − mean_t(e) の |·| の 96 スロット平均（pt）の 28 群中央値
    M3  群ごとの誤差の「水準」: |mean_t(e)|（pt）の 28 群中央値
    M4  行動者の少ない群（base の学習分割でボランティアをした人が LOW_DOER_MAX 人以下）の MAE ÷ 床 の中央値
    G1  守るもの: rate_mse（12 分類）・switch_mean・bigram_jsd（採点 CSV の値）
    G2  Stage 1 の val の交差エントロピーと最良 epoch（Pre-trained の ckpt の config）

e = (生成 − A*) × 100（pt）、群 d・活動 c ごとに 96 スロットの系列。MAE = mean_t |e| なので、
M2 と M3 はそれぞれ MAE のうち「時刻の形のずれ」と「1 日の総量のずれ」を表す（M3 ≤ MAE ≤ M2 + M3）。
床は eval_overview.group_rate_fit と同じ式: √(2(V + A*(1 − A*)/M)/π)、V は教師の標本誤差の分散、M = EVAL_N。

```mermaid
flowchart LR
    RN["rates_file(arm, seed, stage)<br/>*_rates.npz (28, 12, 96)"] --> M1["ujg.curve_errors_from_rates<br/>M1"]
    RN --> DEC["level_shape(rates, a_star)<br/>M2・M3"]
    RN --> M4["low_doer_ratio(rates, a_star, floor)<br/>M4"]
    CSV["score_file(arm, seed, stage)<br/>採点 CSV"] --> G1["guard_metrics<br/>G1"]
    CK["ls2.stage1_ckpt(seed, lstm, arm)"] --> G2["stage1_metrics<br/>G2"]
    M1 --> TBL["collect() → summary()"]
    DEC --> TBL
    M4 --> TBL
    G1 --> TBL
    G2 --> TBL
```

使い方:
    .venv/bin/python src/models/Stage2_Common/data_amount_eval.py
    .venv/bin/python src/models/Stage2_Common/data_amount_eval.py --arms base frac25 frac50 --seeds 42 43 44
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]
import us_jp_gap as ujg  # noqa: E402  # pyright: ignore[reportMissingImports]

FloatArr = npt.NDArray[np.float64]

ls2: Any = sc._load("lstm_stage2_agg", sc.LSTM_DIR / "stage2_agg.py")
da: Any = sc.gm.da

# arm → 共通の Stage 2 の登録名
ARM_MODELS: dict[str, str] = {"base": "lstm", "frac25": "lstm_datafrac25", "frac50": "lstm_datafrac50",
                              "years": "lstm_datayears"}
STAGES: dict[str, tuple[str, str]] = {"pre": ("", "zeroshot"), "fine": ("_lam0.01_cpu", "all")}   # (変種の印, run)
FOCUS: tuple[str, ...] = ("VOLUNTEER", "SPORTS", "SHOPPING")    # 少ない活動（A* の全国平均 0.11%・0.71%・1.45%）
LOW_DOER_ACT = "VOLUNTEER"
LOW_DOER_MAX = 3                                                # この人数以下の群を「行動者の少ない群」とする
GUARD_METRICS: tuple[str, ...] = ("rate_mse", "switch_mean", "bigram_jsd")
OUT_CSV = sc.REPO_ROOT / "outputs" / "data_amount" / "data_amount_metrics.csv"


def stem_of(arm: str, seed: int, stage: str) -> str:
    """stage2_common.stem と同じ保存名（例: stage2_common_lstm_datafrac25_time_learned_h64_wd0.01_lam0.01_cpu_seed43_all）"""
    variant, run_ = STAGES[stage]
    return f"{sc.STEM_HEAD}_{ARM_MODELS[arm]}{ls2.stage1_tag()}{variant}_seed{seed}_{run_}"


def rates_file(arm: str, seed: int, stage: str) -> Path:
    """評価のプールの時刻別行動者率の npz"""
    return sc.RATES_DIR / f"{stem_of(arm, seed, stage)}_rates.npz"


def score_file(arm: str, seed: int, stage: str) -> Path:
    """採点の CSV"""
    return sc.OUT_DIR / f"{stem_of(arm, seed, stage)}.csv"


def level_shape(rates: FloatArr, a_star: FloatArr) -> tuple[FloatArr, FloatArr, FloatArr]:
    """群 × 活動ごとの MAE を、水準（1 日の総量のずれ）と形（時刻の形のずれ）に分ける

    Args:
        rates: 生成の時刻別行動者率, (28, 12, 96)
        a_star: 教師 A*, (28, 12, 96)

    Returns:
        (mae, level, shape)。どれも pt, (28, 12)。level = |mean_t e|、shape = mean_t |e − mean_t e|
    """
    e = 100.0 * (rates - a_star)
    mean_t = np.nanmean(e, axis=2, keepdims=True)
    mae = np.nanmean(np.abs(e), axis=2)
    level = np.abs(mean_t[..., 0])
    shape = np.nanmean(np.abs(e - mean_t), axis=2)
    return mae, level, shape


def floor_pt(a_star: FloatArr, var_t: FloatArr, m: int) -> FloatArr:
    """群 × 活動ごとの MAE の床（pt）。eval_overview.group_rate_fit と同じ式をスロットで平均する

    Args:
        a_star: 教師 A*, (28, 12, 96)
        var_t: 教師の標本誤差の分散, (28, 12, 96)
        m: 評価のプールの群あたりの本数

    Returns:
        床, (28, 12)
    """
    cell = np.sqrt(2.0 * (var_t + a_star * (1.0 - a_star) / m) / np.pi)
    return 100.0 * np.nanmean(cell, axis=2)


def low_doer_groups() -> npt.NDArray[np.int64]:
    """base の学習分割で LOW_DOER_ACT をした人が LOW_DOER_MAX 人以下の群の番号（arm によらず固定）"""
    train, _ = sc.gm.load_split("base")
    d = sc.sm.cond_to_d(train.cond_idx)
    c = int(sc.st.Common[LOW_DOER_ACT])
    doers = np.bincount(d[(train.sched == c).any(axis=1)], minlength=sc.sm.D_GROUPS)
    return np.flatnonzero(doers <= LOW_DOER_MAX).astype(np.int64)


def guard_metrics(path: Path) -> dict[str, float]:
    """採点 CSV から G1 の値を取る（mask_name = all。rate_mse は 12 分類の行）"""
    df = pd.read_csv(path)
    df = df.loc[(df["mask_name"] == "all") & df["metric"].isin(GUARD_METRICS)]
    df = df.loc[(df["metric"] != "rate_mse") | (df["mask"] == "12act")]
    out = {str(k): float(v) for k, v in zip(df["metric"], df["value"])}
    assert set(out) == set(GUARD_METRICS), f"{path.name}: {sorted(out)}"
    return out


def stage1_metrics(arm: str, seed: int) -> dict[str, float]:
    """Pre-trained の ckpt の config から、val の交差エントロピーと最良 epoch を取る"""
    cfg = torch.load(ls2.stage1_ckpt(seed, "lstm", arm), map_location="cpu", weights_only=False)["config"]
    return {"stage1_best_val": float(cfg["best_val"]), "stage1_best_epoch": float(cfg["best_epoch"])}


def collect(arms: list[str], seeds: list[int]) -> pd.DataFrame:
    """arm × 種 × 段階の指標を縦持ちで集める（ファイルが無い組は飛ばして印字する）

    Returns:
        列 arm・seed・stage・metric・value の DataFrame
    """
    tgt = sc.st.load_stula_targets()
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    floor = floor_pt(a_star, np.asarray(tgt["group_rates_var"], dtype=np.float64), sc.EVAL_N)
    low = low_doer_groups()
    names = [c.name for c in sc.st.Common]
    rows: list[dict[str, Any]] = []
    for arm in arms:
        for seed in seeds:
            for stage in STAGES:
                rp, cp = rates_file(arm, seed, stage), score_file(arm, seed, stage)
                if not (rp.exists() and cp.exists()):
                    print(f"[skip] {arm} 種 {seed} {stage}: {rp.name} か {cp.name} が無い")
                    continue
                rates = np.load(rp)["rates"].astype(np.float64)
                vals: dict[str, float] = {}
                curve = ujg.curve_errors_from_rates(rates, tgt)
                mae, level, shape = level_shape(rates, a_star)
                for act in FOCUS:
                    c = names.index(act)
                    vals[f"M1_wmape_{act}"] = curve[f"curve_wmape_{act}"]
                    vals[f"M1_bias_pt_{act}"] = curve[f"curve_bias_pt_{act}"]
                    vals[f"M2_shape_pt_{act}"] = float(np.median(shape[:, c]))
                    vals[f"M3_level_pt_{act}"] = float(np.median(level[:, c]))
                    vals[f"mae_over_floor_{act}"] = float(np.median(mae[:, c] / floor[:, c]))
                c = names.index(LOW_DOER_ACT)
                vals[f"M4_low_doer_mae_over_floor_{LOW_DOER_ACT}"] = float(np.median(mae[low, c] / floor[low, c]))
                vals["M1_wmape_all"] = curve["curve_wmape_all"]
                vals.update({f"G1_{k}": v for k, v in guard_metrics(cp).items()})
                if stage == "pre":
                    vals.update({f"G2_{k}": v for k, v in stage1_metrics(arm, seed).items()})
                rows += [{"arm": arm, "seed": seed, "stage": stage, "metric": k, "value": v} for k, v in vals.items()]
    return pd.DataFrame(rows)


def summary(long: pd.DataFrame) -> pd.DataFrame:
    """指標 × arm の種の中央値の表に、base の種の最小・最大と「差あり」の印を添える

    Note:
        判定（計画書 §3）: 種の中央値が base の種の最小〜最大の外に出たときだけ差あり（↑ = 大きい、↓ = 小さい）

    Returns:
        行が (stage, metric)、列が arm の中央値・base_min・base_max・各 arm の印
    """
    med = long.pivot_table(index=["stage", "metric"], columns="arm", values="value", aggfunc="median")
    base = long.loc[long["arm"] == "base"].groupby(["stage", "metric"])["value"]
    med["base_min"], med["base_max"] = base.min(), base.max()
    for arm in [a for a in ARM_MODELS if a in med.columns and a != "base"]:
        med[f"{arm}_vs_base"] = np.where(med[arm] > med["base_max"], "↑",
                                         np.where(med[arm] < med["base_min"], "↓", ""))
    return med


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="データ量の実験の評価（LSTM）")
    ap.add_argument("--arms", nargs="+", choices=tuple(ARM_MODELS), default=list(ARM_MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()
    long = collect(args.arms, args.seeds)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT_CSV, index=False)
    print(f"書いた: {OUT_CSV}（{len(long)} 行）")
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.float_format", "{:.4g}".format):
        print(summary(long))


if __name__ == "__main__":
    main()
