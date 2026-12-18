"""
ablation_table.py
=================
第二段階のアブレーション（docs/Stage2_ablation_plan.md、2026-12-18）の表を、保存済みの出力から作る。
論文の表 tab:ablation と同じ 4 列（TABLE_METRICS）と、1 日の活動のつながりの残りの 3 尺度（SEQ_METRICS、
表 tab:main の列と同じ定義）を、条件ごとに種 42〜46 の最小〜最大で出す。新しい学習・採点はしない。

読むもの（{stem} = Row.head + Row.variant + _seed{種}_all）:
    data/processed/aggregates/{stem}.csv     採点（rate_mae・exact_mae・sequence の 4 尺度）
    outputs/generated/{stem}_rates.npz        評価のプールの時刻別行動者率 (28, 12, 96)（Rare / floor）
    sc.st.load_stula_targets()                A*・教師の分散 V (28, 12, 96)

| 列 | 出どころ |
| --- | --- |
| MAE (pt) | 採点 CSV の slot_rate / rate_mae / in-teacher |
| Rare / floor | rates.npz と A* から floor_ratios の floor_rare（p08_page_data と同じ式） |
| Daily part. MAE (pt) | 採点 CSV の daily_participation / exact_mae / all |
| Switches | 採点 CSV の sequence / switch_mean / all |
| 1-slot ratio | 採点 CSV の sequence / single_slot_ratio / all（1 スロットで終わる割合） |
| Next-activity JSD | 採点 CSV の sequence / bigram_jsd / all（つぎの活動の JSD） |
| Wrap mismatch | 採点 CSV の sequence / wrap_closure_rate / all（始めと終わりの不一致） |

★eval_overview（と、それを読む p08_page_data）は import しない。書いた時点（2026-12-18）では、
  make_eval_pools.ARMS にラベルの無い Arm（gan_minimal_adamw_*）があり、eval_overview が import の時点で止まったため。
  同じ日に ARMS の GAN を gan_minimal_adamw_final に差し替えて直したが、この表は依存を増やさないためにそのままにしてある。
  CSV の引き方と床の式は、それぞれ eval_overview.lookup・p08_page_data.floor_cells / floor_ratios と同じにしてある。

データフロー:

```mermaid
flowchart TD
    ROWS["ROWS × SEEDS<br/>stem = row.head + row.variant + _seed{s}_all"] --> CSV["load_scores(csv_path)<br/>mask_name = all の行"]
    CSV --> LK["lookup(scores, statistic, metric, eval_kind)<br/>rate_mae・exact_mae・sequence の 4 尺度"]
    ROWS --> NPZ["np.load(rates_path)['rates']<br/>rates (28, 12, 96)"]
    TGT["sc.st.load_stula_targets()<br/>a_star・var_t (28, 12, 96)"] --> FC["floor_cells(tgt)<br/>floor_cell (28, 12, 96)"]
    NPZ --> FR["floor_rare(rates, a_star, floor_cell)"]
    FC --> FR
    LK --> SV["seed_values(row, seed, tgt, floor_cell)"]
    FR --> SV
    SV --> SUM["summarize_row(row, tgt, floor_cell)<br/>種の最小・最大（欠けた種は数える）"]
    SUM --> OUT["format_table(results, TABLE_METRICS)・format_table(results, SEQ_METRICS)<br/>Markdown の表 2 つ"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/ablation_table.py
    .venv/bin/python src/models/Stage2_Common/ablation_table.py --csv outputs/ablation_table.csv
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]

FloatArr = npt.NDArray[np.float64]

REPO = Path(__file__).resolve().parents[3]
SCORE_DIR = REPO / "data" / "processed" / "aggregates"
RATES_DIR = REPO / "outputs" / "generated"
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
RARE_MAX = 0.001                  # 「小さいセル」: 群 × 活動の A* の 1 日平均が 0.1% 以下（p08_page_data と同じ）

HEAD_ATTN = "stage2_common_attn_lstm_additive_h64_wd0.01"             # 注意つき LSTM（Stage 1 あり）
HEAD_SCRATCH = "stage2_common_attn_lstm_scratch_additive_h64_wd0.01"  # A4 第一段階なし
HEAD_LSTM = "stage2_common_lstm_time_learned_h64_wd0.01"              # A5 注意なし
PROPOSED_VARIANT = "_lam0.01_wvar0.001_prate_gnb0.3_cpu"              # 提案手法（ω 式 11・式 9・GNB α = 0.3）


@dataclasses.dataclass(frozen=True)
class Row:
    """表の 1 行（1 つの条件）

    Attributes:
        key: 計画書の条件の名前（proposed・A1〜A5・fixed・ref）
        label: 表に出す名前（論文の表 tab:ablation の書き方）
        change: 提案手法から変えた要素
        head: 保存名の頭（モデルと Stage 1 の印まで）
        variant: 保存名の変種（stage2_common.Stage2Settings.variant_tag の出力。Pre-trained は ""）
        run: 保存名の末尾（Fine-tuned は "all"、Pre-trained は "zeroshot"）
    """

    key: str
    label: str
    change: str
    head: str
    variant: str
    run: str = "all"


ROWS: tuple[Row, ...] = (
    Row("proposed", "Proposed", "—", HEAD_ATTN, PROPOSED_VARIANT),
    Row("A1", "Eq. (7)", "集計量を式 7 に", HEAD_ATTN, "_lam0.01_wvar0.001_gnb0.3_cpu"),
    Row("A2", "ω = 1", "ω を 1 に", HEAD_ATTN, "_lam0.01_prate_gnb0.3_cpu"),
    Row("A3", "λ = 0", "事前学習損失を外す", HEAD_ATTN, "_lam0_wvar0.001_prate_cpu"),
    Row("A4", "No Stage 1", "第一段階なし", HEAD_SCRATCH, PROPOSED_VARIANT),
    Row("A5", "No attention", "注意なし（LSTM）", HEAD_LSTM, PROPOSED_VARIANT),
    Row("fixed0.01", "λ = 0.01 (fixed)", "λ の決め方（固定 0.01）", HEAD_ATTN, "_lam0.01_wvar0.001_prate_cpu"),
    Row("fixed0.001", "λ = 0.001 (fixed)", "λ の決め方（固定 0.001）", HEAD_ATTN, "_lam0.001_wvar0.001_prate_cpu"),
    # 今の表の 2 行（複数の要素を同時に外している）。A2・A3 と並べて比べるための参考
    Row("ref_omega1", "ω = 1 (old)", "ω と集計量の 2 つ", HEAD_ATTN, "_lam0.01_gnb0.3_cpu"),
    Row("ref_lam0", "λ = 0 (old)", "λ・ω・集計量の 3 つ", HEAD_ATTN, "_lam0_cpu"),
)
TABLE_METRICS: tuple[str, ...] = ("mae_pt", "rare_floor", "daily_mae_pt", "switches")   # 表 tab:ablation の 4 列
SEQ_METRICS: tuple[str, ...] = ("single_slot", "bigram_jsd", "wrap_mismatch")         # 1 日のつながりの残り 3 尺度
METRICS: tuple[str, ...] = TABLE_METRICS + SEQ_METRICS
METRIC_LABELS: dict[str, str] = {"mae_pt": "MAE (pt)", "rare_floor": "Rare / floor",
                                 "daily_mae_pt": "Daily part. MAE (pt)", "switches": "Switches",
                                 "single_slot": "1-slot ratio", "bigram_jsd": "Next-activity JSD",
                                 "wrap_mismatch": "Wrap mismatch"}
# 表に出す小数の桁（論文の表 tab:main・tab:ablation と同じ）
METRIC_DIGITS: dict[str, int] = {"mae_pt": 2, "rare_floor": 2, "daily_mae_pt": 2, "switches": 2,
                                 "single_slot": 3, "bigram_jsd": 4, "wrap_mismatch": 3}


def stem_of(row: Row, seed: int) -> str:
    """保存名（拡張子なし）。例: stage2_common_attn_lstm_additive_h64_wd0.01_lam0_cpu_seed42_all"""
    return f"{row.head}{row.variant}_seed{seed}_{row.run}"


def load_scores(path: Path) -> pd.DataFrame:
    """採点 CSV を読み、28 群すべてを教師にした行（mask_name = all）だけを残す（eval_overview.load_scores と同じ）

    Raises:
        FileNotFoundError: CSV が無いとき
    """
    if not path.exists():
        raise FileNotFoundError(f"採点 CSV が無い: {path}")
    df = pd.read_csv(path)
    return df.loc[df["mask_name"] == "all"].reset_index(drop=True)


def lookup(scores: pd.DataFrame, statistic: str, metric: str, eval_kind: str, mask: str = "12act") -> float:
    """採点 CSV から値を 1 つ引く（eval_overview.lookup と同じ）

    Raises:
        ValueError: 当てはまる行がちょうど 1 つでないとき
    """
    hit = scores.loc[(scores["statistic"] == statistic) & (scores["metric"] == metric)
                     & (scores["eval_kind"] == eval_kind) & (scores["mask"] == mask), "value"]
    if len(hit) != 1:
        raise ValueError(f"{statistic}/{metric}/{eval_kind}/{mask} の行が {len(hit)} 個（1 個のはず）")
    return float(hit.iloc[0])


def floor_cells(tgt: dict[str, Any]) -> FloatArr:
    """教師の標本誤差の床（セルごと、比）。p08_page_data.floor_cells と同じ式

    Note:
        床 = sqrt(2 (V + A*(1 − A*) / M) / π)。教師の標本誤差 V と、評価のプール（1 群 M = sc.EVAL_N 人）の
        標本誤差を足した分散の正規分布で、|誤差| の期待値を近似したもの

    Returns:
        (28, 12, 96)
    """
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    var_t = np.asarray(tgt["group_rates_var"], dtype=np.float64)
    return np.sqrt(2.0 * (var_t + a_star * (1.0 - a_star) / sc.EVAL_N) / np.pi)


def floor_rare(rates: FloatArr, a_star: FloatArr, floor_cell: FloatArr) -> float:
    """小さいセル（群 × 活動の A* の 1 日平均が RARE_MAX 以下）の「MAE ÷ 床」の中央値

    p08_page_data.floor_ratios の floor_rare と同じ値。

    Args:
        rates: 生成の時刻別行動者率 (28, 12, 96)
        a_star: 教師 (28, 12, 96)
        floor_cell: floor_cells の出力 (28, 12, 96)

    Returns:
        中央値
    """
    mae_dc = np.nanmean(np.abs(rates - a_star), axis=2)          # (28, 12)
    ratio = (mae_dc / np.nanmean(floor_cell, axis=2)).ravel()
    rare = (np.nanmean(a_star, axis=2) <= RARE_MAX).ravel()
    return float(np.nanmedian(ratio[rare]))


def seed_values(row: Row, seed: int, tgt: dict[str, Any], floor_cell: FloatArr) -> dict[str, float]:
    """1 つの条件・種の 4 列の値

    Args:
        row: 条件
        seed: 種
        tgt: sc.st.load_stula_targets() の出力
        floor_cell: floor_cells の出力

    Returns:
        METRICS をキーにした値（MAE は pt に直す）

    Raises:
        FileNotFoundError: 採点 CSV か行動者率の npz が無いとき
    """
    stem = stem_of(row, seed)
    scores = load_scores(SCORE_DIR / f"{stem}.csv")
    npz_path = RATES_DIR / f"{stem}_rates.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"行動者率の npz が無い: {npz_path}")
    with np.load(npz_path) as z:
        rates = np.asarray(z["rates"], dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    return {
        "mae_pt": 100.0 * lookup(scores, "slot_rate", "rate_mae", "in-teacher"),
        "rare_floor": floor_rare(rates, a_star, floor_cell),
        "daily_mae_pt": 100.0 * lookup(scores, "daily_participation", "exact_mae", "all"),
        "switches": lookup(scores, "sequence", "switch_mean", "all"),
        "single_slot": lookup(scores, "sequence", "single_slot_ratio", "all"),
        "bigram_jsd": lookup(scores, "sequence", "bigram_jsd", "all"),
        "wrap_mismatch": lookup(scores, "sequence", "wrap_closure_rate", "all"),
    }


def summarize_row(row: Row, tgt: dict[str, Any], floor_cell: FloatArr) -> dict[str, Any]:
    """1 つの条件の、種ごとの値と最小・最大

    出力が無い種は飛ばし、n_seeds に数えない（新しい条件の実行が終わる前でも表を作れるようにする）。

    Returns:
        n_seeds（値のある種の数）、missing（欠けた種）、METRICS ごとの {"min", "max", "seeds"}
    """
    per_seed: dict[str, list[float]] = {m: [] for m in METRICS}
    missing: list[int] = []
    for seed in SEEDS:
        try:
            values = seed_values(row, seed, tgt, floor_cell)
        except FileNotFoundError:
            missing.append(seed)
            continue
        for m in METRICS:
            per_seed[m].append(values[m])
    out: dict[str, Any] = {"n_seeds": len(SEEDS) - len(missing), "missing": missing}
    for m in METRICS:
        vals = per_seed[m]
        out[m] = {"min": min(vals), "max": max(vals), "seeds": vals} if vals else None
    return out


def format_range(stat: dict[str, Any] | None, digits: int) -> str:
    """最小〜最大の文字列

    Args:
        stat: summarize_row の 1 列（{"min", "max", "seeds"}）。値が無ければ None
        digits: 小数の桁（METRIC_DIGITS の値）

    Returns:
        例 "0.88–0.99"。stat が None なら "未実施"
    """
    if stat is None:
        return "未実施"
    return f"{stat['min']:.{digits}f}–{stat['max']:.{digits}f}"


def format_table(results: dict[str, dict[str, Any]], metrics: tuple[str, ...],
                 rows: tuple[Row, ...] = ROWS) -> str:
    """Markdown の表（行は rows の順）

    Args:
        results: summarize_row の出力を Row.key で引く辞書
        metrics: 列に出す指標（TABLE_METRICS か SEQ_METRICS）
        rows: 表の行, default=ROWS

    Returns:
        Markdown の表の文字列
    """
    header = ["条件", "表の名前", "変えた要素", *[METRIC_LABELS[m] for m in metrics], "種の数"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        res = results[row.key]
        cells = [row.key, row.label, row.change, *[format_range(res[m], METRIC_DIGITS[m]) for m in metrics],
                 str(res["n_seeds"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def to_frame(results: dict[str, dict[str, Any]], rows: tuple[Row, ...] = ROWS) -> pd.DataFrame:
    """種ごとの値の縦持ちの表（key・seed_index・metric・value、行は rows の順）"""
    records: list[dict[str, Any]] = []
    for row in rows:
        for m in METRICS:
            stat = results[row.key][m]
            if stat is None:
                continue
            for i, v in enumerate(stat["seeds"]):
                records.append({"key": row.key, "label": row.label, "seed_index": i, "metric": m, "value": v})
    return pd.DataFrame.from_records(records)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="第二段階のアブレーションの表（種 42〜46 の最小〜最大）")
    ap.add_argument("--csv", type=Path, default=None, help="種ごとの値を書き出す CSV（省略すると書かない）")
    args = ap.parse_args()

    tgt = sc.st.load_stula_targets()
    floor_cell = floor_cells(tgt)
    results = {row.key: summarize_row(row, tgt, floor_cell) for row in ROWS}
    print("表 tab:ablation の 4 列")
    print(format_table(results, TABLE_METRICS))
    print("\n1 日の活動のつながりの残り 3 尺度（表 tab:main と同じ定義）")
    print(format_table(results, SEQ_METRICS))
    for row in ROWS:
        if results[row.key]["missing"]:
            print(f"[欠け] {row.key}: 種 {results[row.key]['missing']}（{stem_of(row, results[row.key]['missing'][0])} ほか）")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        to_frame(results).to_csv(args.csv, index=False)
        print(f"書いた: {args.csv}")


if __name__ == "__main__":
    main()
