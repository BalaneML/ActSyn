"""
gnb_model_table.py
==================
λ の勾配比（GNB、λ_t = α‖g_agg‖ / ‖g_pre‖、α = 0.3）のアブレーションを、VAE・GAN・LSTM・GRU のそれぞれで
表にする（2026-12-18、計画: docs/Stage2_gnb_model_ablation.md）。

損失は提案手法と同じ ω（式 11、σ₀ = 0.001）＋式 9 の集計量にそろえ、λ の決め方だけを替える。
モデルごとに次の 5 行を並べ、比べる相手は同じモデルの GNB の行:

| key の末尾 | 条件 | 保存名の変種 |
| --- | --- | --- |
| pre | Pre-trained（Stage 1 のみ） | ""（run = zeroshot） |
| base | 今の比較列（λ 0.01・ω = 1・式 7） | _lam0.01_cpu |
| fixed0.01 | ω・式 9・λ 固定 0.01 | _lam0.01_wvar0.001_prate_cpu |
| fixed0.001 | ω・式 9・λ 固定 0.001 | _lam0.001_wvar0.001_prate_cpu |
| gnb | ω・式 9・GNB α 0.3 | _lam0.01_wvar0.001_prate_gnb0.3_cpu |

指標と値の取り方は ablation_table.py と同じ（ablation_table.summarize_row をそのまま使う）。
太字は、同じモデルの GNB の行と 5 種の範囲（最小〜最大）が重ならない値。

```mermaid
flowchart LR
    MH["MODEL_HEADS<br/>モデル → 保存名の頭"] --> MR["model_rows(model, head)<br/>5 つの at.Row"]
    MR --> SR["at.summarize_row(row, tgt, floor_cell)<br/>種ごとの値と最小・最大"]
    SR --> BO["bold_against_gnb(results, rows, metrics)<br/>GNB と範囲が重ならない値を太字"]
    BO --> TB["format_model_table(...)<br/>Markdown の表"]
    SR --> CSV["at.to_frame(results, rows)<br/>outputs/ablation/gnb_model_table_seeds.csv"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/gnb_model_table.py
    .venv/bin/python src/models/Stage2_Common/gnb_model_table.py --csv outputs/ablation/gnb_model_table_seeds.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_table as at  # noqa: E402  # pyright: ignore[reportMissingImports]

sc = at.sc

# モデルの表示名 → 保存名の頭（モデルと Stage 1 の印まで）
MODEL_HEADS: dict[str, str] = {
    "VAE": "stage2_common_vae_minimal_z16_h222_wd0.01",
    "GAN": "stage2_common_gan_minimal_adamw_final_z16_h222",
    "LSTM": "stage2_common_lstm_time_learned_h64_wd0.01",
    "GRU": "stage2_common_gru_minimal_time_learned_h64_wd0.01",
}
OMEGA_PROB = "_wvar0.001_prate"   # ω（式 11、σ₀ = 0.001）と式 9 の集計量の印


def model_rows(model: str, head: str) -> tuple[at.Row, ...]:
    """1 つのモデルの 5 行（Pre-trained・今の比較列・固定 0.01・固定 0.001・GNB）

    Args:
        model: 表示名（VAE・GAN・LSTM・GRU）
        head: 保存名の頭

    Returns:
        at.Row の tuple。key は "{model}_{pre,base,fixed0.01,fixed0.001,gnb}"
    """
    return (
        at.Row(f"{model}_pre", "Pre-trained", "Stage 1 のみ", head, "", run="zeroshot"),
        at.Row(f"{model}_base", "λ 0.01, ω = 1, Eq. (7)", "今の比較列", head, "_lam0.01_cpu"),
        at.Row(f"{model}_fixed0.01", "λ = 0.01 (fixed)", "λ を固定 0.01", head, f"_lam0.01{OMEGA_PROB}_cpu"),
        at.Row(f"{model}_fixed0.001", "λ = 0.001 (fixed)", "λ を固定 0.001", head, f"_lam0.001{OMEGA_PROB}_cpu"),
        at.Row(f"{model}_gnb", "GNB α = 0.3", "—", head, f"_lam0.01{OMEGA_PROB}_gnb0.3_cpu"),
    )


ROWS: tuple[at.Row, ...] = tuple(r for m, h in MODEL_HEADS.items() for r in model_rows(m, h))


def overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """2 つの範囲（{"min", "max"}）が重なるか。丸める前の値で比べる"""
    return not (a["min"] > b["max"] or a["max"] < b["min"])


def format_model_table(results: dict[str, dict[str, Any]], metrics: tuple[str, ...]) -> str:
    """Markdown の表。同じモデルの GNB の行と範囲が重ならない値を太字にする

    Args:
        results: at.summarize_row の出力を Row.key で引く辞書
        metrics: 列に出す指標（at.TABLE_METRICS か at.SEQ_METRICS）

    Returns:
        Markdown の表の文字列
    """
    header = ["モデル", "条件", *[at.METRIC_LABELS[m] for m in metrics], "種の数"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in ROWS:
        model = row.key.split("_", 1)[0]
        gnb = results[f"{model}_gnb"]
        cells = [model, row.label]
        for m in metrics:
            text = at.format_range(results[row.key][m], at.METRIC_DIGITS[m])
            mine, ref = results[row.key][m], gnb[m]
            if row.key != f"{model}_gnb" and mine is not None and ref is not None and not overlaps(mine, ref):
                text = f"**{text}**"
            cells.append(text)
        cells.append(str(results[row.key]["n_seeds"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """CLI"""
    ap = argparse.ArgumentParser(description="GNB のモデル別アブレーションの表（種 42〜46 の最小〜最大）")
    ap.add_argument("--csv", type=Path, default=None, help="種ごとの値を書き出す CSV（省略すると書かない）")
    args = ap.parse_args()

    tgt = sc.st.load_stula_targets()
    floor_cell = at.floor_cells(tgt)
    results = {row.key: at.summarize_row(row, tgt, floor_cell) for row in ROWS}
    print("表 tab:ablation と同じ 4 列（太字 = 同じモデルの GNB と範囲が重ならない）")
    print(format_model_table(results, at.TABLE_METRICS))
    print("\n1 日の活動のつながりの残り 3 尺度")
    print(format_model_table(results, at.SEQ_METRICS))
    for row in ROWS:
        missing = results[row.key]["missing"]
        if missing:
            print(f"[欠け] {row.key}: 種 {missing}（{at.stem_of(row, missing[0])} ほか）")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        at.to_frame(results, ROWS).to_csv(args.csv, index=False)
        print(f"書いた: {args.csv}")


if __name__ == "__main__":
    main()
