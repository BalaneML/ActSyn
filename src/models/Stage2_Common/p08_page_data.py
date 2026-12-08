"""
p08_page_data.py
================
P08 Gradient Norm Balancing（GNB）の解説ページ docs/P08_gnb_explainer.html に載せる数値を、保存済みの出力から集める
（2026-12-08）。新しい学習・採点はしない

読むもの（{stem} = HEAD + Arm.suffix（{s} に種）、種は SEEDS）:
    data/processed/aggregates/{stem}.csv       採点（rate_mse・switch_mean・bigram_jsd・exact_mae）
    outputs/generated/{stem}_rates.npz          評価のプールの時刻別行動者率 (28, 12, 96)（÷床・ボランティアの wMAPE）
    outputs/checkpoints/{stem}/history.csv      1 step ごとの記録（lam・tug_ratio・tug_cos・clip_norm）
    data/processed/atus2024/...dataset.csv      ATUS 平日の実データ（ガードレールの中心にする切り替え回数）

データフロー:

```mermaid
flowchart TD
    ARMS["ARMS × SEEDS<br/>stem = HEAD + arm.suffix"] --> SC["eo.load_scores(csv) → eo.lookup(...)<br/>rate_mse・switch_mean・bigram_jsd・exact_mae"]
    ARMS --> RT["np.load(npz)['rates']<br/>rates (28, 12, 96)"]
    TGT["sc.st.load_stula_targets()<br/>a_star・var_t (28, 12, 96)"] --> FL["floor_cell = sqrt(2(var_t + a_star(1 − a_star)/sc.EVAL_N)/π)"]
    RT --> FR["floor_ratios(rates, a_star, floor_cell)<br/>floor_all・floor_rare"]
    FL --> FR
    RT --> CE["ujg.curve_errors_from_rates(rates, tgt)<br/>curve_wmape_VOLUNTEER"]
    TGT --> CE
    SC --> SUM["summarize(values)<br/>種の平均・最小・最大"]
    FR --> SUM
    CE --> SUM
    ARMS --> HI["load_history(stem)"]
    HI --> LT["lambda_trajectory(arm)<br/>lam の中央値・最小・最大（TRAJ_EVERY step ごと）"]
    HI --> HS["history_stats(arm)<br/>後半の lam・tug_ratio・tug_cos、全 step の tug_ratio、clip_frac"]
    ATUS["sc.sm.load_data()"] --> REF["atus_switch_mean()"]
    SUM --> PL["build_payload()"]
    LT --> PL
    HS --> PL
    REF --> PL
    PL --> OUT["inject_json(html_path, payload)<br/>script id = p08-data の中身を差し替え"]
```

使い方:
    .venv/bin/python src/models/Stage2_Common/p08_page_data.py --html src/models/Stage2_Common/docs/P08_gnb_explainer.html
    .venv/bin/python src/models/Stage2_Common/p08_page_data.py            # JSON を標準出力へ
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_overview as eo  # noqa: E402  # pyright: ignore[reportMissingImports]
import stage2_common as sc  # noqa: E402  # pyright: ignore[reportMissingImports]
import us_jp_gap as ujg  # noqa: E402  # pyright: ignore[reportMissingImports]

FloatArr = npt.NDArray[np.float64]

REPO = Path(__file__).resolve().parents[3]
HEAD = "stage2_common_attn_lstm_additive_h64_wd0.01"     # Attn-LSTM（additive、H 64、Stage 1 の wd 0.01）
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
LATE_STEPS = (501, 1000)          # 後半の窓（λ_t が落ち着いた後）
TRAJ_EVERY = 10                   # λ_t の推移を間引く間隔（step）
RARE_MAX = 0.001                  # 「小さいセル」: 群 × 活動の A* の 1 日平均が 0.1% 以下
GUARD_SWITCH_REL = 0.2            # ガードレール: 切り替え回数が ATUS の ±20% 以内
GUARD_BIGRAM_MAX = 0.01           # ガードレール: bigram_jsd ≤ 0.01

# 他モデルの tug_ratio（全 step の中央値、λ = 0.01、種 42）。docs/Stage2_common_results.md §1 の表から転記
OTHER_MODELS: tuple[dict[str, Any], ...] = (
    {"model": "LSTM", "tug_ratio": 0.33, "rate_mse_change": "−93%"},
    {"model": "GAN（最終 epoch から）", "tug_ratio": 1.50, "rate_mse_change": "−51%"},
    {"model": "DDPM（幅 32、学習率 1e-4）", "tug_ratio": 1.99, "rate_mse_change": "−21%"},
    {"model": "VAE", "tug_ratio": 31.6, "rate_mse_change": "−24%"},
)


@dataclasses.dataclass(frozen=True)
class Arm:
    """比べる条件 1 つ

    Attributes:
        key: ページの中で使う名前
        label: 表と図に出す名前
        family: L_agg の形（"mse" = 素の MSE、"omega" = L_agg^ω）。Pre-trained は "pre"
        kind: λ の決め方（"pre" = Stage 2 なし、"fixed" = 固定 λ、"gnb" = GNB）
        lam: 固定 λ の値（GNB と Pre-trained は None）
        alpha: GNB の α（それ以外は None）
        suffix: 保存名の HEAD より後ろ（{s} に種が入る）
    """

    key: str
    label: str
    family: str
    kind: str
    lam: float | None
    alpha: float | None
    suffix: str


ARMS: tuple[Arm, ...] = (
    Arm("pre", "Pre-trained", "pre", "pre", None, None, "_seed{s}_zeroshot"),
    Arm("mse_lam0", "固定 λ = 0", "mse", "fixed", 0.0, None, "_lam0_cpu_seed{s}_all"),
    Arm("mse_lam0.001", "固定 λ = 0.001", "mse", "fixed", 0.001, None, "_lam0.001_cpu_seed{s}_all"),
    Arm("mse_lam0.01", "固定 λ = 0.01", "mse", "fixed", 0.01, None, "_lam0.01_cpu_seed{s}_all"),
    Arm("mse_lam0.1", "固定 λ = 0.1", "mse", "fixed", 0.1, None, "_lam0.1_cpu_seed{s}_all"),
    Arm("mse_lam1", "固定 λ = 1", "mse", "fixed", 1.0, None, "_lam1_cpu_seed{s}_all"),
    Arm("mse_gnb0.1", "GNB α = 0.1", "mse", "gnb", None, 0.1, "_lam0.01_gnb0.1_cpu_seed{s}_all"),
    Arm("mse_gnb0.3", "GNB α = 0.3", "mse", "gnb", None, 0.3, "_lam0.01_gnb0.3_cpu_seed{s}_all"),
    Arm("mse_gnb1", "GNB α = 1", "mse", "gnb", None, 1.0, "_lam0.01_gnb1_cpu_seed{s}_all"),
    Arm("omega_lam0.01", "L_agg^ω 固定 λ = 0.01", "omega", "fixed", 0.01, None,
        "_lam0.01_wvar0.001_prate_cpu_seed{s}_all"),
    Arm("omega_lam0.001", "L_agg^ω 固定 λ = 0.001", "omega", "fixed", 0.001, None,
        "_lam0.001_wvar0.001_prate_cpu_seed{s}_all"),
    Arm("omega_gnb0.3", "L_agg^ω GNB α = 0.3", "omega", "gnb", None, 0.3,
        "_lam0.01_wvar0.001_prate_gnb0.3_cpu_seed{s}_all"),
)


def stem_of(arm: Arm, seed: int) -> str:
    """保存名（拡張子なし）"""
    return HEAD + arm.suffix.format(s=seed)


def floor_cells(tgt: dict[str, Any]) -> FloatArr:
    """教師の標本誤差の床（セルごと、比）。eval_overview.group_fit_table と同じ式

    Note:
        床 = sqrt(2 (V + A*(1 − A*) / M) / π)。真の率をそのまま生成するモデルでも残る |誤差| の期待値の近似で、
        教師の標本誤差 V と評価のプール（1 群 M = sc.EVAL_N 人）の標本誤差を足したもの

    Returns:
        (28, 12, 96)
    """
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    var_t = np.asarray(tgt["group_rates_var"], dtype=np.float64)
    return np.sqrt(2.0 * (var_t + a_star * (1.0 - a_star) / sc.EVAL_N) / np.pi)


def floor_ratios(rates: FloatArr, a_star: FloatArr, floor_cell: FloatArr) -> dict[str, float]:
    """群 × 活動のセルごとの「MAE ÷ 床」の中央値（全セルと小さいセル）

    Args:
        rates: 生成の時刻別行動者率 (28, 12, 96)
        a_star: 教師 (28, 12, 96)
        floor_cell: floor_cells の出力 (28, 12, 96)

    Returns:
        floor_all（全 336 セルの中央値）、floor_rare（A* の 1 日平均が RARE_MAX 以下のセルの中央値）
    """
    mae_dc = np.nanmean(np.abs(rates - a_star), axis=2)          # (28, 12)
    ratio = (mae_dc / np.nanmean(floor_cell, axis=2)).ravel()
    rare = (np.nanmean(a_star, axis=2) <= RARE_MAX).ravel()
    return {"floor_all": float(np.nanmedian(ratio)), "floor_rare": float(np.nanmedian(ratio[rare]))}


def seed_values(arm: Arm, seed: int, tgt: dict[str, Any], floor_cell: FloatArr) -> dict[str, float]:
    """1 つの条件・種の指標

    Raises:
        FileNotFoundError: 採点 CSV・行動者率の npz が無いとき
    """
    stem = stem_of(arm, seed)
    scores = eo.load_scores(REPO / "data" / "processed" / "aggregates" / f"{stem}.csv")
    npz_path = REPO / "outputs" / "generated" / f"{stem}_rates.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"行動者率の npz が無い: {npz_path}")
    rates = np.asarray(np.load(npz_path)["rates"], dtype=np.float64)
    a_star = np.asarray(tgt["group_rates_tbl"], dtype=np.float64)
    out = {
        "rate_mse": eo.lookup(scores, "slot_rate", "rate_mse", "in-teacher"),
        "switch_mean": eo.lookup(scores, "sequence", "switch_mean", "all"),
        "bigram_jsd": eo.lookup(scores, "sequence", "bigram_jsd", "all"),
        "exact_mae": eo.lookup(scores, "daily_participation", "exact_mae", "all"),
        "wmape_volunteer": ujg.curve_errors_from_rates(rates, tgt)["curve_wmape_VOLUNTEER"],
    }
    out.update(floor_ratios(rates, a_star, floor_cell))
    return out


def summarize(values: list[float]) -> dict[str, Any]:
    """種ごとの値を平均・最小・最大にまとめる（種ごとの値も残す）"""
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max()),
            "seeds": [float(v) for v in arr]}


def load_history(arm: Arm, seed: int) -> pd.DataFrame:
    """history.csv を読む

    Raises:
        FileNotFoundError: history.csv が無いとき
    """
    path = REPO / "outputs" / "checkpoints" / stem_of(arm, seed) / "history.csv"
    if not path.exists():
        raise FileNotFoundError(f"history.csv が無い: {path}")
    return pd.read_csv(path)


def history_stats(arm: Arm) -> dict[str, Any]:
    """history から λ_t と勾配の比・向きを要約する（種ごとの中央値を、種で平均・最小・最大）

    Returns:
        late_lam・late_tug_ratio・late_tug_cos（step LATE_STEPS の窓）、all_tug_ratio（全 step）、
        clip_frac（clip_norm > 1 の step の割合の、種の最大）
    """
    keys = ("late_lam", "late_tug_ratio", "late_tug_cos", "all_tug_ratio")
    per_seed: dict[str, list[float]] = {k: [] for k in keys}
    clip_fracs: list[float] = []
    for seed in SEEDS:
        h = load_history(arm, seed)
        late = h[(h["step"] >= LATE_STEPS[0]) & (h["step"] <= LATE_STEPS[1])]
        per_seed["late_lam"].append(float(late["lam"].median()))
        per_seed["late_tug_ratio"].append(float(late["tug_ratio"].median()))
        per_seed["late_tug_cos"].append(float(late["tug_cos"].median()))
        per_seed["all_tug_ratio"].append(float(h["tug_ratio"].median()))
        clip_fracs.append(float((h["clip_norm"] > 1.0).mean()))
    out: dict[str, Any] = {k: summarize(v) for k, v in per_seed.items()}
    out["clip_frac"] = max(clip_fracs)
    return out


def lambda_trajectory(arm: Arm) -> dict[str, list[float]]:
    """λ_t（history の lam）の推移を TRAJ_EVERY step ごとに間引き、種の中央値・最小・最大にする

    Returns:
        step・med・lo・hi（同じ長さ）
    """
    frames = [load_history(arm, seed).set_index("step")["lam"] for seed in SEEDS]
    lam = pd.concat(frames, axis=1)
    last = int(lam.index.max())
    keep = [s for s in lam.index if (s - 1) % TRAJ_EVERY == 0 or s == last]
    sub = lam.loc[keep]
    return {"step": [int(s) for s in sub.index], "med": sub.median(axis=1).tolist(),
            "lo": sub.min(axis=1).tolist(), "hi": sub.max(axis=1).tolist()}


def atus_switch_mean() -> float:
    """ATUS 平日の実データの 1 日の切り替え回数（調査ウェイトで加重）。eval_overview.atus_reference と同じ計算"""
    _, sched_real, w_real, _ = sc.sm.load_data()
    frag = sc.gs2.sel.im.fragmentation_summary(np.asarray(sched_real, dtype=np.int64),
                                                np.asarray(w_real, dtype=np.float64))
    return float(frag["switch_mean"])


def round_floats(obj: Any, digits: int = 5) -> Any:
    """JSON を小さくするため、float を有効数字 digits 桁に丸める（入れ子もたどる）"""
    if isinstance(obj, float):
        if not math.isfinite(obj) or obj == 0.0:
            return obj
        return float(f"{obj:.{digits}g}")
    if isinstance(obj, dict):
        return {k: round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, digits) for v in obj]
    return obj


def build_payload() -> dict[str, Any]:
    """ページに埋め込む数値をすべて集める"""
    tgt = sc.st.load_stula_targets()
    floor_cell = floor_cells(tgt)
    arms_out: list[dict[str, Any]] = []
    for arm in ARMS:
        rows = [seed_values(arm, seed, tgt, floor_cell) for seed in SEEDS]
        metrics = {k: summarize([r[k] for r in rows]) for k in rows[0]}
        entry: dict[str, Any] = {**dataclasses.asdict(arm), "metrics": metrics}
        if arm.kind != "pre":
            entry["history"] = history_stats(arm)
        arms_out.append(entry)
        print(f"[p08] {arm.key}: rate_mse {metrics['rate_mse']['mean']:.5f}  "
              f"switch {metrics['switch_mean']['mean']:.2f}  bigram {metrics['bigram_jsd']['mean']:.4f}",
              file=sys.stderr)
    traj = {arm.key: lambda_trajectory(arm) for arm in ARMS if arm.kind == "gnb"}
    payload = {
        "head": HEAD, "seeds": list(SEEDS), "late_steps": list(LATE_STEPS), "rare_max": RARE_MAX,
        "atus_switch_mean": atus_switch_mean(),
        "guardrail": {"switch_rel": GUARD_SWITCH_REL, "bigram_jsd_max": GUARD_BIGRAM_MAX},
        "arms": arms_out, "lambda_traj": traj, "other_models": list(OTHER_MODELS),
    }
    return round_floats(payload)


def inject_json(html_path: Path, payload: dict[str, Any]) -> None:
    """HTML の <script id="p08-data" type="application/json"> の中身を payload に差し替える

    Raises:
        ValueError: その script 要素がちょうど 1 つでないとき
    """
    text = html_path.read_text(encoding="utf-8")
    pattern = re.compile(r'(<script id="p08-data" type="application/json">)(.*?)(</script>)', re.S)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f'{html_path} に <script id="p08-data" type="application/json"> がちょうど 1 つ無い')
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_path.write_text(pattern.sub(lambda m: m.group(1) + body + m.group(3), text), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3] if __doc__ else None)
    ap.add_argument("--html", type=Path, default=None,
                    help="数値を埋め込む HTML（省略すると JSON を標準出力へ）")
    args = ap.parse_args()
    payload = build_payload()
    if args.html is None:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        inject_json(args.html, payload)
        print(f"[p08] {args.html} に埋め込んだ", file=sys.stderr)


if __name__ == "__main__":
    main()
